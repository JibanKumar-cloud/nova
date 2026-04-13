"""Personality Evolution Engine — RL-driven personality that grows from a blank slate."""

import json
import os
import numpy as np
from datetime import datetime
from typing import Optional
import logging

logger = logging.getLogger(__name__)

SAFETY_FLOORS = {
    "warmth": 0.5,       # Never cold
    "humor": 0.0,        # Can be zero but never negative
    "sarcasm": 0.0,
    "pushiness": 0.0,
    "directness": 0.1,   # Minimum honesty
    "energy": 0.1,
    "patience": 0.2,
    "formality": 0.0,
}

SAFETY_CEILINGS = {
    "pushiness": 0.9,    # Never too aggressive
    "sarcasm": 0.85,     # Never cruel
}


class PersonalityEvolutionEngine:
    """Evolves personality organically through interaction.
    
    Starts blank. Every interaction updates the personality vector
    based on user responses. The system learns:
    - What humor level the user responds to
    - When pushing works vs. backfires
    - User's vocabulary and communication style
    - Off-limits topics
    - Inside jokes and shared references
    
    Uses exponential moving average for smooth evolution
    (no sudden personality shifts).
    """
    
    def __init__(self, config: dict, storage_path: str = "./data"):
        self.config = config
        self.storage_path = storage_path
        
        personality_config = config.get("personality", {})
        self.learning_rate = personality_config.get("evolution", {}).get("learning_rate", 0.01)
        self.momentum = personality_config.get("evolution", {}).get("momentum", 0.9)
        
        # Initialize from config or blank
        if personality_config.get("start_blank", True):
            self.traits = personality_config.get("initial_traits", {
                "humor": 0.3, "sarcasm": 0.1, "pushiness": 0.2,
                "warmth": 0.6, "directness": 0.4, "energy": 0.5,
                "patience": 0.7, "formality": 0.5,
            })
        else:
            self.traits = personality_config.get("initial_traits", {})
        
        # Learned patterns
        self.learned_vocabulary = []
        self.inside_jokes = []
        self.off_limits = personality_config.get("safety_floor", {}).get("off_limits_default", [])
        self.communication_insights = {
            "venting_before_advice": False,
            "minutes_before_advice": 0,
            "prefers_questions_over_statements": False,
            "responds_to_challenges": False,
            "humor_as_coping": False,
        }
        
        # Evolution history
        self.version = 0
        self.evolution_history = []
        
        # Trait velocity (for momentum-based updates)
        self._velocity = {k: 0.0 for k in self.traits}
    
    def get_current_state(self) -> dict:
        """Return full personality state for the empathy agent."""
        return {
            **self.traits,
            "learned_vocabulary": self.learned_vocabulary,
            "inside_jokes": self.inside_jokes,
            "off_limits": self.off_limits,
            "communication_insights": self.communication_insights,
            "version": self.version,
        }
    
    def update_from_interaction(self, context) -> dict:
        """Update personality based on interaction outcome.
        
        Analyzes:
        - Did the user engage positively with the response?
        - Was the humor level appropriate?
        - Did pushing work or backfire?
        - Any new vocabulary or patterns?
        """
        user_text = context.user_text
        emotion = context.emotional_state
        intervention = context.rl_action
        safety = context.safety_flags
        
        # Don't evolve during crisis
        if safety.get("crisis_active") or safety.get("level") == "crisis":
            return self.traits
        
        # Analyze user response signals
        signals = self._extract_signals(user_text, emotion)
        
        # Update traits based on signals
        updates = {}
        
        # Humor calibration
        if signals.get("laughed") or signals.get("playful_response"):
            updates["humor"] = 0.02
            updates["sarcasm"] = 0.01
        elif signals.get("serious_response") and self.traits.get("humor", 0) > 0.5:
            updates["humor"] = -0.01
        
        # Push calibration
        if intervention.get("push_level", 0) > 0.3:
            if signals.get("positive_response"):
                updates["pushiness"] = 0.02
                updates["directness"] = 0.01
            elif signals.get("negative_response") or signals.get("shut_down"):
                updates["pushiness"] = -0.03
                updates["directness"] = -0.01
        
        # Energy calibration
        user_energy = emotion.get("energy_level", 0.5)
        energy_diff = user_energy - self.traits.get("energy", 0.5)
        updates["energy"] = energy_diff * 0.01  # Slowly match user energy
        
        # Formality calibration
        if signals.get("casual_language"):
            updates["formality"] = -0.02
        elif signals.get("formal_language"):
            updates["formality"] = 0.02
        
        # Warmth always trends up with engagement
        if signals.get("opened_up"):
            updates["warmth"] = 0.01
        
        # Apply updates with momentum
        self._apply_updates(updates)
        
        # Learn vocabulary
        self._learn_vocabulary(user_text)
        
        # Detect potential inside jokes
        self._detect_inside_joke(user_text, context)
        
        # Detect off-limits topics
        self._detect_off_limits(user_text, emotion)
        
        # Update communication insights
        self._update_communication_insights(user_text, emotion, intervention)
        
        self.version += 1
        
        return self.traits
    
    def _extract_signals(self, text: str, emotion: dict) -> dict:
        """Extract behavioral signals from user response."""
        if not text:
            return {}
        
        text_lower = text.lower()
        
        signals = {
            "laughed": any(w in text_lower for w in [
                "haha", "lol", "lmao", "😂", "funny", "hilarious"
            ]),
            "playful_response": any(w in text_lower for w in [
                "bro", "dude", "bruh", "omg", "💀", "stfu", "shut up lol"
            ]),
            "serious_response": emotion.get("primary_emotion") in [
                "sad", "angry", "fearful", "anxious"
            ],
            "positive_response": emotion.get("valence", 0) > 0.2,
            "negative_response": emotion.get("valence", 0) < -0.3,
            "shut_down": len(text.split()) < 3 and emotion.get("valence", 0) < 0,
            "opened_up": len(text.split()) > 30,
            "casual_language": any(w in text_lower for w in [
                "gonna", "wanna", "kinda", "sorta", "nah", "yeah",
                "yo", "bro", "dude", "nope", "yep", "idk"
            ]),
            "formal_language": any(w in text_lower for w in [
                "therefore", "furthermore", "regarding", "consequently"
            ]),
        }
        
        return signals
    
    def _apply_updates(self, updates: dict):
        """Apply trait updates with momentum for smooth evolution."""
        for trait, delta in updates.items():
            if trait not in self.traits:
                continue
            
            # Momentum-based update
            self._velocity[trait] = (
                self.momentum * self._velocity.get(trait, 0) +
                self.learning_rate * delta
            )
            
            new_value = self.traits[trait] + self._velocity[trait]
            
            # Apply safety floors and ceilings
            floor = SAFETY_FLOORS.get(trait, 0.0)
            ceiling = SAFETY_CEILINGS.get(trait, 1.0)
            new_value = max(floor, min(ceiling, new_value))
            
            self.traits[trait] = round(new_value, 4)
    
    def _learn_vocabulary(self, text: str):
        """Pick up user's vocabulary patterns."""
        if not text:
            return
        
        slang_words = {
            "bro", "dude", "bruh", "fam", "lowkey", "highkey", "bet",
            "fire", "sus", "cap", "no cap", "fr", "ngl", "imo",
            "tbh", "deadass", "slay", "vibe", "mood", "periodt",
            "yeet", "goated", "bussin", "salty", "shook", "lit",
        }
        
        words = set(text.lower().split())
        new_words = words.intersection(slang_words) - set(self.learned_vocabulary)
        
        for word in new_words:
            if word not in self.learned_vocabulary:
                self.learned_vocabulary.append(word)
                if len(self.learned_vocabulary) > 50:
                    self.learned_vocabulary.pop(0)
    
    def _detect_inside_joke(self, text: str, context):
        """Detect potential inside jokes forming."""
        # If user references something specific with humor
        if len(text.split()) > 5 and any(
            w in text.lower() for w in ["remember", "that time", "like when"]
        ):
            self.inside_jokes.append({
                "ref": text[:50],
                "session": context.session_id,
                "timestamp": datetime.now().isoformat(),
            })
            if len(self.inside_jokes) > 20:
                self.inside_jokes.pop(0)
    
    def _detect_off_limits(self, text: str, emotion: dict):
        """Detect topics the user is uncomfortable with."""
        # If user suddenly shuts down or gets very negative
        if emotion.get("valence", 0) < -0.5 and len(text.split()) < 5:
            # The previous topic might be off-limits
            # This would need the previous message to determine topic
            pass
    
    def _update_communication_insights(self, text: str, emotion: dict, intervention: dict):
        """Learn how the user prefers to communicate."""
        # Detect venting pattern
        if len(text.split()) > 50 and emotion.get("valence", 0) < -0.2:
            self.communication_insights["venting_before_advice"] = True
        
        # Detect response to challenges
        if intervention.get("push_level", 0) > 0.4:
            if emotion.get("valence", 0) > 0:
                self.communication_insights["responds_to_challenges"] = True
        
        # Detect humor as coping
        if emotion.get("distress_level") in ["mild", "moderate"]:
            if any(w in text.lower() for w in ["haha", "lol", "lmao"]):
                self.communication_insights["humor_as_coping"] = True
    
    def soften_for_crisis(self) -> dict:
        """Temporarily override personality for crisis mode."""
        return {
            **self.traits,
            "humor": min(0.1, self.traits.get("humor", 0)),
            "sarcasm": 0.0,
            "pushiness": 0.0,
            "warmth": max(0.9, self.traits.get("warmth", 0.6)),
            "directness": min(0.3, self.traits.get("directness", 0.4)),
            "energy": min(0.3, self.traits.get("energy", 0.5)),
            "patience": 1.0,
        }
    
    def save(self, user_id: str):
        """Save personality state to disk."""
        path = os.path.join(self.storage_path, "users", user_id, "personality.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        data = {
            "traits": self.traits,
            "learned_vocabulary": self.learned_vocabulary,
            "inside_jokes": self.inside_jokes,
            "off_limits": self.off_limits,
            "communication_insights": self.communication_insights,
            "version": self.version,
            "last_updated": datetime.now().isoformat(),
        }
        
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    def load(self, user_id: str) -> bool:
        """Load personality state from disk."""
        path = os.path.join(self.storage_path, "users", user_id, "personality.json")
        
        if not os.path.exists(path):
            return False
        
        with open(path, "r") as f:
            data = json.load(f)
        
        self.traits = data.get("traits", self.traits)
        self.learned_vocabulary = data.get("learned_vocabulary", [])
        self.inside_jokes = data.get("inside_jokes", [])
        self.off_limits = data.get("off_limits", [])
        self.communication_insights = data.get("communication_insights", {})
        self.version = data.get("version", 0)
        self._velocity = {k: 0.0 for k in self.traits}
        
        logger.info(f"Personality loaded for {user_id} (v{self.version})")
        return True
