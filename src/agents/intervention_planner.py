"""Intervention Planner — RL-driven decision maker for therapeutic strategy."""

import numpy as np
from typing import Optional
from .base_agent import BaseAgent, AgentContext

# Available intervention types
INTERVENTIONS = {
    "empathetic_reflection": {
        "id": 0,
        "description": "Mirror and validate the user's feelings",
        "energy": "low",
        "push_level": 0.0,
    },
    "active_listening": {
        "id": 1,
        "description": "Ask open-ended questions to understand deeper",
        "energy": "low",
        "push_level": 0.1,
    },
    "cbt_reframing": {
        "id": 2,
        "description": "Help reframe negative thought patterns",
        "energy": "medium",
        "push_level": 0.3,
    },
    "grounding_exercise": {
        "id": 3,
        "description": "Guide through a grounding/breathing exercise",
        "energy": "low",
        "push_level": 0.1,
    },
    "behavioral_activation": {
        "id": 4,
        "description": "Encourage action or activity",
        "energy": "medium",
        "push_level": 0.5,
    },
    "gentle_accountability": {
        "id": 5,
        "description": "Remind of commitments, gently push",
        "energy": "medium",
        "push_level": 0.6,
    },
    "direct_push": {
        "id": 6,
        "description": "Sassy/direct accountability — get them moving",
        "energy": "high",
        "push_level": 0.8,
    },
    "celebration": {
        "id": 7,
        "description": "Hype up and celebrate achievement",
        "energy": "high",
        "push_level": 0.0,
    },
    "casual_chat": {
        "id": 8,
        "description": "Just hang out, no agenda",
        "energy": "variable",
        "push_level": 0.0,
    },
    "psychoeducation": {
        "id": 9,
        "description": "Share relevant mental health knowledge naturally",
        "energy": "medium",
        "push_level": 0.2,
    },
    "professional_referral": {
        "id": 10,
        "description": "Suggest seeing a professional",
        "energy": "low",
        "push_level": 0.1,
    },
    "tool_action": {
        "id": 11,
        "description": "Take an action (call, text, book, etc.)",
        "energy": "medium",
        "push_level": 0.3,
    },
}

NUM_INTERVENTIONS = len(INTERVENTIONS)


class InterventionPlanner(BaseAgent):
    """RL-driven decision maker that chooses the optimal intervention.
    
    Uses a trained PPO policy to select:
    - What type of intervention (from INTERVENTIONS)
    - How to deliver it (emotion parameters for TTS)
    - Whether to use tools (call, text, etc.)
    
    The policy is trained via simulation (offline) and refined 
    through real interaction experience.
    """
    
    def __init__(self, config: dict, policy=None):
        super().__init__("intervention_planner", config)
        self.policy = policy
        self.experience_buffer = []
        self.action_history = []
    
    async def process(self, context: AgentContext) -> AgentContext:
        """Select the optimal intervention based on current state."""
        
        state = context.rl_state_vector
        safety = context.safety_flags
        personality = context.personality_state
        
        # Safety override: crisis mode forces specific interventions
        if safety.get("crisis_active") or safety.get("level") == "crisis":
            action = self._crisis_action()
            self._log_decision(context, "crisis_override", {"action": action})
        
        # Safety override: high risk limits available actions
        elif safety.get("level") == "high_risk":
            action = self._safe_action(state, personality)
            self._log_decision(context, "safe_action_selected", {"action": action})
        
        # Normal operation: use RL policy
        else:
            action = self._select_action(state, personality)
            print("  [RL] Intervention:", action.get("type"), "push:", action.get("push_level", 0))
            self._log_decision(context, "rl_action_selected", {"action": action})
        
        # Determine response emotion parameters
        response_emotion = self._compute_response_emotion(
            action, context.emotional_state, personality
        )
        
        # Update context
        context.rl_action = action
        context.intervention_type = action["type"]
        context.response_emotion = response_emotion
        
        # Store experience for learning
        self._store_experience(state, action)
        
        return context
    
    def _state_to_vector(self, state, personality: dict) -> np.ndarray:
        """Convert state dict to 128-dim numpy vector for RL policy."""
        if isinstance(state, np.ndarray) and len(state) == 128:
            return state
        
        vec = np.zeros(128)
        if isinstance(state, dict):
            emotion_map = {"neutral": 0, "happy": 0.8, "sad": -0.6, "angry": -0.7,
                           "fear": -0.8, "surprise": 0.3, "disgust": -0.5, "anxious": -0.6}
            primary = state.get("primary_emotion", "neutral")
            vec[0] = emotion_map.get(primary, 0.0)
            vec[1] = state.get("energy_level", 0.5)
            vec[2] = state.get("valence", 0.0)
            vec[3] = state.get("arousal", 0.5)
            
            distress_map = {"none": 0.0, "low": 0.2, "moderate": 0.5, "high": 0.8, "crisis": 1.0}
            vec[10] = vec[2]  # valence at index 10
            vec[12] = vec[1]  # energy at index 12
            vec[20] = distress_map.get(state.get("distress_level", "none"), 0.0)
        
        # Add personality to state
        vec[30] = personality.get("humor", 0.3)
        vec[31] = personality.get("warmth", 0.6)
        vec[32] = personality.get("pushiness", 0.2)
        vec[33] = personality.get("sarcasm", 0.1)
        vec[34] = personality.get("directness", 0.4)
        vec[35] = personality.get("energy", 0.5)
        
        return vec

    def _select_action(self, state, personality: dict) -> dict:
        """Use RL policy to select intervention."""
        
        state_vec = self._state_to_vector(state, personality)
        
        if self.policy is not None:
            try:
                action_idx, action_probs = self.policy.predict(state_vec)
                intervention_keys = list(INTERVENTIONS.keys())
                action_idx = action_idx % len(intervention_keys)
                intervention_name = intervention_keys[action_idx]
            except Exception as e:
                self.logger.warning(f"Policy prediction failed: {e}")
                intervention_name = self._heuristic_action(state_vec, personality)
        else:
            # No trained policy yet — use heuristic
            intervention_name = self._heuristic_action(state_vec, personality)
        
        intervention = INTERVENTIONS[intervention_name]
        
        # Adjust push level based on personality
        push_level = intervention["push_level"]
        personality_push = personality.get("pushiness", 0.3)
        adjusted_push = push_level * (0.5 + personality_push)
        
        return {
            "type": intervention_name,
            "id": intervention["id"],
            "push_level": adjusted_push,
            "energy": intervention["energy"],
            "description": intervention["description"],
        }
    
    def _heuristic_action(self, state: np.ndarray, personality: dict) -> str:
        """Rule-based fallback when no RL policy is trained.
        
        Demonstrates the decision logic that RL eventually learns.
        """
        distress = state[20] if len(state) > 20 else 0.0
        valence = state[10] if len(state) > 10 else 0.0
        energy = state[12] if len(state) > 12 else 0.5
        
        # High distress → supportive interventions
        if distress > 0.7:
            return "empathetic_reflection"
        elif distress > 0.4:
            return "grounding_exercise"
        
        # Low energy / negative valence
        if energy < 0.3 and valence < -0.3:
            return "active_listening"
        
        # Positive state → can push or celebrate
        if valence > 0.3:
            if energy > 0.6:
                return "celebration"
            return "behavioral_activation"
        
        # Neutral state → personality-dependent
        pushiness = personality.get("pushiness", 0.3)
        if pushiness > 0.5:
            return "gentle_accountability"
        
        return "casual_chat"
    
    def _crisis_action(self) -> dict:
        """Forced action during crisis — always supportive."""
        return {
            "type": "empathetic_reflection",
            "id": 0,
            "push_level": 0.0,
            "energy": "low",
            "description": "Crisis mode: pure support and validation",
            "force_professional_referral": True,
        }
    
    def _safe_action(self, state, personality: dict) -> dict:
        """Limited action set during elevated risk."""
        safe_interventions = [
            "empathetic_reflection", "active_listening",
            "grounding_exercise", "professional_referral"
        ]
        
        state_vec = self._state_to_vector(state, personality)
        distress = state_vec[20]
        if distress > 0.6:
            chosen = "empathetic_reflection"
        else:
            chosen = "active_listening"
        
        intervention = INTERVENTIONS[chosen]
        return {
            "type": chosen,
            "id": intervention["id"],
            "push_level": 0.0,
            "energy": "low",
            "description": intervention["description"],
        }
    
    def _compute_response_emotion(self, action: dict, user_emotion: dict, personality: dict) -> dict:
        """Determine the emotional tone for the AI's response.
        
        The RL agent learns these parameters over time.
        For now, uses intuitive heuristics.
        """
        user_primary = user_emotion.get("primary_emotion", "neutral")
        user_energy = user_emotion.get("energy_level", 0.5)
        
        # Base emotion parameters
        response = {
            "warmth": max(0.5, personality.get("warmth", 0.6)),
            "energy": 0.5,
            "firmness": action.get("push_level", 0.0),
            "humor": personality.get("humor", 0.3),
            "tags": [],  # e.g., [laugh], [sigh], [pause]
        }
        
        # Adjust based on intervention type
        intervention_type = action["type"]
        
        if intervention_type in ["empathetic_reflection", "active_listening"]:
            response["energy"] = max(0.3, user_energy - 0.1)
            response["warmth"] = min(1.0, response["warmth"] + 0.2)
            response["humor"] = 0.0
            response["tags"].append("[pause]")
        
        elif intervention_type == "direct_push":
            response["energy"] = 0.8
            response["firmness"] = 0.7
            response["humor"] = min(0.6, personality.get("sarcasm", 0.3))
        
        elif intervention_type == "celebration":
            response["energy"] = 0.9
            response["warmth"] = 0.9
            response["humor"] = min(0.7, personality.get("humor", 0.5))
            response["tags"].append("[laugh]")
        
        elif intervention_type == "grounding_exercise":
            response["energy"] = 0.3
            response["warmth"] = 0.9
            response["tags"].extend(["[pause]", "[slow]"])
        
        elif intervention_type == "casual_chat":
            response["energy"] = personality.get("energy", 0.5)
            response["humor"] = personality.get("humor", 0.3)
        
        return response
    
    def _store_experience(self, state: np.ndarray, action: dict):
        """Store state-action pair for RL learning."""
        self.experience_buffer.append({
            "state": state.tolist() if isinstance(state, np.ndarray) else (state if isinstance(state, list) else []),
            "action": action,
        })
        self.action_history.append(action["type"])
    
    def record_reward(self, reward: float):
        """Record reward for the most recent action.
        
        Called after user responds, so we know how well
        the intervention worked.
        """
        if self.experience_buffer:
            self.experience_buffer[-1]["reward"] = reward
    
    def get_experience_buffer(self) -> list:
        """Get accumulated experience for training."""
        return self.experience_buffer
    
    def clear_experience_buffer(self):
        """Clear buffer after training update."""
        self.experience_buffer = []
