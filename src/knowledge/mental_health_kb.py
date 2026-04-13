"""Mental Health Knowledge Base — Expert knowledge delivered as a friend."""

import json
import os
import random
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)

# Built-in knowledge (always available, no files needed)
KNOWLEDGE_BASE = {
    "anxiety": {
        "techniques": [
            {"name": "5-4-3-2-1 Grounding", "type": "grounding",
             "description": "Name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, 1 you taste",
             "friend_delivery": "Okay let's do this thing — look around and tell me 5 things you can see right now. Go."},
            {"name": "Box Breathing", "type": "breathing",
             "description": "Breathe in 4 counts, hold 4, out 4, hold 4",
             "friend_delivery": "Breathe with me — in... 2... 3... 4... hold... 2... 3... 4... out... 2... 3... 4... hold. Again."},
            {"name": "Worry Time", "type": "cbt",
             "description": "Schedule 15 min to worry intentionally, postpone worries to that time",
             "friend_delivery": "Here's a weird trick that actually works — pick a time tomorrow, like 3 PM, and that's your official worry time. When anxiety hits before then, tell your brain 'not now, we'll deal with this at 3.'"},
        ],
        "understanding": "Anxiety is your brain's alarm system being overactive. It's not dangerous, it's uncomfortable. The feelings are real but the danger usually isn't.",
    },
    "depression": {
        "techniques": [
            {"name": "Behavioral Activation", "type": "behavioral",
             "description": "Start with tiny actions — make your bed, take a shower, go outside for 2 minutes",
             "friend_delivery": "I'm not gonna tell you to go run a marathon. Can you just get up and walk to the window? That's it. One tiny thing."},
            {"name": "Pleasant Activity Scheduling", "type": "behavioral",
             "description": "Schedule one small enjoyable activity per day",
             "friend_delivery": "What's one thing that used to make you feel even a little good? Even small. Let's put that on the calendar for tomorrow."},
            {"name": "Cognitive Restructuring", "type": "cbt",
             "description": "Challenge negative automatic thoughts by examining evidence",
             "friend_delivery": "You said you're worthless. Okay, let me ask you something — would you say that to your best friend? Then why are you saying it to yourself?"},
        ],
        "understanding": "Depression lies to you. It tells you nothing will help, that you're a burden, that things won't get better. Those are symptoms, not facts.",
    },
    "sleep": {
        "techniques": [
            {"name": "Sleep Hygiene Basics", "type": "behavioral",
             "description": "Consistent bedtime, no screens 1hr before, cool dark room",
             "friend_delivery": "Okay real talk — what time did you actually put your phone down last night? Yeah that's what I thought. Tonight, phone goes on the charger at 10. Not next to your bed."},
            {"name": "Progressive Muscle Relaxation", "type": "relaxation",
             "description": "Tense and release each muscle group from toes to head",
             "friend_delivery": "Try this — squeeze your toes as tight as you can for 5 seconds... now let go. Feel that? Do your calves next. Then thighs. Work your way up."},
            {"name": "Cognitive Shuffle", "type": "cognitive",
             "description": "Think of random unrelated words to prevent rumination",
             "friend_delivery": "Your brain won't shut up? Try this — pick a random letter and list unrelated things. Like T: turtle, telescope, toast, triangle... your brain gets bored and falls asleep."},
        ],
    },
    "stress": {
        "techniques": [
            {"name": "Time Blocking", "type": "practical",
             "description": "Break work into focused blocks with breaks",
             "friend_delivery": "You're trying to do everything at once. Pick ONE thing. Give it 25 minutes. Then take a break. That's it. One thing at a time."},
            {"name": "Boundary Setting", "type": "interpersonal",
             "description": "Learn to say no to non-esnoval commitments",
             "friend_delivery": "When was the last time you said no to something? You can't pour from an empty cup. What's one thing on your plate right now that isn't actually YOUR problem?"},
        ],
    },
    "anger": {
        "techniques": [
            {"name": "STOP Technique", "type": "cbt",
             "description": "Stop, Take a breath, Observe your feelings, Proceed mindfully",
             "friend_delivery": "Before you do anything — stop. Just breathe for a second. What are you actually feeling right now underneath the anger?"},
            {"name": "Physical Release", "type": "physical",
             "description": "Channel anger into physical activity",
             "friend_delivery": "You need to get this energy out of your body. Go for a walk. Punch a pillow. Do pushups until your arms give out. Then we'll talk."},
        ],
    },
    "crisis": {
        "resources": [
            {"name": "988 Suicide & Crisis Lifeline", "contact": "Call or text 988", "hours": "24/7"},
            {"name": "Crisis Text Line", "contact": "Text HOME to 741741", "hours": "24/7"},
            {"name": "SAMHSA Helpline", "contact": "1-800-662-4357", "hours": "24/7"},
        ],
        "immediate_steps": [
            "You are not alone in this",
            "What you're feeling is temporary, even though it doesn't feel that way",
            "You don't have to make any decisions right now",
            "Is there someone you trust who you can be with right now?",
        ],
    },
}


class MentalHealthKB:
    """Knowledge retrieval for mental health techniques and understanding.
    
    Provides expert-level knowledge but formats it for friend-style delivery.
    The personality layer in the Empathy Agent adapts the actual wording.
    """
    
    def __init__(self, config: dict = None, data_dir: str = None):
        self.config = config or {}
        self.kb = KNOWLEDGE_BASE.copy()
        
        # Load additional knowledge from files if available
        if data_dir and os.path.exists(data_dir):
            self._load_custom_knowledge(data_dir)
    
    def get_technique(self, topic: str, technique_type: str = None) -> Optional[dict]:
        """Get a relevant technique for a topic."""
        topic_data = self.kb.get(topic, {})
        techniques = topic_data.get("techniques", [])
        
        if not techniques:
            return None
        
        if technique_type:
            filtered = [t for t in techniques if t.get("type") == technique_type]
            if filtered:
                return random.choice(filtered)
        
        return random.choice(techniques)
    
    def get_understanding(self, topic: str) -> Optional[str]:
        """Get psychoeducation content for a topic."""
        topic_data = self.kb.get(topic, {})
        return topic_data.get("understanding")
    
    def get_crisis_resources(self) -> dict:
        """Get crisis intervention resources."""
        return self.kb.get("crisis", {})
    
    def find_relevant_topics(self, text: str) -> List[str]:
        """Identify which mental health topics are relevant to user's text."""
        text_lower = text.lower()
        relevant = []
        
        topic_keywords = {
            "anxiety": ["anxious", "anxiety", "worried", "panic", "nervous", "overthinking", "racing thoughts"],
            "depression": ["depressed", "depression", "hopeless", "worthless", "empty", "numb", "no motivation"],
            "sleep": ["sleep", "insomnia", "can't sleep", "tired", "exhausted", "awake at night"],
            "stress": ["stressed", "overwhelmed", "too much", "pressure", "burnt out", "burnout"],
            "anger": ["angry", "furious", "pissed", "rage", "frustrated", "mad"],
            "crisis": ["die", "kill", "suicide", "self harm", "end it", "no point"],
        }
        
        for topic, keywords in topic_keywords.items():
            if any(kw in text_lower for kw in keywords):
                relevant.append(topic)
        
        return relevant
    
    def _load_custom_knowledge(self, data_dir: str):
        """Load additional knowledge from JSON files."""
        for filename in os.listdir(data_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(data_dir, filename)
                try:
                    with open(filepath, "r") as f:
                        data = json.load(f)
                    topic = filename.replace(".json", "")
                    self.kb[topic] = data
                    logger.info(f"Loaded knowledge: {topic}")
                except Exception as e:
                    logger.warning(f"Failed to load {filename}: {e}")
