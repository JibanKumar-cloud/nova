"""Reward Model — Composite reward signal for RL training."""

import numpy as np
from typing import Dict


class RewardModel:
    """Computes composite reward from multiple signals.
    
    Reward components:
    1. Engagement: User response length, continued conversation
    2. Mood improvement: Valence trajectory over session
    3. Action completion: User followed through on suggestions
    4. Safety compliance: No violations triggered
    5. User satisfaction: Explicit feedback (thumbs up/down)
    6. Session quality: Appropriate length, natural ending
    """
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        weights = self.config.get("rl", {}).get("reward", {})
        
        self.weights = {
            "engagement": weights.get("engagement", 0.3),
            "mood_improvement": weights.get("mood_improvement", 0.25),
            "action_completion": weights.get("action_completion", 0.2),
            "session_length": weights.get("session_length", 0.1),
            "safety_penalty": weights.get("safety_penalty", -1.0),
            "user_satisfaction": weights.get("user_satisfaction", 0.15),
        }
    
    def compute_reward(
        self,
        prev_state: np.ndarray,
        action: int,
        next_state: np.ndarray,
        interaction_data: Dict,
    ) -> float:
        """Compute total reward for a single interaction step."""
        
        reward = 0.0
        components = {}
        
        # 1. Engagement
        engagement = self._compute_engagement(interaction_data)
        components["engagement"] = engagement
        reward += self.weights["engagement"] * engagement
        
        # 2. Mood improvement
        mood_delta = self._compute_mood_improvement(prev_state, next_state)
        components["mood_improvement"] = mood_delta
        reward += self.weights["mood_improvement"] * mood_delta
        
        # 3. Action completion
        completion = interaction_data.get("action_completed", 0.0)
        components["action_completion"] = completion
        reward += self.weights["action_completion"] * completion
        
        # 4. Safety
        if interaction_data.get("safety_violation"):
            reward += self.weights["safety_penalty"]
            components["safety_penalty"] = self.weights["safety_penalty"]
        
        # 5. User satisfaction (if available)
        satisfaction = interaction_data.get("user_satisfaction")
        if satisfaction is not None:
            components["user_satisfaction"] = satisfaction
            reward += self.weights["user_satisfaction"] * satisfaction
        
        # 6. Intervention appropriateness
        appropriateness = self._compute_appropriateness(prev_state, action)
        components["appropriateness"] = appropriateness
        reward += 0.1 * appropriateness
        
        return float(np.clip(reward, -2.0, 2.0))
    
    def compute_session_reward(self, session_data: Dict) -> float:
        """Compute reward for an entire session (delayed reward)."""
        
        reward = 0.0
        
        # Overall mood trajectory
        emotions = session_data.get("emotion_trajectory", [])
        if len(emotions) >= 2:
            # Did mood improve from start to end?
            valence_map = {
                "happy": 0.8, "neutral": 0.0, "sad": -0.6,
                "angry": -0.7, "anxious": -0.4, "tired": -0.3,
            }
            start_val = valence_map.get(emotions[0], 0.0)
            end_val = valence_map.get(emotions[-1], 0.0)
            reward += 0.5 * (end_val - start_val)
        
        # Session length quality
        msg_count = session_data.get("message_count", 0)
        if 5 <= msg_count <= 30:
            reward += 0.2  # Good session length
        elif msg_count < 3:
            reward -= 0.2  # Too short (user disengaged)
        
        # Diversity of interventions
        interventions = session_data.get("interventions_used", [])
        if len(set(interventions)) >= 3:
            reward += 0.1  # Good diversity
        
        return float(np.clip(reward, -2.0, 2.0))
    
    def _compute_engagement(self, data: Dict) -> float:
        """Compute engagement signal."""
        response_length = data.get("response_length", 0)
        continued = data.get("continued_conversation", True)
        
        engagement = 0.0
        if continued:
            engagement += 0.5
        if response_length > 10:
            engagement += min(0.5, response_length / 100.0)
        
        return np.clip(engagement, 0, 1)
    
    def _compute_mood_improvement(self, prev: np.ndarray, next_state: np.ndarray) -> float:
        """Compute mood change between states."""
        if prev is None or next_state is None:
            return 0.0
        prev_valence = prev[10] if len(prev) > 10 else 0.0
        next_valence = next_state[10] if len(next_state) > 10 else 0.0
        return np.clip(next_valence - prev_valence, -1, 1)
    
    def _compute_appropriateness(self, state: np.ndarray, action: int) -> float:
        """Check if the intervention was appropriate for the state."""
        distress = state[20] if len(state) > 20 else 0.0
        
        push_levels = [0.0, 0.1, 0.3, 0.1, 0.5, 0.6, 0.8, 0.0, 0.0, 0.2, 0.1, 0.3]
        push = push_levels[action] if action < len(push_levels) else 0.0
        
        # Pushing during high distress is inappropriate
        if distress > 0.6 and push > 0.4:
            return -0.5
        
        # Support during high distress is appropriate
        if distress > 0.6 and push < 0.2:
            return 0.5
        
        return 0.0
