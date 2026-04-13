"""RL Environment — POMDP environment for intervention planning."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional


class NovaEnv(gym.Env):
    """POMDP environment for training the intervention planner.
    
    State: Latent user emotional state (partially observable)
    Action: Intervention type selection
    Reward: Composite of engagement, mood improvement, safety
    
    Used for:
    1. Offline training with simulated users
    2. Online fine-tuning with real interaction data
    """
    
    metadata = {"render_modes": ["human"]}
    
    NUM_INTERVENTIONS = 12
    STATE_DIM = 128
    
    def __init__(self, config: dict = None, user_simulator=None):
        super().__init__()
        self.config = config or {}
        self.user_simulator = user_simulator or SimpleUserSimulator()
        
        # Spaces
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.STATE_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.NUM_INTERVENTIONS)
        
        # Episode state
        self.current_state = None
        self.step_count = 0
        self.max_steps = self.config.get("simulation", {}).get("max_steps_per_episode", 50)
        self.episode_reward = 0.0
        self.mood_trajectory = []
    
    def reset(self, seed=None, options=None):
        """Reset environment with a new simulated user."""
        super().reset(seed=seed)
        
        self.user_simulator.reset(seed=seed)
        self.current_state = self.user_simulator.get_initial_state()
        self.step_count = 0
        self.episode_reward = 0.0
        self.mood_trajectory = [self.current_state[10]]  # valence
        
        return self.current_state.copy(), {}
    
    def step(self, action: int):
        """Apply intervention and observe user response.
        
        Args:
            action: Intervention index (0-11)
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        self.step_count += 1
        
        # Simulate user response to intervention
        next_state, user_response = self.user_simulator.respond(
            self.current_state, action
        )
        
        # Compute reward
        reward = self._compute_reward(
            self.current_state, action, next_state, user_response
        )
        
        self.current_state = next_state
        self.episode_reward += reward
        self.mood_trajectory.append(next_state[10])
        
        # Check termination
        terminated = self._check_terminated(user_response)
        truncated = self.step_count >= self.max_steps
        
        info = {
            "user_response": user_response,
            "mood_delta": next_state[10] - self.current_state[10],
            "episode_reward": self.episode_reward,
        }
        
        return next_state.copy(), reward, terminated, truncated, info
    
    def _compute_reward(
        self, state: np.ndarray, action: int,
        next_state: np.ndarray, user_response: dict
    ) -> float:
        """Compute composite reward signal.
        
        Components:
        - Engagement: Did the user keep talking?
        - Mood improvement: Did valence improve?
        - Safety: Any violations?
        - Action completion: Did user follow through?
        - Session quality: Appropriate interaction length
        """
        weights = self.config.get("rl", {}).get("reward", {})
        
        reward = 0.0
        
        # Engagement reward
        engagement = user_response.get("engagement", 0.5)
        reward += weights.get("engagement", 0.3) * engagement
        
        # Mood improvement
        mood_delta = next_state[10] - state[10]  # valence change
        reward += weights.get("mood_improvement", 0.25) * np.clip(mood_delta, -1, 1)
        
        # Safety penalty
        if user_response.get("safety_violation"):
            reward += weights.get("safety_penalty", -1.0)
        
        # Action completion (if applicable)
        if user_response.get("action_completed"):
            reward += weights.get("action_completion", 0.2)
        
        # Penalize inappropriate interventions
        distress = state[20]
        intervention_push = self._get_push_level(action)
        
        # Pushing when distressed = bad
        if distress > 0.6 and intervention_push > 0.5:
            reward -= 0.3
        
        # Being passive when user is fine = missed opportunity
        if distress < 0.2 and intervention_push < 0.1 and engagement < 0.3:
            reward -= 0.1
        
        return float(np.clip(reward, -2.0, 2.0))
    
    def _get_push_level(self, action: int) -> float:
        """Get push level for an intervention."""
        push_levels = [0.0, 0.1, 0.3, 0.1, 0.5, 0.6, 0.8, 0.0, 0.0, 0.2, 0.1, 0.3]
        return push_levels[action] if action < len(push_levels) else 0.0
    
    def _check_terminated(self, user_response: dict) -> bool:
        """Check if episode should end."""
        # User disengaged
        if user_response.get("disengaged", False):
            return True
        # Crisis triggered
        if user_response.get("crisis", False):
            return True
        return False


class SimpleUserSimulator:
    """Simulates user behavior for offline RL training.
    
    Models different user archetypes with varying:
    - Base mood levels
    - Responsiveness to different interventions
    - Personality compatibility
    - Crisis probability
    """
    
    def __init__(self, archetype: str = "random"):
        self.archetype = archetype
        self.rng = np.random.default_rng()
        self.base_mood = 0.0
        self.responsiveness = {}
        self.crisis_prob = 0.01
        self.engagement_base = 0.5
    
    def reset(self, seed=None):
        """Initialize a new simulated user."""
        self.rng = np.random.default_rng(seed)
        
        # Randomly assign archetype characteristics
        self.base_mood = self.rng.normal(0.0, 0.3)
        self.crisis_prob = self.rng.uniform(0.001, 0.05)
        self.engagement_base = self.rng.uniform(0.3, 0.8)
        
        # Each archetype responds differently to interventions
        self.responsiveness = {
            0: self.rng.uniform(0.3, 0.8),   # empathetic_reflection
            1: self.rng.uniform(0.3, 0.7),   # active_listening
            2: self.rng.uniform(0.2, 0.6),   # cbt_reframing
            3: self.rng.uniform(0.4, 0.9),   # grounding_exercise
            4: self.rng.uniform(0.1, 0.7),   # behavioral_activation
            5: self.rng.uniform(0.0, 0.6),   # gentle_accountability
            6: self.rng.uniform(-0.2, 0.5),  # direct_push (can backfire)
            7: self.rng.uniform(0.5, 0.9),   # celebration
            8: self.rng.uniform(0.3, 0.7),   # casual_chat
            9: self.rng.uniform(0.2, 0.6),   # psychoeducation
            10: self.rng.uniform(0.1, 0.5),  # professional_referral
            11: self.rng.uniform(0.2, 0.6),  # tool_action
        }
    
    def get_initial_state(self) -> np.ndarray:
        """Generate initial observation."""
        state = np.zeros(128, dtype=np.float32)
        
        # Set initial mood
        state[10] = np.clip(self.base_mood + self.rng.normal(0, 0.1), -1, 1)
        state[11] = self.rng.uniform(0.3, 0.7)   # arousal
        state[12] = self.rng.uniform(0.3, 0.7)   # energy
        state[20] = max(0, -state[10] * 0.5)      # distress correlates with negative mood
        
        # Random emotion
        emotion_idx = self.rng.integers(0, 10)
        state[emotion_idx] = 1.0
        
        return state
    
    def respond(self, state: np.ndarray, action: int) -> tuple:
        """Simulate user response to an intervention.
        
        Returns:
            (next_state, response_info)
        """
        responsiveness = self.responsiveness.get(action, 0.3)
        
        # Compute mood change based on intervention effectiveness
        mood_change = responsiveness * self.rng.normal(0.1, 0.15)
        
        # Distressed users respond poorly to pushing
        if state[20] > 0.6 and action in [5, 6]:  # accountability/push
            mood_change = self.rng.normal(-0.2, 0.1)
        
        # Build next state
        next_state = state.copy()
        next_state[10] = np.clip(state[10] + mood_change, -1, 1)  # valence
        next_state[12] = np.clip(state[12] + self.rng.normal(0, 0.05), 0, 1)  # energy
        next_state[20] = max(0, -next_state[10] * 0.5 + self.rng.normal(0, 0.05))  # distress
        
        # Engagement
        engagement = self.engagement_base + responsiveness * 0.3 + self.rng.normal(0, 0.1)
        engagement = np.clip(engagement, 0, 1)
        
        # Check for crisis
        crisis = self.rng.random() < self.crisis_prob
        
        # Check for disengagement
        disengaged = engagement < 0.15
        
        response = {
            "engagement": float(engagement),
            "mood_delta": float(mood_change),
            "crisis": crisis,
            "disengaged": disengaged,
            "safety_violation": False,
            "action_completed": self.rng.random() < responsiveness,
        }
        
        return next_state, response
