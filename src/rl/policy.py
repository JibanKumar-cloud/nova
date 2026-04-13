"""RL Policy — PPO policy network for intervention selection."""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple
import os
import pickle


class PolicyNetwork(nn.Module):
    """Actor-Critic network for PPO-based intervention planning."""
    
    def __init__(self, state_dim: int = 128, action_dim: int = 12, hidden_dim: int = 256):
        super().__init__()
        
        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
            nn.Softmax(dim=-1),
        )
        
        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(state)
        action_probs = self.actor(features)
        value = self.critic(features)
        return action_probs, value
    
    def predict(self, state: np.ndarray) -> Tuple[int, np.ndarray]:
        """Predict action from numpy state (for inference)."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            probs, _ = self.forward(state_tensor)
            probs_np = probs.squeeze().numpy()
            action = np.random.choice(len(probs_np), p=probs_np)
        return int(action), probs_np
    
    def get_value(self, state: np.ndarray) -> float:
        """Get value estimate for a state."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            _, value = self.forward(state_tensor)
        return float(value.item())


class ExperienceBuffer:
    """Stores interaction experiences for PPO training."""
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        self.log_probs = []
        self.values = []
    
    def add(self, state, action, reward, next_state, done, log_prob=0.0, value=0.0):
        if len(self.states) >= self.max_size:
            self.states.pop(0)
            self.actions.pop(0)
            self.rewards.pop(0)
            self.next_states.pop(0)
            self.dones.pop(0)
            self.log_probs.pop(0)
            self.values.pop(0)
        
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)
    
    def get_batch(self):
        """Convert buffer to tensors for training."""
        return {
            "states": torch.FloatTensor(np.array(self.states)),
            "actions": torch.LongTensor(self.actions),
            "rewards": torch.FloatTensor(self.rewards),
            "next_states": torch.FloatTensor(np.array(self.next_states)),
            "dones": torch.FloatTensor(self.dones),
            "log_probs": torch.FloatTensor(self.log_probs),
            "values": torch.FloatTensor(self.values),
        }
    
    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.next_states.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()
    
    def __len__(self):
        return len(self.states)
    
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({
                "states": self.states, "actions": self.actions,
                "rewards": self.rewards, "next_states": self.next_states,
                "dones": self.dones,
            }, f)
    
    def load(self, path: str):
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
                self.states = data["states"]
                self.actions = data["actions"]
                self.rewards = data["rewards"]
                self.next_states = data["next_states"]
                self.dones = data["dones"]
