"""RL Trainer — PPO training loop with simulated environment."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import json
import logging
from datetime import datetime
from .policy import PolicyNetwork, ExperienceBuffer
from .environment import NovaEnv
from .reward_model import RewardModel

logger = logging.getLogger(__name__)


class PPOTrainer:
    """Trains the intervention planner policy using PPO.
    
    Two training modes:
    1. Offline: Train against simulated users (safe, fast)
    2. Online: Fine-tune with real interaction data (careful, slow)
    """
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        rl_config = self.config.get("rl", {})
        ppo_config = rl_config.get("ppo", {})
        
        self.state_dim = rl_config.get("state_dim", 128)
        self.action_dim = rl_config.get("action_dim", 12)
        self.lr = ppo_config.get("learning_rate", 3e-4)
        self.gamma = ppo_config.get("gamma", 0.99)
        self.gae_lambda = ppo_config.get("gae_lambda", 0.95)
        self.clip_range = ppo_config.get("clip_range", 0.2)
        self.n_epochs = ppo_config.get("n_epochs", 10)
        self.batch_size = ppo_config.get("batch_size", 64)
        
        # Initialize networks
        self.policy = PolicyNetwork(self.state_dim, self.action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)
        
        # Experience buffer
        self.buffer = ExperienceBuffer(
            max_size=ppo_config.get("buffer_size", 10000)
        )
        
        # Reward model
        self.reward_model = RewardModel(config)
        
        # Training metrics
        self.training_history = []
    
    def train_offline(self, num_episodes: int = 1000, save_path: str = None):
        """Train policy against simulated users.
        
        This is the primary training method — safe to run extensively
        without risking real user interactions.
        """
        logger.info(f"Starting offline training: {num_episodes} episodes")
        
        env = NovaEnv(self.config)
        
        episode_rewards = []
        best_avg_reward = -float("inf")
        
        for episode in range(num_episodes):
            state, _ = env.reset(seed=episode)
            episode_reward = 0.0
            done = False
            
            while not done:
                # Select action
                action, probs = self.policy.predict(state)
                value = self.policy.get_value(state)
                log_prob = np.log(probs[action] + 1e-8)
                
                # Step environment
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                # Store experience
                self.buffer.add(
                    state=state, action=action, reward=reward,
                    next_state=next_state, done=float(done),
                    log_prob=log_prob, value=value
                )
                
                state = next_state
                episode_reward += reward
            
            episode_rewards.append(episode_reward)
            
            # Train every N episodes
            if (episode + 1) % 10 == 0 and len(self.buffer) >= self.batch_size:
                metrics = self._update_policy()
                
                avg_reward = np.mean(episode_rewards[-50:])
                logger.info(
                    f"Episode {episode+1}/{num_episodes} | "
                    f"Avg Reward: {avg_reward:.3f} | "
                    f"Policy Loss: {metrics['policy_loss']:.4f} | "
                    f"Value Loss: {metrics['value_loss']:.4f}"
                )
                
                self.training_history.append({
                    "episode": episode + 1,
                    "avg_reward": float(avg_reward),
                    **metrics,
                    "timestamp": datetime.now().isoformat(),
                })
                
                # Save best model
                if avg_reward > best_avg_reward and save_path:
                    best_avg_reward = avg_reward
                    self.save_policy(os.path.join(save_path, "best_policy.pt"))
        
        # Final save
        if save_path:
            self.save_policy(os.path.join(save_path, "final_policy.pt"))
            self._save_training_history(save_path)
        
        logger.info(
            f"Training complete. Best avg reward: {best_avg_reward:.3f}"
        )
        return self.training_history
    
    def train_online(self, experience_data: list):
        """Fine-tune policy with real interaction data.
        
        Called periodically with accumulated real user experiences.
        Uses conservative updates to avoid catastrophic changes.
        """
        if not experience_data:
            return
        
        logger.info(f"Online training with {len(experience_data)} experiences")
        
        # Add real experiences to buffer
        for exp in experience_data:
            state = np.array(exp.get("state", np.zeros(self.state_dim)))
            action_info = exp.get("action", {})
            action = action_info.get("id", 0)
            reward = exp.get("reward", 0.0)
            
            self.buffer.add(
                state=state, action=action, reward=reward,
                next_state=state, done=0.0,
                log_prob=0.0, value=0.0
            )
        
        # Conservative update (fewer epochs, smaller clip range)
        original_epochs = self.n_epochs
        original_clip = self.clip_range
        self.n_epochs = 3
        self.clip_range = 0.1  # More conservative
        
        if len(self.buffer) >= self.batch_size:
            metrics = self._update_policy()
            logger.info(f"Online update: {metrics}")
        
        self.n_epochs = original_epochs
        self.clip_range = original_clip
    
    def _update_policy(self) -> dict:
        """Run PPO update on current buffer."""
        batch = self.buffer.get_batch()
        
        states = batch["states"]
        actions = batch["actions"]
        old_log_probs = batch["log_probs"]
        rewards = batch["rewards"]
        dones = batch["dones"]
        old_values = batch["values"]
        
        # Compute advantages using GAE
        advantages = self._compute_gae(rewards, old_values, dones)
        returns = advantages + old_values
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        update_count = 0
        
        # PPO epochs
        for _ in range(self.n_epochs):
            # Mini-batch updates
            indices = torch.randperm(len(states))
            
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                idx = indices[start:end]
                
                mb_states = states[idx]
                mb_actions = actions[idx]
                mb_old_log_probs = old_log_probs[idx]
                mb_advantages = advantages[idx]
                mb_returns = returns[idx]
                
                # Forward pass
                probs, values = self.policy(mb_states)
                dist = torch.distributions.Categorical(probs)
                new_log_probs = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()
                
                # Policy loss (clipped)
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = nn.MSELoss()(values.squeeze(), mb_returns)
                
                # Total loss
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                update_count += 1
        
        self.buffer.clear()
        
        return {
            "policy_loss": total_policy_loss / max(update_count, 1),
            "value_loss": total_value_loss / max(update_count, 1),
            "entropy": total_entropy / max(update_count, 1),
        }
    
    def _compute_gae(self, rewards, values, dones):
        """Compute Generalized Advantage Estimation."""
        advantages = torch.zeros_like(rewards)
        last_gae = 0.0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0.0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae
        
        return advantages
    
    def save_policy(self, path: str):
        """Save trained policy."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "model_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": {
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
            },
        }, path)
        logger.info(f"Policy saved to {path}")
    
    def load_policy(self, path: str):
        """Load trained policy."""
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            self.policy.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            logger.info(f"Policy loaded from {path}")
            return True
        return False
    
    def _save_training_history(self, path: str):
        """Save training metrics."""
        history_path = os.path.join(path, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.training_history, f, indent=2)
    
    def get_policy(self) -> PolicyNetwork:
        """Return the trained policy network."""
        return self.policy
