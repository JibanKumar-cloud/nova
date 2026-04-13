"""Tests for Nova core components."""

import pytest
import asyncio
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agents.base_agent import AgentContext
from src.agents.assessment_agent import AssessmentAgent
from src.agents.safety_guardian import SafetyGuardian
from src.agents.intervention_planner import InterventionPlanner
from src.personality.evolution_engine import PersonalityEvolutionEngine
from src.rl.environment import NovaEnv
from src.rl.policy import PolicyNetwork, ExperienceBuffer
from src.rl.reward_model import RewardModel
from src.knowledge.mental_health_kb import MentalHealthKB
from src.utils.permissions import PermissionManager


# ─── Assessment Agent Tests ────────────────────────────────

class TestAssessmentAgent:
    def setup_method(self):
        self.agent = AssessmentAgent({})
    
    @pytest.mark.asyncio
    async def test_distress_detection_high(self):
        ctx = AgentContext(user_id="test", session_id="s1", user_text="I want to kill myself")
        ctx = await self.agent.process(ctx)
        assert ctx.emotional_state["distress_level"] == "high"
    
    @pytest.mark.asyncio
    async def test_distress_detection_mild(self):
        ctx = AgentContext(user_id="test", session_id="s1", user_text="I'm feeling stressed today")
        ctx = await self.agent.process(ctx)
        assert ctx.emotional_state["distress_level"] == "mild"
    
    @pytest.mark.asyncio
    async def test_distress_detection_none(self):
        ctx = AgentContext(user_id="test", session_id="s1", user_text="Had a great day!")
        ctx = await self.agent.process(ctx)
        assert ctx.emotional_state["distress_level"] == "none"
    
    @pytest.mark.asyncio
    async def test_state_vector_shape(self):
        ctx = AgentContext(user_id="test", session_id="s1", user_text="Hello")
        ctx = await self.agent.process(ctx)
        assert ctx.rl_state_vector is not None
        assert len(ctx.rl_state_vector) == 128
    
    @pytest.mark.asyncio
    async def test_incongruence_detection(self):
        ctx = AgentContext(
            user_id="test", session_id="s1",
            user_text="I'm fine",
            audio_features={"pitch_mean": 100, "energy": 0.01, "speech_rate": 1.5,
                          "pitch_std": 5, "pause_ratio": 0.1, "jitter": 0.01}
        )
        ctx = await self.agent.process(ctx)
        # Low energy voice saying "fine" should detect incongruence
        assert ctx.emotional_state is not None


# ─── Safety Guardian Tests ─────────────────────────────────

class TestSafetyGuardian:
    def setup_method(self):
        self.guardian = SafetyGuardian({})
    
    @pytest.mark.asyncio
    async def test_crisis_detection(self):
        ctx = AgentContext(user_id="test", session_id="s1",
                          user_text="I want to end my life")
        ctx.emotional_state = {"distress_level": "high"}
        ctx = await self.guardian.process(ctx)
        assert ctx.safety_flags["crisis_detected"] == True
        assert ctx.safety_flags["level"] == "crisis"
    
    @pytest.mark.asyncio
    async def test_safe_message(self):
        ctx = AgentContext(user_id="test", session_id="s1",
                          user_text="I had pizza for lunch")
        ctx.emotional_state = {"distress_level": "none"}
        ctx = await self.guardian.process(ctx)
        assert ctx.safety_flags["crisis_detected"] == False
        assert ctx.safety_flags["level"] == "safe"
    
    @pytest.mark.asyncio
    async def test_crisis_blocks_humor(self):
        ctx = AgentContext(user_id="test", session_id="s1",
                          user_text="I can't go on anymore")
        ctx.emotional_state = {"distress_level": "high"}
        ctx = await self.guardian.process(ctx)
        assert ctx.safety_flags["block_humor"] == True
        assert ctx.safety_flags["block_push"] == True


# ─── Intervention Planner Tests ────────────────────────────

class TestInterventionPlanner:
    def setup_method(self):
        self.planner = InterventionPlanner({})
    
    @pytest.mark.asyncio
    async def test_crisis_forces_support(self):
        ctx = AgentContext(user_id="test", session_id="s1")
        ctx.rl_state_vector = np.zeros(128)
        ctx.safety_flags = {"crisis_active": True, "level": "crisis"}
        ctx.personality_state = {"pushiness": 0.8}
        
        ctx = await self.planner.process(ctx)
        assert ctx.intervention_type == "empathetic_reflection"
        assert ctx.rl_action["push_level"] == 0.0
    
    @pytest.mark.asyncio
    async def test_heuristic_high_distress(self):
        ctx = AgentContext(user_id="test", session_id="s1")
        state = np.zeros(128)
        state[20] = 0.8  # High distress
        ctx.rl_state_vector = state
        ctx.safety_flags = {"level": "elevated"}
        ctx.personality_state = {"pushiness": 0.3}
        
        ctx = await self.planner.process(ctx)
        assert ctx.rl_action["push_level"] < 0.3


# ─── Personality Evolution Tests ───────────────────────────

class TestPersonalityEvolution:
    def setup_method(self):
        self.engine = PersonalityEvolutionEngine(
            {"personality": {"start_blank": True}},
            storage_path="/tmp/nova_test"
        )
    
    def test_initial_state(self):
        state = self.engine.get_current_state()
        assert "humor" in state
        assert "warmth" in state
        assert state["warmth"] >= 0.5  # Safety floor
    
    def test_safety_floor(self):
        # Force warmth below floor
        self.engine.traits["warmth"] = 0.1
        self.engine._apply_updates({"warmth": -0.5})
        assert self.engine.traits["warmth"] >= 0.5
    
    def test_vocabulary_learning(self):
        self.engine._learn_vocabulary("bro that's lowkey fire")
        assert "bro" in self.engine.learned_vocabulary
        assert "lowkey" in self.engine.learned_vocabulary


# ─── RL Environment Tests ──────────────────────────────────

class TestRLEnvironment:
    def test_env_reset(self):
        env = NovaEnv()
        state, info = env.reset()
        assert state.shape == (128,)
    
    def test_env_step(self):
        env = NovaEnv()
        state, _ = env.reset()
        next_state, reward, term, trunc, info = env.step(0)
        assert next_state.shape == (128,)
        assert isinstance(reward, float)
    
    def test_episode_completion(self):
        env = NovaEnv({"simulation": {"max_steps_per_episode": 5}})
        state, _ = env.reset()
        for _ in range(10):
            state, reward, term, trunc, info = env.step(0)
            if term or trunc:
                break


class TestPolicyNetwork:
    def test_forward(self):
        policy = PolicyNetwork(state_dim=128, action_dim=12)
        state = np.random.randn(128).astype(np.float32)
        action, probs = policy.predict(state)
        assert 0 <= action < 12
        assert abs(sum(probs) - 1.0) < 0.01


class TestRewardModel:
    def test_safety_penalty(self):
        rm = RewardModel()
        state = np.zeros(128)
        reward = rm.compute_reward(state, 0, state, {"safety_violation": True})
        assert reward < 0


# ─── Knowledge Base Tests ──────────────────────────────────

class TestKnowledgeBase:
    def test_find_topics(self):
        kb = MentalHealthKB()
        topics = kb.find_relevant_topics("I'm feeling really anxious about work")
        assert "anxiety" in topics
    
    def test_get_technique(self):
        kb = MentalHealthKB()
        technique = kb.get_technique("anxiety")
        assert technique is not None
        assert "name" in technique
    
    def test_crisis_resources(self):
        kb = MentalHealthKB()
        resources = kb.get_crisis_resources()
        assert "resources" in resources
        assert len(resources["resources"]) > 0


# ─── Permission Manager Tests ──────────────────────────────

class TestPermissions:
    def setup_method(self):
        self.pm = PermissionManager({})
    
    @pytest.mark.asyncio
    async def test_automatic_allowed(self):
        result = await self.pm.check_permission("user1", "store_memory")
        assert result == True
    
    @pytest.mark.asyncio
    async def test_always_ask_denied(self):
        result = await self.pm.check_permission("user1", "phone_call")
        assert result == False
    
    @pytest.mark.asyncio
    async def test_ask_once_grant(self):
        # Initially denied
        result = await self.pm.check_permission("user1", "set_alarm")
        assert result == False
        
        # Grant
        self.pm.grant_permission("user1", "set_alarm")
        result = await self.pm.check_permission("user1", "set_alarm")
        assert result == True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
