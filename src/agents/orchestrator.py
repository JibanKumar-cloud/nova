"""Orchestrator — Coordinates all agents with production memory."""

import asyncio
import uuid
import re
from datetime import datetime
from typing import Optional
from .base_agent import AgentContext
from .assessment_agent import AssessmentAgent
from .safety_guardian import SafetyGuardian
from .intervention_planner import InterventionPlanner
from .empathy_agent import EmpathyAgent
from .tool_agent import ToolAgent
from src.memory.engine import MemoryEngine, ProfileManager, QueryClassifier
import logging

logger = logging.getLogger(__name__)


class Orchestrator:
    """Coordinates the multi-agent pipeline with production memory."""

    def __init__(self, config: dict, personality_engine=None):
        self.config = config
        self.personality_engine = personality_engine
        storage_path = config.get("local", {}).get("storage_path", "./data")

        # Memory systems
        self.memory = MemoryEngine(config)
        self.profile = ProfileManager(storage_path)
        self.classifier = QueryClassifier()

        # Agents
        self.assessment = AssessmentAgent(config)
        self.safety = SafetyGuardian(config)
        # Load RL policy if available
        rl_policy = None
        try:
            import torch
            from src.rl.policy import PolicyNetwork
            policy_path = './data/models/policy/best_policy.pt'
            import os
            if os.path.exists(policy_path):
                checkpoint = torch.load(policy_path, map_location='cpu', weights_only=True)
                cfg = checkpoint.get('config', {})
                state_dim = cfg.get('state_dim', 128)
                action_dim = cfg.get('action_dim', 32)
                rl_policy = PolicyNetwork(state_dim, action_dim)
                rl_policy.load_state_dict(checkpoint['model_state_dict'])
                rl_policy.eval()
                logger.info('RL policy loaded from best_policy.pt')
        except Exception as e:
            logger.warning(f'RL policy load failed: {e}')
        self.planner = InterventionPlanner(config, policy=rl_policy)
        self.empathy = EmpathyAgent(config)
        self.tool = ToolAgent(config)

        self.agents = [self.assessment, self.safety, self.planner, self.empathy, self.tool]

        # Session tracking
        self.current_session_id = None
        self.session_messages = []

    async def initialize(self):
        logger.info("Initializing all agents...")
        for agent in self.agents:
            try:
                await agent.initialize()
            except Exception as e:
                logger.error(f"Failed to initialize {agent.name}: {e}")
        logger.info("All agents initialized")

    async def shutdown(self):
        for agent in self.agents:
            await agent.shutdown()

    def start_session(self, user_id: str) -> str:
        self.current_session_id = f"{datetime.now().strftime('%Y%m%d')}_{uuid.uuid4().hex[:8]}"
        self.session_messages = []
        
        # Load Mem0 facts into cache, then disconnect
        self._recent_mem_cache = []
        try:
            print("Loading your memories...", end=" ", flush=True)
            all_mem = self.memory.get_all(user_id)
            if all_mem:
                self._recent_mem_cache = all_mem
                print("(" + str(len(all_mem)) + " facts loaded)")
            else:
                print("(fresh start)")
            # Kill Mem0 connection to prevent background calls
            self.memory.engine = None
        except Exception as e:
            print("(starting fresh)")
        
        # Build semantic index over cached facts
        self._init_session_faiss()
        if self._recent_mem_cache:
            self._build_mem_cache_index()
        
        logger.info(f"Session started: {self.current_session_id}")
        return self.current_session_id

    async def process_message(
        self, user_id: str, text: str,
        audio_features: dict = None, vision_features: dict = None,
    ) -> dict:
        if not self.current_session_id:
            self.start_session(user_id)

        context = AgentContext(
            user_id=user_id,
            session_id=self.current_session_id,
            user_text=text,
            audio_features=audio_features or {},
            vision_features=vision_features or {},
        )

        # Get personality state
        if self.personality_engine:
            context.personality_state = self.personality_engine.get_current_state()
        else:
            context.personality_state = self.config.get("personality", {}).get("initial_traits", {})

        # === AGENT PIPELINE ===

        # Step 1: Assess emotion
        import time as _t; _s=_t.time()
        context = await self.assessment.process(context)
        print(f"  [STEP1] Assessment: {_t.time()-_s:.1f}s")

        # Step 2: Safety check
        _s=_t.time()
        context = await self.safety.process(context)
        print(f"  [STEP2] Safety: {_t.time()-_s:.1f}s")

        # Step 3: Build memory context (profile + history + search)
        import time as _mt; _ms=_mt.time(); context.memory_context = await self._build_memory_context(user_id, text); print(f"  [MEM] Memory context took {_mt.time()-_ms:.1f}s")

        # Step 4: RL intervention planning
        _s=_t.time()
        context = await self.planner.process(context)
        print(f"  [STEP4] RL planner: {_t.time()-_s:.1f}s")

        # Step 5: Generate response
        import time as _t; _s=_t.time(); context = await self.empathy.process(context); print(f"  [LLM] Response took {_t.time()-_s:.1f}s")

        # Step 6: Tool detection
        _s=_t.time()
        context = await self.tool.process(context)
        print(f"  [STEP6] Tools: {_t.time()-_s:.1f}s")

        # Step 7: Safety review of response
        _s=_t.time()
        context = await self.safety.review_response(context)
        print(f"  [STEP7] Safety review: {_t.time()-_s:.1f}s")

        # === POST-PIPELINE ===

        # Store in session history
        self.session_messages.append({
            "role": "user", "text": text,
            "timestamp": datetime.now().isoformat(),
        })
        self.session_messages.append({
            "role": "assistant", "text": context.response_text,
            "timestamp": datetime.now().isoformat(),
        })

        # Store in memory engine (delayed background - avoids blocking server)
        import threading, time
        def delayed_add():
            time.sleep(3)  # Wait for Nova response to finish first
            self.memory.add(text, user_id, {
            "emotion": context.emotional_state.get("primary_emotion"),
            "session": self.current_session_id,
        })
        threading.Thread(target=delayed_add, daemon=True).start()

        # Mem0 handles fact extraction automatically via memory.add()

        # Record RL reward
        reward = self._compute_immediate_reward(context)
        self.planner.record_reward(reward)

        # Update personality
        if self.personality_engine:
            self.personality_engine.update_from_interaction(context)

        return {
            "response_text": context.response_text,
            "response_emotion": context.response_emotion,
            "tool_actions": context.tool_actions,
            "safety_level": context.safety_flags.get("level", "safe"),
            "intervention_type": context.intervention_type,
            "trace": context.agent_trace,
        }

    async def _build_memory_context(self, user_id: str, query: str) -> dict:
        """Build memory context with query classification.
        
        personal_fact -> profile lookup (always available, no search)
        episodic      -> profile + FAISS search
        temporal      -> profile + FAISS search with time
        general       -> profile only (model uses pre-training)
        """
        memory_context = {
            "has_context": False,
            "profile_text": "",
            "chat_history": [],
            "relevant_memories": [],
            "user_profile": None,
        }

        # ALWAYS include profile (Tier 1)
        profile = self.profile.get_profile(user_id)
        if profile:
            memory_context["user_profile"] = profile
            memory_context["has_context"] = True

        # Get memories from Mem0 (cached per session)
        all_memories = getattr(self, "_recent_mem_cache", [])
        if all_memories:
            mem_lines = ["KNOWN FACTS (from Mem0):"]
            for m in all_memories[:15]:
                content = m.get("content", "")
                if content:
                    mem_lines.append(f"  - {content}")
            memory_context["profile_text"] = chr(10).join(mem_lines)
            memory_context["has_context"] = True
        else:
            memory_context["profile_text"] = self.profile.format_for_prompt(user_id)

        # ALWAYS include current session history (Tier 3)
        memory_context["chat_history"] = self.session_messages[-10:]

        # Classify query to decide if we need Tier 2 search
        query_type = self.classifier.classify(query)

        if query_type in ("personal_fact", "episodic", "temporal"):
            # Search Mem0 for past sessions
            results = []  # Mem0 search removed, using cache only
            
            # Also search current session FAISS for older messages
            if hasattr(self, "_session_embedder") and self._session_embedder:
                session_results = self._search_session_faiss(query, limit=5)
                results = results + session_results
            
            # Deduplicate
            seen = set()
            unique = []
            for r in results:
                content = r.get("content", "")
                if content and content not in seen:
                    seen.add(content)
                    unique.append(r)
            
            if unique:
                memory_context["relevant_memories"] = unique[:5]
                memory_context["has_context"] = True

        return memory_context

    def _build_mem_cache_index(self):
        """Build FAISS index over cached Mem0 facts for semantic search."""
        try:
            import faiss
            import numpy as np
            texts = [m.get("content", "") for m in self._recent_mem_cache if m.get("content")]
            if not texts:
                self._mem_cache_index = None
                return
            embeddings = self._session_embedder.encode(texts).astype("float32")
            self._mem_cache_index = faiss.IndexFlatL2(embeddings.shape[1])
            self._mem_cache_index.add(embeddings)
            self._mem_cache_texts = texts
            logger.info(f"Built semantic index over {len(texts)} cached memories")
        except Exception as e:
            logger.warning(f"Cache index build failed: {e}")
            self._mem_cache_index = None

    def _search_mem_cache(self, query: str, limit: int = 3):
        """Semantic search over cached Mem0 facts."""
        try:
            import numpy as np
            query_vec = self._session_embedder.encode([query]).astype("float32")
            k = min(limit, len(self._mem_cache_texts))
            distances, indices = self._mem_cache_index.search(query_vec, k)
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if 0 <= idx < len(self._mem_cache_texts):
                    score = 1.0 / (1.0 + dist)
                    if score > 0.3:
                        results.append({"content": self._mem_cache_texts[idx], "score": float(score)})
            return sorted(results, key=lambda x: x["score"], reverse=True)
        except Exception:
            return []

    def _init_session_faiss(self):
        """Create in-memory FAISS index for current session."""
        try:
            from sentence_transformers import SentenceTransformer
            import faiss
            self._session_embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self._session_index = faiss.IndexFlatL2(384)
            self._session_texts = []
        except Exception as e:
            logger.warning(f"Session FAISS init failed: {e}")
            self._session_embedder = None

    def _add_to_session_faiss(self, text: str):
        """Add message to session FAISS index (instant, no LLM)."""
        if not self._session_embedder:
            return
        import numpy as np
        embedding = self._session_embedder.encode([text]).astype("float32")
        self._session_index.add(embedding)
        self._session_texts.append(text)

    def _search_session_faiss(self, query: str, limit: int = 5):
        """Search current session messages by similarity."""
        if not self._session_embedder or not self._session_texts:
            return []
        import numpy as np
        query_vec = self._session_embedder.encode([query]).astype("float32")
        k = min(limit, len(self._session_texts))
        distances, indices = self._session_index.search(query_vec, k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(self._session_texts):
                score = 1.0 / (1.0 + dist)
                if score > 0.3:
                    results.append({"content": self._session_texts[idx], "score": float(score)})
        return sorted(results, key=lambda x: x["score"], reverse=True)

    def _compute_immediate_reward(self, context: AgentContext) -> float:
        reward = 0.0
        if context.safety_flags.get("level") == "crisis":
            reward += 0.5 if context.safety_flags.get("force_professional_referral") else -1.0
        resp_len = len(context.response_text.split())
        if 5 <= resp_len <= 50:
            reward += 0.1
        return reward

    async def end_session(self, user_id: str) -> dict:
        if not self.current_session_id:
            return {}

        summary = self._generate_session_summary()
        session_id = self.current_session_id

        if self.personality_engine:
            self.personality_engine.save(user_id)

        self.current_session_id = None
        self.session_messages = []
        logger.info(f"Session ended: {session_id}")
        return {"session_id": session_id, "summary": summary}

    def _update_rl_policy(self):
        """Update RL policy from session experience using PPO."""
        import torch
        import numpy as np
        
        buffer = self.planner.experience_buffer
        if not buffer or not self.planner.policy:
            return
        
        # Filter experiences that have rewards
        experiences = [e for e in buffer if "reward" in e]
        if len(experiences) < 3:
            return
        
        policy = self.planner.policy
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
        
        # Convert experiences to tensors
        states = []
        actions = []
        rewards = []
        for exp in experiences:
            state = exp.get("state", [])
            if isinstance(state, dict):
                state = [0.0] * 128
            if len(state) < 128:
                state = state + [0.0] * (128 - len(state))
            states.append(state[:128])
            actions.append(exp["action"].get("id", 0) % 12)
            rewards.append(exp.get("reward", 0.0))
        
        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions)
        rewards_t = torch.FloatTensor(rewards)
        
        # Normalize rewards
        if rewards_t.std() > 0:
            rewards_t = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-8)
        
        # Simple policy gradient update
        policy.train()
        for _ in range(3):  # 3 update steps
            probs, values = policy(states_t)
            action_probs = probs.gather(1, actions_t.unsqueeze(1)).squeeze()
            
            advantage = rewards_t - values.squeeze().detach()
            policy_loss = -(torch.log(action_probs + 1e-8) * advantage).mean()
            value_loss = ((values.squeeze() - rewards_t) ** 2).mean()
            loss = policy_loss + 0.5 * value_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        policy.eval()
        
        # Save updated policy
        torch.save({
            "model_state_dict": policy.state_dict(),
            "config": {"state_dim": 128, "action_dim": 32},
        }, "./data/models/policy/best_policy.pt")
        
        session_reward = sum(rewards) / len(rewards)
        print(f"  [RL] Policy updated from {len(experiences)} experiences (avg reward: {session_reward:.2f})")
        
        # Clear buffer
        self.planner.clear_experience_buffer()

    def _generate_session_summary(self) -> dict:
        if not self.session_messages:
            return {}
        user_msgs = [m for m in self.session_messages if m["role"] == "user"]
        return {
            "session_id": self.current_session_id,
            "date": datetime.now().isoformat(),
            "message_count": len(self.session_messages),
            "summary": f"Session with {len(user_msgs)} user messages.",
        }
