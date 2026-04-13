"""Memory Engine — Mem0 with local Gemma 4 via llama.cpp server."""

import json
import os
import logging
from datetime import datetime
from typing import List, Dict

logger = logging.getLogger(__name__)


class MemoryEngine:
    def __init__(self, config: dict):
        self.config = config
        self.engine = None
        self._init_mem0()

    def _init_mem0(self):
        try:
            from mem0 import Memory
            mem0_config = {
                "llm": {
                    "provider": "openai",
                    "config": {
                        "model": "gemma4",
                        "api_key": "not-needed",
                        "openai_base_url": "http://localhost:8000/v1"
                    }
                },
                "embedder": {
                    "provider": "huggingface",
                    "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"}
                },
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "collection_name": "nova_memories",
                        "embedding_model_dims": 384,
                        "path": "./data/mem0_store",
                    }
                }
            }
            self.engine = Memory.from_config(mem0_config)
            logger.info("Mem0 initialized with local Gemma 4")
        except Exception as e:
            logger.warning(f"Mem0 init failed: {e}")
            self.engine = None

    def add(self, message: str, user_id: str, metadata: dict = None):
        if not self.engine:
            return
        try:
            self.engine.add(message, user_id=user_id, metadata=metadata or {})
        except Exception as e:
            logger.warning(f"Memory add failed: {e}")

    def search(self, query: str, user_id: str, limit: int = 5) -> List[Dict]:
        if not self.engine:
            return []
        try:
            results = self.engine.search(query=query, user_id=user_id, limit=limit)
            if isinstance(results, dict):
                results = results.get("results", [])
            return [{"content": r.get("memory", ""), "score": r.get("score", 0)} for r in results]
        except Exception as e:
            logger.warning(f"Memory search failed: {e}")
            return []

    def get_all(self, user_id: str) -> List[Dict]:
        if not self.engine:
            return []
        try:
            results = self.engine.get_all(user_id=user_id)
            if isinstance(results, dict):
                results = results.get("results", [])
            return [{"content": r.get("memory", "")} for r in results]
        except Exception as e:
            return []


class ProfileManager:
    """User profile — always in prompt. Mem0 handles complex facts, this handles basics."""

    def __init__(self, storage_path: str = "./data"):
        self.storage_path = storage_path

    def _profile_path(self, user_id: str) -> str:
        path = os.path.join(self.storage_path, "users", user_id)
        os.makedirs(path, exist_ok=True)
        return os.path.join(path, "profile.json")

    def get_profile(self, user_id: str) -> dict:
        path = self._profile_path(user_id)
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return {}

    def update_profile(self, user_id: str, updates: dict):
        path = self._profile_path(user_id)
        profile = self.get_profile(user_id)
        profile.update(updates)
        profile["last_updated"] = datetime.now().isoformat()
        with open(path, "w") as f:
            json.dump(profile, f, indent=2)

    def extract_facts(self, user_id: str, message: str, inference_engine=None):
        """No-op — Mem0 handles fact extraction now."""
        pass

    def format_for_prompt(self, user_id: str) -> str:
        profile = self.get_profile(user_id)
        if not profile:
            return "Getting to know this user."
        lines = []
        facts = profile.get("facts", {})
        for key, val in facts.items():
            if isinstance(val, dict):
                lines.append(f"  - {key}: {val.get('current', '')}")
            else:
                lines.append(f"  - {key}: {val}")
        return "\n".join(lines) if lines else "Getting to know this user."


class QueryClassifier:
    @staticmethod
    def classify(query: str) -> str:
        q = query.lower()
        personal = ["my name", "my boss", "my dad", "my mom", "my father", "my mother",
                     "my friend", "my dog", "my cat", "my company", "my job",
                     "where do i live", "where do i work", "what's my", "whats my",
                     "who is my", "who's my"]
        if any(t in q for t in personal):
            return "personal_fact"
        episodic = ["remember when", "last time", "we talked about", "you told me",
                    "i mentioned", "remember that", "do you remember", "you remember"]
        if any(t in q for t in episodic):
            return "episodic"
        return "general"
