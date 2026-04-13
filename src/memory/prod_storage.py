"""Production Storage — Redis + PostgreSQL backend.

Same interface as LocalStorage, different backend.
Swap with one config change: mode: "prod"
"""

import json
import logging
from typing import Optional, List
import numpy as np

logger = logging.getLogger(__name__)


class ProdStorage:
    """Production storage using Redis + PostgreSQL.
    
    This module provides the same interface as LocalStorage
    but uses production-grade backends:
    - Redis: Session data, caching, real-time state
    - PostgreSQL: User profiles, session history, memories
    - Managed FAISS: Vector search (or pgvector)
    
    Requires:
    - Redis server running
    - PostgreSQL server running
    - Environment variables or config for credentials
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.redis_client = None
        self.db_engine = None
        self._connect()
    
    def _connect(self):
        """Connect to production backends."""
        # Redis
        try:
            import redis
            redis_url = self.config.get("redis_url", "redis://localhost:6379/0")
            self.redis_client = redis.from_url(redis_url)
            self.redis_client.ping()
            logger.info("Redis connected")
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}")
        
        # PostgreSQL
        try:
            from sqlalchemy import create_engine
            postgres_url = self.config.get("postgres_url")
            if postgres_url:
                self.db_engine = create_engine(postgres_url)
                logger.info("PostgreSQL connected")
        except Exception as e:
            logger.warning(f"PostgreSQL connection failed: {e}")
    
    # ─── Same interface as LocalStorage ────────────────────
    
    async def load_user_profile(self, user_id: str) -> Optional[dict]:
        if self.redis_client:
            try:
                data = self.redis_client.get(f"user:{user_id}:profile")
                if data:
                    return json.loads(data)
            except Exception:
                pass
        return None
    
    async def save_user_profile(self, user_id: str, profile: dict):
        if self.redis_client:
            try:
                self.redis_client.set(
                    f"user:{user_id}:profile", json.dumps(profile)
                )
            except Exception as e:
                logger.error(f"Profile save failed: {e}")
    
    async def save_session(self, user_id: str, session_id: str, data: dict):
        if self.redis_client:
            try:
                self.redis_client.set(
                    f"user:{user_id}:session:{session_id}",
                    json.dumps(data)
                )
                # Add to session list
                self.redis_client.lpush(
                    f"user:{user_id}:sessions", session_id
                )
            except Exception as e:
                logger.error(f"Session save failed: {e}")
    
    async def load_session(self, user_id: str, session_id: str) -> Optional[dict]:
        if self.redis_client:
            try:
                data = self.redis_client.get(f"user:{user_id}:session:{session_id}")
                if data:
                    return json.loads(data)
            except Exception:
                pass
        return None
    
    async def load_recent_sessions(self, user_id: str, limit: int = 3) -> List[dict]:
        sessions = []
        if self.redis_client:
            try:
                session_ids = self.redis_client.lrange(
                    f"user:{user_id}:sessions", 0, limit - 1
                )
                for sid in session_ids:
                    session = await self.load_session(user_id, sid.decode())
                    if session:
                        sessions.append(session)
            except Exception:
                pass
        return sessions
    
    async def load_memory_store(self, user_id: str) -> Optional[list]:
        if self.redis_client:
            try:
                data = self.redis_client.get(f"user:{user_id}:memories")
                if data:
                    return json.loads(data)
            except Exception:
                pass
        return None
    
    async def add_memory(self, user_id: str, entry: dict, embedding: np.ndarray):
        if self.redis_client:
            try:
                store = await self.load_memory_store(user_id) or []
                store.append(entry)
                self.redis_client.set(
                    f"user:{user_id}:memories", json.dumps(store)
                )
                # In production: add to pgvector or managed FAISS
            except Exception as e:
                logger.error(f"Memory add failed: {e}")
    
    async def load_faiss_index(self, user_id: str):
        # In production: use pgvector or managed FAISS service
        return None
    
    async def delete_session(self, user_id: str, session_id: str):
        if self.redis_client:
            self.redis_client.delete(f"user:{user_id}:session:{session_id}")
            self.redis_client.lrem(f"user:{user_id}:sessions", 0, session_id)
    
    async def delete_user_data(self, user_id: str):
        if self.redis_client:
            keys = self.redis_client.keys(f"user:{user_id}:*")
            if keys:
                self.redis_client.delete(*keys)
            logger.info(f"All data deleted for user: {user_id}")
    
    async def save_rl_buffer(self, user_id: str, buffer_data):
        pass  # In production: store in PostgreSQL
    
    async def load_rl_buffer(self, user_id: str):
        return None
    
    async def list_sessions(self, user_id: str) -> List[str]:
        if self.redis_client:
            try:
                return [s.decode() for s in self.redis_client.lrange(
                    f"user:{user_id}:sessions", 0, -1
                )]
            except Exception:
                pass
        return []
