"""Local Storage — JSON files + FAISS index on disk.

Zero infrastructure needed. Clone the repo and it just works.
All data stored under ./data/users/{user_id}/
"""

import json
import os
import pickle
import numpy as np
from datetime import datetime
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


class LocalStorage:
    """File-based storage backend for development and demos.
    
    Structure:
    data/
    └── users/
        └── {user_id}/
            ├── profile.json
            ├── personality.json
            ├── sessions/
            │   ├── 2026-04-10_abc123.json
            │   └── 2026-04-11_def456.json
            ├── memory_store.json
            ├── memory_index.faiss
            └── rl_buffer.pkl
    """
    
    def __init__(self, base_path: str = "./data"):
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
    
    def _user_dir(self, user_id: str) -> str:
        path = os.path.join(self.base_path, "users", user_id)
        os.makedirs(path, exist_ok=True)
        return path
    
    def _sessions_dir(self, user_id: str) -> str:
        path = os.path.join(self._user_dir(user_id), "sessions")
        os.makedirs(path, exist_ok=True)
        return path
    
    # ─── User Profile ──────────────────────────────────────
    
    async def load_user_profile(self, user_id: str) -> Optional[dict]:
        path = os.path.join(self._user_dir(user_id), "profile.json")
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return None
    
    async def save_user_profile(self, user_id: str, profile: dict):
        path = os.path.join(self._user_dir(user_id), "profile.json")
        with open(path, "w") as f:
            json.dump(profile, f, indent=2)
    
    # ─── Sessions ──────────────────────────────────────────
    
    async def save_session(self, user_id: str, session_id: str, data: dict):
        path = os.path.join(self._sessions_dir(user_id), f"{session_id}.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    async def load_session(self, user_id: str, session_id: str) -> Optional[dict]:
        path = os.path.join(self._sessions_dir(user_id), f"{session_id}.json")
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return None
    
    async def load_recent_sessions(self, user_id: str, limit: int = 3) -> List[dict]:
        sessions_dir = self._sessions_dir(user_id)
        if not os.path.exists(sessions_dir):
            return []
        
        files = sorted(os.listdir(sessions_dir), reverse=True)
        sessions = []
        for fname in files[:limit]:
            if fname.endswith(".json"):
                path = os.path.join(sessions_dir, fname)
                with open(path, "r") as f:
                    sessions.append(json.load(f))
        return sessions
    
    async def delete_session(self, user_id: str, session_id: str):
        path = os.path.join(self._sessions_dir(user_id), f"{session_id}.json")
        if os.path.exists(path):
            os.remove(path)
            logger.info(f"Session deleted: {session_id}")
            # Rebuild FAISS index after deletion
            await self._rebuild_faiss_index(user_id)
    
    # ─── Memory Store ──────────────────────────────────────
    
    async def load_memory_store(self, user_id: str) -> Optional[list]:
        path = os.path.join(self._user_dir(user_id), "memory_store.json")
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return None
    
    async def add_memory(self, user_id: str, entry: dict, embedding: np.ndarray):
        """Add a memory entry with its embedding vector."""
        user_dir = self._user_dir(user_id)
        
        # Load existing store
        store_path = os.path.join(user_dir, "memory_store.json")
        if os.path.exists(store_path):
            with open(store_path, "r") as f:
                store = json.load(f)
        else:
            store = []
        
        # Add entry
        store.append(entry)
        
        # Save store
        with open(store_path, "w") as f:
            json.dump(store, f, indent=2)
        
        # Update FAISS index
        await self._add_to_faiss(user_id, embedding)
    
    # ─── FAISS Index ───────────────────────────────────────
    
    async def load_faiss_index(self, user_id: str):
        """Load FAISS index from disk."""
        path = os.path.join(self._user_dir(user_id), "memory_index.faiss")
        if os.path.exists(path):
            try:
                import faiss
                return faiss.read_index(path)
            except Exception as e:
                logger.warning(f"FAISS load failed: {e}")
        return None
    
    async def _add_to_faiss(self, user_id: str, embedding: np.ndarray):
        """Add an embedding to the FAISS index."""
        try:
            import faiss
            
            path = os.path.join(self._user_dir(user_id), "memory_index.faiss")
            dim = len(embedding)
            
            if os.path.exists(path):
                index = faiss.read_index(path)
            else:
                index = faiss.IndexFlatL2(dim)
            
            embedding = np.array([embedding], dtype=np.float32)
            index.add(embedding)
            
            faiss.write_index(index, path)
        except ImportError:
            logger.warning("FAISS not installed — memory search disabled")
        except Exception as e:
            logger.warning(f"FAISS update failed: {e}")
    
    async def _rebuild_faiss_index(self, user_id: str):
        """Rebuild FAISS index after data changes."""
        # Would re-embed all memories and rebuild
        # Simplified for now
        pass
    
    # ─── RL Buffer ─────────────────────────────────────────
    
    async def save_rl_buffer(self, user_id: str, buffer_data):
        path = os.path.join(self._user_dir(user_id), "rl_buffer.pkl")
        with open(path, "wb") as f:
            pickle.dump(buffer_data, f)
    
    async def load_rl_buffer(self, user_id: str):
        path = os.path.join(self._user_dir(user_id), "rl_buffer.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
        return None
    
    # ─── Data Management ───────────────────────────────────
    
    async def delete_user_data(self, user_id: str):
        """Delete all data for a user."""
        import shutil
        user_dir = self._user_dir(user_id)
        if os.path.exists(user_dir):
            shutil.rmtree(user_dir)
            logger.info(f"All data deleted for user: {user_id}")
    
    async def list_sessions(self, user_id: str) -> List[str]:
        """List all session IDs for a user."""
        sessions_dir = self._sessions_dir(user_id)
        if not os.path.exists(sessions_dir):
            return []
        return [f.replace(".json", "") for f in os.listdir(sessions_dir) if f.endswith(".json")]
    
    async def get_storage_stats(self, user_id: str) -> dict:
        """Get storage usage stats for a user."""
        user_dir = self._user_dir(user_id)
        total_size = 0
        file_count = 0
        
        for root, dirs, files in os.walk(user_dir):
            for f in files:
                path = os.path.join(root, f)
                total_size += os.path.getsize(path)
                file_count += 1
        
        sessions = await self.list_sessions(user_id)
        
        return {
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "file_count": file_count,
            "session_count": len(sessions),
        }
