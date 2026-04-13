"""Memory Agent — Retrieves relevant past context via RAG."""

import json
from datetime import datetime
from typing import Optional
from .base_agent import BaseAgent, AgentContext


class MemoryAgent(BaseAgent):
    """Retrieves relevant memories from past conversations.
    
    Uses FAISS vector search to find semantically similar past interactions,
    then provides them to the Empathy Agent for context-aware responses.
    
    Never fabricates memories — if nothing relevant is found, says so.
    """
    
    def __init__(self, config: dict, storage):
        super().__init__("memory", config)
        self.storage = storage
        self.faiss_index = None
        self.embedder = None
    
    async def initialize(self):
        """Load embedding model and FAISS index."""
        try:
            from sentence_transformers import SentenceTransformer
            model_name = self.config.get("models", {}).get("embeddings", {}).get(
                "name", "sentence-transformers/all-MiniLM-L6-v2"
            )
            self.embedder = SentenceTransformer(model_name)
            self.logger.info(f"Embedding model loaded: {model_name}")
        except Exception as e:
            self.logger.warning(f"Embedding model load failed: {e}")
        
        await super().initialize()
    
    async def process(self, context: AgentContext) -> AgentContext:
        """Retrieve relevant memories for current conversation."""
        
        if not context.user_text:
            return context
        
        # Search for relevant past context
        memories = await self._retrieve_memories(
            context.user_id, context.user_text
        )
        
        # Get user profile
        profile = await self._get_user_profile(context.user_id)
        
        # Get recent session summaries
        recent_sessions = await self._get_recent_sessions(
            context.user_id, limit=3
        )
        
        # Build memory context
        context.memory_context = {
            "relevant_memories": memories,
            "user_profile": profile,
            "recent_sessions": recent_sessions,
            "has_context": len(memories) > 0 or profile is not None,
        }
        
        self._log_decision(context, "memory_retrieval", {
            "memories_found": len(memories),
            "has_profile": profile is not None,
            "recent_sessions": len(recent_sessions),
        })
        
        return context
    
    async def _retrieve_memories(self, user_id: str, query: str, top_k: int = 5) -> list:
        """Search FAISS index for relevant past memories."""
        if not self.embedder:
            return []
        
        try:
            # Load user's memory store
            memory_store = await self.storage.load_memory_store(user_id)
            if not memory_store:
                return []
            
            # Load or build FAISS index
            index = await self.storage.load_faiss_index(user_id)
            if index is None:
                return []
            
            # Embed query
            query_embedding = self.embedder.encode([query])
            
            # Search
            threshold = self.config.get("memory", {}).get("faiss", {}).get(
                "similarity_threshold", 0.65
            )
            max_results = min(top_k, self.config.get("memory", {}).get("faiss", {}).get(
                "max_results", 5
            ))
            
            distances, indices = index.search(query_embedding, max_results)
            
            memories = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx < 0 or idx >= len(memory_store):
                    continue
                similarity = 1.0 / (1.0 + dist)  # Convert distance to similarity
                if similarity >= threshold:
                    memory = memory_store[idx].copy()
                    memory["relevance_score"] = float(similarity)
                    memories.append(memory)
            
            return sorted(memories, key=lambda x: x["relevance_score"], reverse=True)
        
        except Exception as e:
            self.logger.warning(f"Memory retrieval failed: {e}")
            return []
    
    async def _get_user_profile(self, user_id: str) -> Optional[dict]:
        """Load user profile with preferences and patterns."""
        try:
            return await self.storage.load_user_profile(user_id)
        except Exception:
            return None
    
    async def _get_recent_sessions(self, user_id: str, limit: int = 3) -> list:
        """Get summaries of recent sessions."""
        try:
            return await self.storage.load_recent_sessions(user_id, limit)
        except Exception:
            return []
    
    async def store_memory(self, user_id: str, content: str, metadata: dict = None):
        """Store a new memory entry with embedding."""
        if not self.embedder:
            return
        
        try:
            embedding = self.embedder.encode([content])[0]
            
            memory_entry = {
                "content": content,
                "timestamp": datetime.now().isoformat(),
                "metadata": metadata or {},
            }
            
            await self.storage.add_memory(user_id, memory_entry, embedding)
            self.logger.debug(f"Memory stored for user {user_id}")
        
        except Exception as e:
            self.logger.warning(f"Memory storage failed: {e}")
    
    async def store_session_summary(self, user_id: str, session_id: str, summary: dict):
        """Store a session summary after conversation ends."""
        try:
            await self.storage.save_session(user_id, session_id, summary)
        except Exception as e:
            self.logger.warning(f"Session save failed: {e}")
    
    async def update_user_profile(self, user_id: str, updates: dict):
        """Update user profile with new observations."""
        try:
            profile = await self._get_user_profile(user_id) or {}
            profile.update(updates)
            profile["last_updated"] = datetime.now().isoformat()
            await self.storage.save_user_profile(user_id, profile)
        except Exception as e:
            self.logger.warning(f"Profile update failed: {e}")
    
    async def delete_session(self, user_id: str, session_id: str):
        """Delete a specific session (user request)."""
        await self.storage.delete_session(user_id, session_id)
        self.logger.info(f"Session {session_id} deleted for user {user_id}")
    
    async def delete_all_data(self, user_id: str):
        """Delete all user data (user request)."""
        await self.storage.delete_user_data(user_id)
        self.logger.info(f"All data deleted for user {user_id}")
