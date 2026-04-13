"""API Server — FastAPI with WebSocket for real-time voice streaming."""

import asyncio
import json
import uuid
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class MessageRequest(BaseModel):
    user_id: str
    text: str
    audio_features: Optional[dict] = None
    vision_features: Optional[dict] = None


class SessionRequest(BaseModel):
    user_id: str


class PermissionResponse(BaseModel):
    user_id: str
    action_type: str
    granted: bool


def create_app(orchestrator, config: dict) -> FastAPI:
    """Create FastAPI application."""
    
    app = FastAPI(
        title="Nova API",
        description="Autonomous AI Companion with RL-Driven Personality",
        version="0.1.0",
    )
    
    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.get("api", {}).get("cors_origins", ["*"]),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # ─── REST Endpoints ────────────────────────────────────
    
    @app.get("/health")
    async def health():
        return {"status": "healthy", "version": "0.1.0"}
    
    @app.post("/session/start")
    async def start_session(req: SessionRequest):
        session_id = orchestrator.start_session(req.user_id)
        return {"session_id": session_id, "user_id": req.user_id}
    
    @app.post("/session/end")
    async def end_session(req: SessionRequest):
        result = await orchestrator.end_session(req.user_id)
        return result
    
    @app.post("/message")
    async def send_message(req: MessageRequest):
        """Send a text message and get a response."""
        result = await orchestrator.process_message(
            user_id=req.user_id,
            text=req.text,
            audio_features=req.audio_features,
            vision_features=req.vision_features,
        )
        return result
    
    @app.post("/permission")
    async def grant_permission(req: PermissionResponse):
        """Grant or deny permission for an action."""
        if hasattr(orchestrator, "tool") and orchestrator.tool.permission_manager:
            pm = orchestrator.tool.permission_manager
            if req.granted:
                pm.grant_permission(req.user_id, req.action_type)
            else:
                pm.revoke_permission(req.user_id, req.action_type)
        return {"status": "ok"}
    
    @app.get("/personality/{user_id}")
    async def get_personality(user_id: str):
        """Get current personality state."""
        if orchestrator.personality_engine:
            return orchestrator.personality_engine.get_current_state()
        return {}
    
    @app.get("/sessions/{user_id}")
    async def list_sessions(user_id: str):
        """List all sessions for a user."""
        sessions = await orchestrator.memory.storage.list_sessions(user_id)
        return {"sessions": sessions}
    
    @app.delete("/session/{user_id}/{session_id}")
    async def delete_session(user_id: str, session_id: str):
        """Delete a specific session."""
        await orchestrator.memory.delete_session(user_id, session_id)
        return {"status": "deleted", "session_id": session_id}
    
    @app.delete("/user/{user_id}")
    async def delete_all_data(user_id: str):
        """Delete all user data."""
        await orchestrator.memory.delete_all_data(user_id)
        return {"status": "deleted", "user_id": user_id}
    
    # ─── WebSocket for Real-time Voice ─────────────────────
    
    @app.websocket("/ws/{user_id}")
    async def websocket_endpoint(websocket: WebSocket, user_id: str):
        """Real-time voice conversation via WebSocket.
        
        Protocol:
        Client sends: {"type": "audio", "data": base64_audio}
                    or {"type": "text", "data": "hello"}
        Server sends: {"type": "response", "text": "...", "audio": base64_audio}
                    or {"type": "emotion", "data": {...}}
        """
        await websocket.accept()
        session_id = orchestrator.start_session(user_id)
        logger.info(f"WebSocket connected: {user_id} ({session_id})")
        
        try:
            while True:
                data = await websocket.receive_json()
                msg_type = data.get("type")
                
                if msg_type == "text":
                    result = await orchestrator.process_message(
                        user_id=user_id,
                        text=data.get("data", ""),
                    )
                    await websocket.send_json({
                        "type": "response",
                        "text": result["response_text"],
                        "emotion": result["response_emotion"],
                        "intervention": result["intervention_type"],
                        "safety_level": result["safety_level"],
                    })
                
                elif msg_type == "audio":
                    # Would process audio through STT, then through pipeline
                    # Simplified: expect pre-transcribed text
                    await websocket.send_json({
                        "type": "error",
                        "message": "Audio streaming not yet implemented in API mode"
                    })
                
                elif msg_type == "vision":
                    # Camera snapshot data
                    pass
                
                elif msg_type == "end":
                    result = await orchestrator.end_session(user_id)
                    await websocket.send_json({
                        "type": "session_ended",
                        "summary": result,
                    })
                    break
        
        except WebSocketDisconnect:
            logger.info(f"WebSocket disconnected: {user_id}")
            await orchestrator.end_session(user_id)
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
            await orchestrator.end_session(user_id)
    
    return app
