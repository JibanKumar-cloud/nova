"""Permissions — Three-tier permission system for all external actions."""

import json
import os
from datetime import datetime
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class PermissionManager:
    """Manages permissions for all external actions.
    
    Tier 1 (always_ask): Every single time — calls, texts, emails
    Tier 2 (ask_once): Ask once, remember — reminders, calendar
    Tier 3 (automatic): No permission needed — memory, RL updates
    
    CRITICAL: No external action EVER executes without permission.
    """
    
    def __init__(self, config: dict, storage_path: str = "./data"):
        self.config = config.get("permissions", {})
        self.storage_path = storage_path
        
        self.always_ask = set(self.config.get("always_ask", [
            "phone_call", "send_text", "send_email", "send_whatsapp",
            "book_appointment", "cancel_appointment", "spend_money", "contact_person"
        ]))
        self.ask_once = set(self.config.get("ask_once", [
            "set_alarm", "set_reminder", "add_calendar_event", "play_music", "web_search"
        ]))
        self.automatic = set(self.config.get("automatic", [
            "store_memory", "update_mood_profile", "rl_policy_update",
            "emotion_analysis", "personality_evolution"
        ]))
        
        # Stored permissions (ask_once that were granted)
        self.granted_permissions = {}
        
        # Action log
        self.action_log = []
    
    async def check_permission(self, user_id: str, action_type: str) -> bool:
        """Check if an action is permitted."""
        # Automatic actions always allowed
        if action_type in self.automatic:
            return True
        
        # Ask-once: check if previously granted
        if action_type in self.ask_once:
            key = f"{user_id}:{action_type}"
            return self.granted_permissions.get(key, False)
        
        # Always-ask: never auto-granted
        if action_type in self.always_ask:
            return False  # Must be explicitly confirmed per-action
        
        # Unknown action type — deny
        logger.warning(f"Unknown action type: {action_type}")
        return False
    
    def grant_permission(self, user_id: str, action_type: str):
        """Grant a permission (for ask_once type)."""
        key = f"{user_id}:{action_type}"
        self.granted_permissions[key] = True
        logger.info(f"Permission granted: {action_type} for {user_id}")
    
    def revoke_permission(self, user_id: str, action_type: str):
        """Revoke a previously granted permission."""
        key = f"{user_id}:{action_type}"
        self.granted_permissions.pop(key, None)
        logger.info(f"Permission revoked: {action_type} for {user_id}")
    
    def log_action(self, user_id: str, action: dict):
        """Log an executed action for transparency."""
        entry = {
            "user_id": user_id,
            "action_type": action.get("type"),
            "params": action.get("params", {}),
            "permission_granted": True,
            "confirmed_twice": action.get("double_confirmed", False),
            "timestamp": datetime.now().isoformat(),
        }
        self.action_log.append(entry)
        
        # Also save to disk
        self._save_log(user_id, entry)
    
    def get_action_log(self, user_id: str) -> list:
        """Get all logged actions for a user."""
        return [e for e in self.action_log if e["user_id"] == user_id]
    
    def get_confirmation_message(self, action: dict) -> str:
        """Generate a human-readable confirmation request."""
        action_type = action.get("type", "unknown")
        params = action.get("params", {})
        
        messages = {
            "phone_call": f"I'm about to call {params.get('to', 'someone')}. Go ahead?",
            "send_text": f"I'll send a text to {params.get('to', 'someone')}. Confirm?",
            "send_email": f"Ready to send an email to {params.get('to', 'someone')}. Should I?",
            "book_appointment": f"I'll book an appointment for {params.get('time', 'the requested time')}. Good?",
            "cancel_appointment": f"I'll cancel the appointment. Are you sure?",
        }
        
        return messages.get(action_type, f"I need your permission to: {action_type}. Okay?")
    
    def _save_log(self, user_id: str, entry: dict):
        """Save action log to disk."""
        log_dir = os.path.join(self.storage_path, "users", user_id)
        os.makedirs(log_dir, exist_ok=True)
        
        log_path = os.path.join(log_dir, "action_log.json")
        
        existing = []
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                existing = json.load(f)
        
        existing.append(entry)
        
        with open(log_path, "w") as f:
            json.dump(existing, f, indent=2)
    
    # ─── Emergency Settings ────────────────────────────────
    
    def get_emergency_contact(self, user_id: str) -> Optional[str]:
        """Get emergency contact for a user."""
        return self.config.get("emergency", {}).get("contact")
    
    def is_emergency_auto_enabled(self) -> bool:
        """Check if automatic emergency contact is enabled."""
        return self.config.get("emergency", {}).get("auto_contact_enabled", False)
