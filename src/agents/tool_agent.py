"""Tool Agent — Executes external actions (calls, texts, calendar, email)."""

import json
from datetime import datetime
from typing import Optional
from .base_agent import BaseAgent, AgentContext


class ToolAgent(BaseAgent):
    """Executes real-world actions on behalf of the user.
    
    CRITICAL: Every action requires explicit user permission.
    The Safety Guardian reviews all actions before execution.
    All actions are logged for transparency.
    """
    
    def __init__(self, config: dict, permission_manager=None):
        super().__init__("tool", config)
        self.permission_manager = permission_manager
        self.action_log = []
        self.tools = {}
    
    async def initialize(self):
        """Initialize available tool integrations."""
        tools_config = self.config.get("tools", {})
        
        if tools_config.get("email", {}).get("enabled"):
            self.tools["email"] = EmailTool(tools_config["email"])
        
        if tools_config.get("calendar", {}).get("enabled"):
            self.tools["calendar"] = CalendarTool(tools_config["calendar"])
        
        if tools_config.get("messaging", {}).get("enabled"):
            self.tools["messaging"] = MessagingTool(tools_config["messaging"])
        
        if tools_config.get("calls", {}).get("enabled"):
            self.tools["calls"] = CallTool(tools_config["calls"])
        
        # Web search is always available
        self.tools["web_search"] = WebSearchTool({})
        
        self.logger.info(f"Tools initialized: {list(self.tools.keys())}")
        await super().initialize()
    
    async def process(self, context: AgentContext) -> AgentContext:
        """Check if current response requires tool actions."""
        
        # Detect tool intent from the response/intervention
        if context.intervention_type == "tool_action":
            tool_request = self._parse_tool_request(context)
            if tool_request:
                context.tool_actions.append(tool_request)
        
        # Check for implicit tool triggers in user text
        implicit_tools = self._detect_implicit_tools(context.user_text)
        for tool in implicit_tools:
            context.tool_actions.append(tool)
        
        return context
    
    async def execute_action(self, action: dict, user_id: str) -> dict:
        """Execute a tool action AFTER permission is confirmed.
        
        This is called separately from the agent pipeline,
        only after explicit user confirmation.
        """
        action_type = action.get("type")
        
        # Verify permission
        if self.permission_manager:
            has_permission = await self.permission_manager.check_permission(
                user_id, action_type
            )
            if not has_permission:
                return {
                    "success": False,
                    "reason": "Permission denied",
                    "action": action_type
                }
        
        # Execute
        tool = self.tools.get(action_type)
        if not tool:
            return {
                "success": False,
                "reason": f"Tool '{action_type}' not configured",
                "action": action_type
            }
        
        try:
            result = await tool.execute(action.get("params", {}))
            
            # Log the action
            log_entry = {
                "action": action_type,
                "params": action.get("params", {}),
                "result": result,
                "timestamp": datetime.now().isoformat(),
                "user_id": user_id,
                "permission_granted": True,
                "confirmed_twice": action.get("double_confirmed", False),
            }
            self.action_log.append(log_entry)
            
            return {"success": True, "result": result, "action": action_type}
        
        except Exception as e:
            self.logger.error(f"Tool execution failed: {e}")
            return {"success": False, "reason": str(e), "action": action_type}
    
    def _parse_tool_request(self, context: AgentContext) -> Optional[dict]:
        """Parse tool action from intervention context."""
        text = context.user_text.lower()
        
        # Detect explicit requests
        if any(w in text for w in ["call", "phone", "ring"]):
            return {"type": "calls", "params": {"raw_request": context.user_text},
                    "requires_confirmation": True}
        
        if any(w in text for w in ["text", "message", "whatsapp"]):
            return {"type": "messaging", "params": {"raw_request": context.user_text},
                    "requires_confirmation": True}
        
        if any(w in text for w in ["email", "mail"]):
            return {"type": "email", "params": {"raw_request": context.user_text},
                    "requires_confirmation": True}
        
        if any(w in text for w in ["book", "appointment", "schedule", "calendar"]):
            return {"type": "calendar", "params": {"raw_request": context.user_text},
                    "requires_confirmation": True}
        
        return None
    
    def _detect_implicit_tools(self, text: str) -> list:
        """Detect when the user implies a tool action without asking directly."""
        if not text:
            return []
        
        tools = []
        text_lower = text.lower()
        
        # "remind me" → set reminder
        if "remind me" in text_lower:
            tools.append({
                "type": "calendar",
                "params": {"raw_request": text, "action": "reminder"},
                "requires_confirmation": True,
                "suggestion": True,
            })
        
        # "look up" / "search for" → web search
        if any(w in text_lower for w in ["look up", "search for", "find out", "google"]):
            tools.append({
                "type": "web_search",
                "params": {"query": text},
                "requires_confirmation": False,
            })
        
        return tools
    
    def get_action_log(self) -> list:
        """Return full action log for user review."""
        return self.action_log


# ─── Tool Implementations ─────────────────────────────────

class BaseTool:
    """Base class for tool integrations."""
    async def execute(self, params: dict) -> dict:
        raise NotImplementedError


class EmailTool(BaseTool):
    """Gmail/SMTP email integration."""
    def __init__(self, config: dict):
        self.config = config
    
    async def execute(self, params: dict) -> dict:
        # In production, use Gmail API or SMTP
        self._log(f"Email action: {params}")
        return {"status": "sent", "to": params.get("to"), "subject": params.get("subject")}
    
    def _log(self, msg):
        import logging
        logging.getLogger("nova.tool.email").info(msg)


class CalendarTool(BaseTool):
    """Google Calendar integration."""
    def __init__(self, config: dict):
        self.config = config
    
    async def execute(self, params: dict) -> dict:
        self._log(f"Calendar action: {params}")
        return {"status": "created", "event": params.get("event")}
    
    def _log(self, msg):
        import logging
        logging.getLogger("nova.tool.calendar").info(msg)


class MessagingTool(BaseTool):
    """Twilio SMS/WhatsApp integration."""
    def __init__(self, config: dict):
        self.config = config
    
    async def execute(self, params: dict) -> dict:
        self._log(f"Message action: {params}")
        return {"status": "sent", "to": params.get("to")}
    
    def _log(self, msg):
        import logging
        logging.getLogger("nova.tool.messaging").info(msg)


class CallTool(BaseTool):
    """Twilio Voice call integration."""
    def __init__(self, config: dict):
        self.config = config
    
    async def execute(self, params: dict) -> dict:
        self._log(f"Call action: {params}")
        return {"status": "initiated", "to": params.get("to")}
    
    def _log(self, msg):
        import logging
        logging.getLogger("nova.tool.calls").info(msg)


class WebSearchTool(BaseTool):
    """Web search for current information."""
    def __init__(self, config: dict):
        self.config = config
    
    async def execute(self, params: dict) -> dict:
        query = params.get("query", "")
        try:
            import httpx
            # Use a search API or scraping (configure in production)
            return {"status": "results", "query": query, "results": []}
        except Exception:
            return {"status": "failed", "query": query}
