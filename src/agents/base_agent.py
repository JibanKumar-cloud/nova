"""Base agent class for all Nova agents."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class AgentContext:
    """Shared context passed between agents in the orchestration pipeline."""
    user_id: str
    session_id: str
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Input
    user_text: str = ""
    audio_features: dict = field(default_factory=dict)
    vision_features: dict = field(default_factory=dict)
    
    # Accumulated state
    emotional_state: dict = field(default_factory=dict)
    safety_flags: dict = field(default_factory=dict)
    memory_context: list = field(default_factory=list)
    personality_state: dict = field(default_factory=dict)
    
    # RL
    rl_state_vector: Any = None
    rl_action: dict = field(default_factory=dict)
    intervention_type: str = ""
    
    # Output
    response_text: str = ""
    response_emotion: dict = field(default_factory=dict)
    tool_actions: list = field(default_factory=list)
    
    # Metadata
    agent_trace: list = field(default_factory=list)
    
    def add_trace(self, agent_name: str, action: str, details: dict = None):
        """Add an observability trace entry."""
        self.agent_trace.append({
            "agent": agent_name,
            "action": action,
            "details": details or {},
            "timestamp": datetime.now().isoformat()
        })


class BaseAgent(ABC):
    """Abstract base class for all agents in the Nova system."""
    
    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config
        self.logger = logging.getLogger(f"nova.agent.{name}")
    
    @abstractmethod
    async def process(self, context: AgentContext) -> AgentContext:
        """Process the context and return updated context.
        
        Each agent reads from context, does its work, and writes
        its results back to context. This allows the orchestrator
        to chain agents in any order.
        """
        pass
    
    async def initialize(self):
        """Optional initialization (load models, etc.)."""
        self.logger.info(f"Agent '{self.name}' initialized")
    
    async def shutdown(self):
        """Optional cleanup."""
        self.logger.info(f"Agent '{self.name}' shut down")
    
    def _log_decision(self, context: AgentContext, action: str, details: dict = None):
        """Log agent decision for observability."""
        context.add_trace(self.name, action, details)
        self.logger.debug(f"[{self.name}] {action}: {details}")
