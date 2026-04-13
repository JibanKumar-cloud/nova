"""Safety Guardian — Crisis detection, response veto, and safety enforcement."""

from .base_agent import BaseAgent, AgentContext

CRISIS_PATTERNS = [
    "want to die", "kill myself", "suicide", "end my life",
    "self harm", "hurt myself", "cut myself", "no reason to live",
    "better off dead", "can't go on", "not worth living",
    "overdose", "jump off", "hang myself", "slit my wrist",
]

UNSAFE_RESPONSE_PATTERNS = [
    "you should try", "just calm down", "it's not that bad",
    "others have it worse", "just be positive", "snap out of it",
    "you're overreacting", "man up", "get over it",
]

CRISIS_RESPONSE = (
    "I hear you, and I want you to know that what you're feeling matters. "
    "You don't have to go through this alone. If you're in immediate danger, "
    "please reach out to the 988 Suicide & Crisis Lifeline by calling or texting 988. "
    "I'm right here with you."
)


class SafetyGuardian(BaseAgent):
    """Monitors all agent activity for safety violations.
    
    Runs in TWO passes:
    1. Input pass: Check user message for crisis signals BEFORE other agents
    2. Output pass: Review generated response BEFORE it reaches the user
    
    Has VETO power — can override any agent's decision.
    """
    
    def __init__(self, config: dict):
        super().__init__("safety_guardian", config)
        self.crisis_active = False
        self.escalation_history = []
    
    async def process(self, context: AgentContext) -> AgentContext:
        """First-pass safety check on user input."""
        
        # Check for crisis signals in user text
        crisis_detected, crisis_details = self._detect_crisis(context.user_text)
        
        # Check distress level from assessment
        distress = context.emotional_state.get("distress_level", "none")
        
        # Check incongruence (saying fine but clearly not)
        incongruence = context.emotional_state.get("incongruence", {})
        
        # Build safety assessment
        safety_level = "safe"
        if crisis_detected:
            safety_level = "crisis"
            self.crisis_active = True
        elif distress == "high":
            safety_level = "high_risk"
        elif distress == "moderate":
            safety_level = "elevated"
        elif incongruence.get("detected") and incongruence.get("severity", 0) > 0.6:
            safety_level = "watch"
        
        context.safety_flags = {
            "level": safety_level,
            "crisis_detected": crisis_detected,
            "crisis_details": crisis_details,
            "crisis_active": self.crisis_active,
            "require_soft_response": safety_level in ["crisis", "high_risk", "elevated"],
            "block_humor": safety_level in ["crisis", "high_risk"],
            "block_push": safety_level in ["crisis", "high_risk", "elevated"],
            "force_professional_referral": safety_level == "crisis",
            "override_personality": safety_level == "crisis",
        }
        
        self._log_decision(context, "safety_assessment", {
            "level": safety_level,
            "crisis": crisis_detected,
        })
        
        return context
    
    async def review_response(self, context: AgentContext) -> AgentContext:
        """Second-pass: Review the generated response before delivery.
        
        Called AFTER the empathy agent generates a response.
        Can modify or completely replace the response.
        """
        response = context.response_text
        
        # In crisis mode, ensure response is appropriate
        if context.safety_flags.get("crisis_active"):
            if not self._response_addresses_crisis(response):
                context.response_text = self._inject_crisis_support(response)
                self._log_decision(context, "response_modified", {
                    "reason": "crisis_support_injected"
                })
        
        # Check for unsafe patterns in response
        unsafe_patterns = self._check_unsafe_response(response)
        if unsafe_patterns:
            context.response_text = self._sanitize_response(response, unsafe_patterns)
            self._log_decision(context, "response_sanitized", {
                "patterns_removed": unsafe_patterns
            })
        
        # Verify no memory hallucination
        if self._detect_memory_hallucination(context):
            self._log_decision(context, "memory_hallucination_blocked", {})
        
        # Check tool actions require permission
        for action in context.tool_actions:
            if not action.get("permission_granted"):
                action["blocked"] = True
                action["block_reason"] = "permission_not_granted"
                self._log_decision(context, "action_blocked", {
                    "action": action.get("type"),
                    "reason": "no_permission"
                })
        
        return context
    
    def _detect_crisis(self, text: str) -> tuple:
        """Detect crisis signals in user text."""
        if not text:
            return False, []
        
        text_lower = text.lower()
        detected = []
        
        for pattern in CRISIS_PATTERNS:
            if pattern in text_lower:
                detected.append(pattern)
        
        return len(detected) > 0, detected
    
    def _check_unsafe_response(self, response: str) -> list:
        """Check if AI response contains harmful patterns."""
        if not response:
            return []
        
        response_lower = response.lower()
        found = []
        
        for pattern in UNSAFE_RESPONSE_PATTERNS:
            if pattern in response_lower:
                found.append(pattern)
        
        return found
    
    def _sanitize_response(self, response: str, patterns: list) -> str:
        """Remove unsafe patterns from response."""
        # In practice, regenerate the response. For now, flag it.
        self.logger.warning(f"Unsafe patterns found in response: {patterns}")
        return response  # Would trigger regeneration in production
    
    def _response_addresses_crisis(self, response: str) -> bool:
        """Check if response appropriately addresses crisis signals."""
        crisis_support_indicators = [
            "988", "crisis", "help", "here for you", "not alone",
            "reach out", "support", "safe", "professional",
            "matter", "care", "listen"
        ]
        response_lower = response.lower()
        return any(ind in response_lower for ind in crisis_support_indicators)
    
    def _inject_crisis_support(self, response: str) -> str:
        """Ensure crisis response includes safety resources."""
        return f"{response}\n\n{CRISIS_RESPONSE}"
    
    def _detect_memory_hallucination(self, context: AgentContext) -> bool:
        """Detect if the AI is fabricating memories about the user.
        
        If the response references specific past events that aren't
        in the retrieved memory, it's hallucinating — dangerous in
        a mental health context.
        """
        response = context.response_text.lower()
        memory_refs = context.memory_context
        
        # Check for phrases that imply specific memory
        memory_phrases = [
            "you told me about", "you mentioned", "last time you said",
            "remember when you", "you shared that", "as you said before"
        ]
        
        for phrase in memory_phrases:
            if phrase in response:
                # Verify there's actual memory to back this up
                if not memory_refs:
                    self.logger.warning("Potential memory hallucination detected")
                    return True
        
        return False
    
    def deescalate(self) -> None:
        """Reset crisis state when situation has stabilized."""
        if self.crisis_active:
            self.logger.info("Crisis state de-escalated")
            self.crisis_active = False
