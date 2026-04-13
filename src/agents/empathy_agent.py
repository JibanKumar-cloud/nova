"""Empathy Agent — Generates natural, personality-driven responses.

Uses KNOWLEDGE BOUNDARY to prevent hallucination:
- Personal facts from profile -> always available
- Chat history from current session -> always available
- Episodic memories from search -> only when relevant
- General knowledge -> from model pre-training
"""

import json
import re
from typing import Optional
from .base_agent import BaseAgent, AgentContext


class EmpathyAgent(BaseAgent):
    def __init__(self, config: dict, inference_engine=None):
        super().__init__("empathy", config)
        self.inference_engine = inference_engine

    async def initialize(self):
        if self.inference_engine is None:
            try:
                from src.inference.engine import InferenceEngine
                self.inference_engine = InferenceEngine(self.config)
                await self.inference_engine.initialize()
            except Exception as e:
                self.logger.warning(f"Inference engine init failed: {e}")
        await super().initialize()

    async def process(self, context: AgentContext) -> AgentContext:
        prompt = self._build_prompt(context)
        response = ""
        if self.inference_engine:
            # For llama.cpp, the prompt IS the full system+user message
            # create_chat_completion handles formatting internally
            print("  [PROMPT]", len(prompt), "chars"); start=prompt.find("WHAT YOU KNOW"); end=prompt.find("END OF WHAT"); print("  [KNOWLEDGE]", prompt[start:end][:300] if start>=0 else "none"); response = await self.inference_engine.generate(prompt, max_tokens=150)
        if not response:
            response = self._fallback_response(context)
        response = self._clean_response(response)
        context.response_text = response
        self._log_decision(context, "response_generated", {
            "intervention": context.intervention_type,
            "length": len(response),
        })
        return context

    def _build_prompt(self, context: AgentContext) -> str:
        personality = context.personality_state
        intervention = context.rl_action
        emotion = context.emotional_state
        memory = context.memory_context or {}
        safety = context.safety_flags

        system = self._build_system_prompt(personality, safety)
        knowledge = self._build_knowledge_boundary(memory)
        situation = self._format_situation(emotion)

        # Detect model type for prompt format
        model_name = self.config.get("models", {}).get("reasoning", {}).get("name", "")

        if "mistral" in model_name.lower():
            return self._format_mistral(system, knowledge, situation, intervention, context.user_text)
        elif "gemma" in model_name.lower():
            return self._format_gemma(system, knowledge, situation, intervention, context.user_text)
        else:
            # Default: Qwen / DeepSeek-R1 format
            return self._format_qwen(system, knowledge, situation, intervention, context.user_text)

    def _format_qwen(self, system, knowledge, situation, intervention, user_text):
        return (
            "<|im_start|>system\n" + system + "\n\n"
            + knowledge + "\n\n"
            "SITUATION: " + situation + "\n"
            "STRATEGY: " + intervention.get("type", "casual_chat") + "\n"
            "<|im_end|>\n"
            "<|im_start|>user\n" + user_text + "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    def _format_mistral(self, system, knowledge, situation, intervention, user_text):
        return (
            "[INST] " + system + "\n\n"
            + knowledge + "\n\n"
            "SITUATION: " + situation + "\n"
            "STRATEGY: " + intervention.get("type", "casual_chat") + "\n\n"
            "User says: " + user_text + " [/INST]"
        )

    def _format_gemma(self, system, knowledge, situation, intervention, user_text):
        return (
            "<start_of_turn>user\n"
            + system + "\n\n"
            + knowledge + "\n\n"
            "SITUATION: " + situation + "\n"
            "STRATEGY: " + intervention.get("type", "casual_chat") + "\n\n"
            + user_text + "<end_of_turn>\n"
            "<start_of_turn>model\n"
        )

    def _build_knowledge_boundary(self, memory: dict) -> str:
        """Build explicit knowledge boundary.
        
        The model can ONLY reference personal info from this block.
        Anything not here = it doesn't know.
        """
        block = "========== WHAT YOU KNOW ==========\n"

        # User profile facts (always present)
        profile_text = memory.get("profile_text", "")
        if profile_text:
            block += profile_text + "\n"
        else:
            block += "No confirmed facts about this user yet.\n"

        # Current session conversation
        history = memory.get("chat_history", [])
        if history:
            block += "\nTHIS CONVERSATION:\n"
            for msg in history[-8:]:
                role = "User" if msg.get("role") == "user" else "Nova"
                block += f"  {role}: {msg.get('text', '')}\n"

        # Retrieved memories (from semantic search)
        memories = memory.get("relevant_memories", [])
        if memories:
            block += "\nPAST CONVERSATIONS (retrieved):\n"
            for m in memories[:5]:
                content = m.get("content", m.get("memory", ""))
                if content:
                    block += f"  - {content}\n"

        block += "========== END OF WHAT YOU KNOW ==========\n"
        block += "RULE: For personal questions, ONLY use info above.\n"
        block += "If not listed above, say you don't remember and ASK.\n"
        block += "For general knowledge (geography, science), answer normally."

        return block

    def _build_system_prompt(self, personality: dict, safety: dict) -> str:
        base = (
            "You are Nova, the user's best friend. Not a therapist, not an AI assistant. "
            "A real friend who cares. You know about mental health but talk like a friend.\n\n"
            "HOW YOU TALK:\n"
            "- Stressed about work -> 'Dude, what's actually going on?'\n"
            "- Skipped gym -> 'Bro. Third time this week. What happened?'\n"
            "- Feeling sad -> 'Hey... talk to me. I'm not going anywhere.'\n"
            "- Got promoted -> 'WAIT WHAT?! I KNEW you'd crush it!'\n"
            "- Asks about unknown fact -> 'I don't think we've talked about that. Tell me?'\n"
        )

        # Dynamic personality traits
        style_parts = []
        if personality.get("humor", 0.3) > 0.6:
            style_parts.append("Use humor and playful teasing")
        if personality.get("pushiness", 0.2) > 0.5:
            style_parts.append("Call out excuses, push them")
        if personality.get("warmth", 0.6) > 0.7:
            style_parts.append("Be deeply warm and caring")
        if personality.get("formality", 0.5) < 0.3:
            style_parts.append("Use slang and casual language")
        if personality.get("sarcasm", 0.1) > 0.5:
            style_parts.append("Be lovingly sarcastic")
        if personality.get("directness", 0.4) > 0.6:
            style_parts.append("Be direct and honest")

        vocab = personality.get("learned_vocabulary", [])
        if vocab:
            style_parts.append("Use words like: " + ", ".join(vocab[:8]))

        if style_parts:
            base += "\nYOUR STYLE:\n" + "\n".join("- " + s for s in style_parts) + "\n"

        # Safety overrides
        if safety.get("override_personality"):
            base += "\nCRITICAL: User may be in crisis. Pure support only. Mention 988 Lifeline.\n"
        elif safety.get("block_push"):
            base += "\nUser is struggling. Be gentle.\n"

        # Rules
        base += (
            "\nRULES:\n"
            "- MAX 2 sentences, like texting a friend\n"
            "- Casual language: bro, dude, honestly, nah\n"
            "- NEVER start with Hey/Hi/Hello — you're mid-conversation\n"
            "- NEVER mention being an AI or DeepSeek or assistant\n"
            "- NEVER invent facts about the user — check WHAT YOU KNOW section\n"
            "- If unsure about personal info, say 'I don't remember, tell me?'\n"
            "- Do NOT include thinking, reasoning, or meta-commentary\n"
            "- ONLY output the response Nova would say\n"
        )

        return base

    def _format_situation(self, emotion: dict) -> str:
        parts = []
        parts.append("emotion=" + emotion.get("primary_emotion", "neutral"))
        e = emotion.get("energy_level", 0.5)
        parts.append("energy=" + ("low" if e < 0.3 else "mid" if e < 0.7 else "high"))
        d = emotion.get("distress_level", "none")
        if d != "none":
            parts.append("distress=" + d)
        inc = emotion.get("incongruence", {})
        if inc.get("detected"):
            parts.append("MISMATCH: " + inc.get("description", ""))
        return ", ".join(parts)

    def _clean_response(self, response: str) -> str:
        # Strip ALL think tags
        response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL).strip()
        response = response.replace('</think>', '').replace('<think>', '').strip()

        # Strip chat format tokens
        for token in ["<|im_end|>", "<|im_start|>", "<|endoftext|>",
                      "[/INST]", "</s>", "[INST]",
                      "<end_of_turn>", "<start_of_turn>"]:
            if token in response:
                response = response[:response.index(token)]

        # Remove Nova: prefix
        if response.startswith("Nova:"):
            response = response[5:].strip()

        # Remove [CHECKS KNOWLEDGE BOUNDARY] if model outputs it
        response = response.replace("[CHECKS KNOWLEDGE BOUNDARY]", "").strip()

        # Remove meta-commentary
        lines = response.strip().split('\n')
        clean = []
        skip_starts = [
            "let me", "okay so", "i need to", "the user", "i should",
            "my response", "nova's voice", "let's put", "i'll respond",
            "thinking", "checks knowledge", "looking at",
        ]
        for line in lines:
            line = line.strip()
            if line and not any(line.lower().startswith(s) for s in skip_starts):
                clean.append(line)

        response = ' '.join(clean).strip()
        return response if response else "I'm here. What's going on?"

    def _fallback_response(self, context: Optional[AgentContext]) -> str:
        if context and context.safety_flags.get("crisis_active"):
            return "I hear you. You're not alone. Call or text 988. I'm right here."
        return "I'm here. Tell me what's on your mind."
