"""Custom Mem0 LLM provider that uses the already-loaded local model."""

import re
import torch
from typing import Dict, List, Optional
from mem0.llms.base import LLMBase


class LocalTransformersLLM(LLMBase):
    """Mem0 LLM that uses a pre-loaded HuggingFace model. No API needed."""

    def __init__(self, config=None, model=None, tokenizer=None):
        self.local_model = model
        self.local_tokenizer = tokenizer
        super().__init__(config)

    def _validate_config(self):
        pass  # No API key needed

    def generate_response(
        self, messages: List[Dict[str, str]],
        tools: Optional[List[Dict]] = None,
        tool_choice: str = "auto", **kwargs
    ):
        if not self.local_model or not self.local_tokenizer:
            return ""

        # Build prompt from messages
        prompt = ""
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                prompt += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                prompt += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                prompt += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"

        inputs = self.local_tokenizer(prompt, return_tensors="pt").to(self.local_model.device)

        with torch.no_grad():
            outputs = self.local_model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.3,
                do_sample=True,
                pad_token_id=self.local_tokenizer.eos_token_id,
            )

        response = self.local_tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        ).strip()

        # Clean think tags
        response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
        response = response.replace('</think>', '').replace('<think>', '').strip()

        # Handle tool calls if requested
        if tools:
            return self._handle_tool_response(response, tools)

        return response

    def _handle_tool_response(self, response, tools):
        """Mem0 uses tool calls for ADD/UPDATE/DELETE operations."""
        import json

        # Try to parse as JSON for tool calls
        try:
            json_match = re.search(r'\{[^{}]*\}', response)
            if json_match:
                parsed = json.loads(json_match.group())
                return {"content": response, "tool_calls": None}
        except Exception:
            pass

        return response
