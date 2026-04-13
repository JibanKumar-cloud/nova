"""Inference Engine — Uses llama.cpp server API."""
import logging
import re
import time
import requests

logger = logging.getLogger(__name__)


class InferenceEngine:
    def __init__(self, config: dict):
        self.config = config
        self.api_base = "http://localhost:8000/v1"

    async def initialize(self):
        try:
            r = requests.get(f"{self.api_base}/models", timeout=5)
            if r.status_code == 200:
                logger.info("Connected to llama.cpp server on port 8000")
        except Exception as e:
            logger.warning(f"llama.cpp server not running: {e}")

    async def generate(self, prompt: str, max_tokens: int = 150) -> str:
        for attempt in range(2):
            try:
                response = requests.post(
                    f"{self.api_base}/chat/completions",
                    json={
                        "model": "gemma4",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": max_tokens,
                        "temperature": 0.7,
                        "repeat_penalty": 1.15,
                    },
                    timeout=20 if attempt == 0 else 40,
                )
                data = response.json()
                text = data["choices"][0]["message"]["content"]
                return self._clean(text)
            except Exception as e:
                if attempt == 0:
                    logger.warning(f"Attempt 1 failed, retrying: {e}")
                    time.sleep(2)
                else:
                    logger.error(f"Both attempts failed: {e}")
                    return ""

    def _clean(self, response: str) -> str:
        response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
        response = response.replace('</think>', '').replace('<think>', '').strip()
        for token in ["<|im_end|>", "<|im_start|>", "<end_of_turn>", "<start_of_turn>", "</s>"]:
            if token in response:
                response = response[:response.index(token)]
        return response.strip()
