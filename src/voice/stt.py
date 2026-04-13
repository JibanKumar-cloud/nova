"""Speech-to-Text — Whisper-based voice transcription."""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class SpeechToText:
    """Transcribes user speech using OpenAI Whisper (open-source)."""
    
    def __init__(self, config: dict):
        self.config = config.get("voice", {}).get("stt", {})
        self.model_size = self.config.get("model", "base")
        self.language = self.config.get("language", "en")
        self.model = None
    
    def initialize(self):
        """Load Whisper model."""
        try:
            import whisper
            self.model = whisper.load_model(self.model_size)
            logger.info(f"Whisper model loaded: {self.model_size}")
        except Exception as e:
            logger.error(f"Whisper load failed: {e}")
    
    def transcribe(self, audio_path: str) -> dict:
        """Transcribe audio file to text."""
        if not self.model:
            return {"text": "", "language": "", "segments": []}
        
        try:
            result = self.model.transcribe(
                audio_path, language=self.language, fp16=False
            )
            return {
                "text": result.get("text", "").strip(),
                "language": result.get("language", ""),
                "segments": result.get("segments", []),
            }
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return {"text": "", "language": "", "segments": []}
    
    def transcribe_array(self, audio_array: np.ndarray, sample_rate: int = 16000) -> dict:
        """Transcribe numpy audio array."""
        if not self.model:
            return {"text": "", "language": "", "segments": []}
        
        try:
            # Whisper expects float32, 16kHz
            if audio_array.dtype != np.float32:
                audio_array = audio_array.astype(np.float32)
            
            result = self.model.transcribe(
                audio_array, language=self.language, fp16=False
            )
            return {
                "text": result.get("text", "").strip(),
                "language": result.get("language", ""),
                "segments": result.get("segments", []),
            }
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return {"text": "", "language": "", "segments": []}
