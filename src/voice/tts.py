"""Text-to-Speech — Emotional voice synthesis."""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class TextToSpeech:
    """Generates emotionally expressive speech.
    
    Uses Chatterbox or StyleTTS2 for emotional voice output.
    Supports voice presets and voice cloning from reference audio.
    
    Emotion parameters (set by RL planner):
    - warmth: 0.0-1.0 (cold → warm)
    - energy: 0.0-1.0 (quiet → energetic)  
    - firmness: 0.0-1.0 (gentle → firm)
    - tags: [laugh], [sigh], [pause], [whisper]
    """
    
    def __init__(self, config: dict):
        self.config = config.get("voice", {})
        self.mode = self.config.get("mode", "preset")
        self.preset = self.config.get("preset", "warm_friend")
        self.clone_audio = self.config.get("clone_audio")
        self.model = None
        self.sample_rate = 24000
    
    def initialize(self):
        """Load TTS model."""
        try:
            # Try Chatterbox first
            self._load_chatterbox()
        except Exception:
            try:
                # Fallback to a simpler TTS
                self._load_fallback()
            except Exception as e:
                logger.error(f"TTS load failed: {e}")
    
    def _load_chatterbox(self):
        """Load Chatterbox TTS model."""
        try:
            from chatterbox.tts import ChatterboxTTS
            self.model = ChatterboxTTS.from_pretrained(device="cpu")
            self.engine = "chatterbox"
            logger.info("Chatterbox TTS loaded")
        except ImportError:
            raise ImportError("Chatterbox not installed")
    
    def _load_fallback(self):
        """Load fallback TTS (pyttsx3 or gTTS)."""
        try:
            import pyttsx3
            self.model = pyttsx3.init()
            self.engine = "pyttsx3"
            logger.info("Fallback TTS (pyttsx3) loaded")
        except Exception:
            self.engine = "none"
            logger.warning("No TTS engine available — text-only mode")
    
    def synthesize(self, text: str, emotion: dict = None, output_path: str = None) -> Optional[np.ndarray]:
        """Synthesize speech with emotional control.
        
        Args:
            text: Text to speak
            emotion: Emotion parameters from RL planner
            output_path: Optional path to save audio file
            
        Returns:
            Audio as numpy array, or None
        """
        emotion = emotion or {}
        
        # Process emotion tags in text
        text = self._inject_emotion_tags(text, emotion)
        
        if self.engine == "chatterbox":
            return self._synthesize_chatterbox(text, emotion, output_path)
        elif self.engine == "pyttsx3":
            return self._synthesize_pyttsx3(text, emotion, output_path)
        else:
            logger.warning("No TTS available")
            return None
    
    def _synthesize_chatterbox(self, text: str, emotion: dict, output_path: str = None) -> Optional[np.ndarray]:
        """Synthesize with Chatterbox (full emotion control)."""
        try:
            # Adjust parameters based on emotion
            exaggeration = self._compute_exaggeration(emotion)
            
            wav = self.model.generate(
                text=text,
                audio_prompt_path=self.clone_audio if self.mode == "clone" else None,
                exaggeration=exaggeration,
            )
            
            audio = wav.squeeze().numpy()
            
            if output_path:
                import soundfile as sf
                sf.write(output_path, audio, self.sample_rate)
            
            return audio
        
        except Exception as e:
            logger.error(f"Chatterbox synthesis failed: {e}")
            return None
    
    def _synthesize_pyttsx3(self, text: str, emotion: dict, output_path: str = None) -> Optional[np.ndarray]:
        """Synthesize with pyttsx3 (basic, no emotion control)."""
        try:
            # Adjust rate and volume based on emotion
            energy = emotion.get("energy", 0.5)
            rate = int(150 + energy * 100)  # 150-250 wpm
            volume = 0.5 + energy * 0.5
            
            self.model.setProperty("rate", rate)
            self.model.setProperty("volume", volume)
            
            if output_path:
                self.model.save_to_file(text, output_path)
                self.model.runAndWait()
            else:
                self.model.say(text)
                self.model.runAndWait()
            
            return None  # pyttsx3 plays directly
        
        except Exception as e:
            logger.error(f"pyttsx3 synthesis failed: {e}")
            return None
    
    def _compute_exaggeration(self, emotion: dict) -> float:
        """Compute emotion exaggeration level for Chatterbox."""
        warmth = emotion.get("warmth", 0.5)
        energy = emotion.get("energy", 0.5)
        firmness = emotion.get("firmness", 0.0)
        
        # Higher exaggeration = more emotional expression
        exaggeration = (warmth * 0.3 + energy * 0.4 + firmness * 0.3)
        return max(0.1, min(1.0, exaggeration))
    
    def _inject_emotion_tags(self, text: str, emotion: dict) -> str:
        """Inject emotion tags for TTS models that support them."""
        tags = emotion.get("tags", [])
        
        if not tags:
            return text
        
        # For models supporting inline tags
        for tag in tags:
            if tag == "[laugh]" and self.engine == "chatterbox":
                text += " [laughs]"
            elif tag == "[sigh]" and self.engine == "chatterbox":
                text = "[sighs] " + text
            elif tag == "[pause]":
                text = text.replace(". ", "... ", 1)
        
        return text
    
    def set_voice(self, preset: str = None, clone_path: str = None):
        """Change voice preset or clone reference."""
        if clone_path:
            self.mode = "clone"
            self.clone_audio = clone_path
            logger.info(f"Voice cloned from: {clone_path}")
        elif preset:
            self.mode = "preset"
            self.preset = preset
            logger.info(f"Voice preset: {preset}")
