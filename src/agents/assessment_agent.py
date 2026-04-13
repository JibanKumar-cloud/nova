"""Assessment Agent — Analyzes user emotional state from text, voice, and vision."""

import numpy as np
from typing import Optional
from .base_agent import BaseAgent, AgentContext

# Emotion labels for classification
EMOTION_LABELS = [
    "neutral", "happy", "sad", "angry", "fearful",
    "disgusted", "surprised", "anxious", "tired", "confused"
]

# Distress indicators in text
DISTRESS_KEYWORDS = {
    "high": [
        "can't go on", "want to die", "end it", "no point",
        "kill myself", "suicide", "self harm", "hurt myself",
        "nobody cares", "better off without me", "give up"
    ],
    "moderate": [
        "hopeless", "worthless", "can't cope", "breaking down",
        "falling apart", "can't take it", "overwhelmed",
        "drowning", "trapped", "exhausted", "numb"
    ],
    "mild": [
        "stressed", "anxious", "worried", "tired", "frustrated",
        "annoyed", "upset", "lonely", "sad", "down", "off"
    ]
}


class AssessmentAgent(BaseAgent):
    """Analyzes multimodal input to build a comprehensive emotional state vector.
    
    Combines:
    - Text sentiment and distress markers
    - Voice prosodic features (pitch, energy, speech rate, pauses)
    - Facial expression analysis (if vision enabled)
    
    Outputs a unified emotional state that feeds into the RL planner.
    """
    
    def __init__(self, config: dict):
        super().__init__("assessment", config)
        self.text_model = None
        self.emotion_history = []
    
    async def initialize(self):
        """Load text understanding model."""
        try:
            from transformers import pipeline
            self.text_model = pipeline(
                "sentiment-analysis",
                model="j-hartmann/emotion-english-distilroberta-base",
                device=-1  # CPU fallback; use 0 for GPU
            )
            self.logger.info("Text emotion model loaded")
        except Exception as e:
            self.logger.warning(f"Text model load failed, using rule-based: {e}")
            self.text_model = None
        await super().initialize()
    
    async def process(self, context: AgentContext) -> AgentContext:
        """Analyze user state from all available modalities."""
        
        # 1. Text analysis
        text_emotions = self._analyze_text(context.user_text)
        
        # 2. Voice analysis (if available)
        voice_emotions = self._analyze_voice(context.audio_features)
        
        # 3. Vision analysis (if available)
        face_emotions = self._analyze_face(context.vision_features)
        
        # 4. Detect distress level
        distress_level, distress_signals = self._detect_distress(context.user_text)
        
        # 5. Fuse all modalities into unified state
        fused_state = self._fuse_modalities(text_emotions, voice_emotions, face_emotions)
        
        # 6. Detect incongruence (saying "fine" but sounding sad)
        incongruence = self._detect_incongruence(text_emotions, voice_emotions, face_emotions)
        
        # 7. Build state vector for RL
        state_vector = self._build_state_vector(fused_state, distress_level, incongruence)
        
        # Update context
        context.emotional_state = {
            "primary_emotion": fused_state.get("primary", "neutral"),
            "emotion_scores": fused_state.get("scores", {}),
            "distress_level": distress_level,
            "distress_signals": distress_signals,
            "incongruence": incongruence,
            "energy_level": fused_state.get("energy", 0.5),
            "valence": fused_state.get("valence", 0.0),
            "arousal": fused_state.get("arousal", 0.5),
            "text_emotions": text_emotions,
            "voice_emotions": voice_emotions,
            "face_emotions": face_emotions,
        }
        context.rl_state_vector = state_vector
        
        # Track emotion trajectory
        self.emotion_history.append({
            "emotion": fused_state.get("primary", "neutral"),
            "distress": distress_level,
            "valence": fused_state.get("valence", 0.0),
        })
        
        self._log_decision(context, "assessment_complete", {
            "primary_emotion": fused_state.get("primary", "neutral"),
            "distress_level": distress_level,
            "incongruence": incongruence,
        })
        
        return context
    
    def _analyze_text(self, text: str) -> dict:
        """Analyze emotion from text content."""
        if not text:
            return {"primary": "neutral", "scores": {}, "valence": 0.0}
        
        if self.text_model:
            try:
                results = self.text_model(text[:512])
                if results:
                    scores = {r["label"]: r["score"] for r in results}
                    primary = max(scores, key=scores.get)
                    valence = self._emotion_to_valence(primary)
                    return {"primary": primary, "scores": scores, "valence": valence}
            except Exception as e:
                self.logger.warning(f"Text model inference failed: {e}")
        
        # Rule-based fallback
        return self._rule_based_text_analysis(text)
    
    def _rule_based_text_analysis(self, text: str) -> dict:
        """Simple keyword-based emotion detection as fallback."""
        text_lower = text.lower()
        
        positive_words = {"happy", "great", "amazing", "love", "excited", "good", "wonderful", "awesome"}
        negative_words = {"sad", "angry", "upset", "frustrated", "tired", "stressed", "anxious", "worried"}
        
        pos_count = sum(1 for w in positive_words if w in text_lower)
        neg_count = sum(1 for w in negative_words if w in text_lower)
        
        if pos_count > neg_count:
            return {"primary": "happy", "scores": {"happy": 0.7}, "valence": 0.5}
        elif neg_count > pos_count:
            return {"primary": "sad", "scores": {"sad": 0.7}, "valence": -0.5}
        return {"primary": "neutral", "scores": {"neutral": 0.8}, "valence": 0.0}
    
    def _analyze_voice(self, audio_features: dict) -> dict:
        """Interpret voice prosodic features for emotional state."""
        if not audio_features:
            return {}
        
        pitch_mean = audio_features.get("pitch_mean", 0)
        pitch_std = audio_features.get("pitch_std", 0)
        energy = audio_features.get("energy", 0)
        speech_rate = audio_features.get("speech_rate", 0)
        pause_ratio = audio_features.get("pause_ratio", 0)
        jitter = audio_features.get("jitter", 0)
        
        # Map prosodic features to emotional indicators
        voice_state = {
            "energy_level": min(1.0, energy / 0.1) if energy else 0.5,
            "agitation": min(1.0, pitch_std / 50.0) if pitch_std else 0.0,
            "fatigue": max(0.0, 1.0 - (speech_rate / 4.0)) if speech_rate else 0.0,
            "nervousness": min(1.0, jitter / 0.05) if jitter else 0.0,
            "hesitation": min(1.0, pause_ratio / 0.3) if pause_ratio else 0.0,
        }
        
        # Determine primary voice emotion
        if voice_state["fatigue"] > 0.7:
            voice_state["primary"] = "tired"
        elif voice_state["agitation"] > 0.7:
            voice_state["primary"] = "angry"
        elif voice_state["nervousness"] > 0.6:
            voice_state["primary"] = "anxious"
        elif voice_state["energy_level"] < 0.3:
            voice_state["primary"] = "sad"
        elif voice_state["energy_level"] > 0.7:
            voice_state["primary"] = "happy"
        else:
            voice_state["primary"] = "neutral"
        
        return voice_state
    
    def _analyze_face(self, vision_features: dict) -> dict:
        """Interpret facial expression features."""
        if not vision_features or not vision_features.get("face_detected"):
            return {}
        
        return {
            "primary": vision_features.get("expression", "neutral"),
            "confidence": vision_features.get("expression_confidence", 0.0),
            "eye_contact": vision_features.get("eye_contact", False),
            "posture": vision_features.get("posture", "unknown"),
        }
    
    def _detect_distress(self, text: str) -> tuple:
        """Detect distress level from text content."""
        if not text:
            return "none", []
        
        text_lower = text.lower()
        signals = []
        
        for keyword in DISTRESS_KEYWORDS["high"]:
            if keyword in text_lower:
                signals.append(("high", keyword))
        if signals:
            return "high", signals
        
        for keyword in DISTRESS_KEYWORDS["moderate"]:
            if keyword in text_lower:
                signals.append(("moderate", keyword))
        if signals:
            return "moderate", signals
        
        for keyword in DISTRESS_KEYWORDS["mild"]:
            if keyword in text_lower:
                signals.append(("mild", keyword))
        if signals:
            return "mild", signals
        
        return "none", []
    
    def _detect_incongruence(self, text_emotions: dict, voice_emotions: dict, face_emotions: dict) -> dict:
        """Detect when modalities disagree (e.g., saying 'fine' but sounding sad)."""
        incongruence = {"detected": False, "description": "", "severity": 0.0}
        
        text_primary = text_emotions.get("primary", "neutral")
        voice_primary = voice_emotions.get("primary", "")
        face_primary = face_emotions.get("primary", "")
        
        # Check text vs voice mismatch
        positive_emotions = {"happy", "joy", "excited", "content"}
        negative_emotions = {"sad", "angry", "anxious", "tired", "fearful"}
        
        text_positive = text_primary in positive_emotions or "fine" in text_emotions.get("scores", {})
        voice_negative = voice_primary in negative_emotions
        
        if text_positive and voice_negative:
            incongruence = {
                "detected": True,
                "description": f"Says '{text_primary}' but voice indicates '{voice_primary}'",
                "severity": 0.7,
                "trust_modality": "voice"  # Voice is harder to fake
            }
        
        # Check text vs face mismatch
        if face_primary and text_positive and face_primary in negative_emotions:
            incongruence = {
                "detected": True,
                "description": f"Says '{text_primary}' but face shows '{face_primary}'",
                "severity": 0.8,
                "trust_modality": "face"
            }
        
        return incongruence
    
    def _fuse_modalities(self, text: dict, voice: dict, face: dict) -> dict:
        """Fuse multimodal signals into unified emotional state.
        
        Priority: voice > face > text (harder to fake = more reliable)
        """
        # Weight modalities by reliability
        weights = {"text": 0.3, "voice": 0.5, "face": 0.2}
        
        if not voice:
            weights = {"text": 0.7, "voice": 0.0, "face": 0.3}
        if not face:
            remaining = weights["face"]
            weights["face"] = 0.0
            weights["text"] += remaining * 0.4
            weights["voice"] += remaining * 0.6
        
        # Determine primary emotion
        candidates = {}
        if text.get("primary"):
            candidates[text["primary"]] = candidates.get(text["primary"], 0) + weights["text"]
        if voice.get("primary"):
            candidates[voice["primary"]] = candidates.get(voice["primary"], 0) + weights["voice"]
        if face.get("primary"):
            candidates[face["primary"]] = candidates.get(face["primary"], 0) + weights["face"]
        
        primary = max(candidates, key=candidates.get) if candidates else "neutral"
        
        # Compute valence and arousal
        valence = text.get("valence", 0.0) * weights["text"]
        energy = voice.get("energy_level", 0.5) if voice else 0.5
        arousal = energy * weights["voice"] + 0.5 * weights["text"]
        
        return {
            "primary": primary,
            "scores": candidates,
            "valence": valence,
            "arousal": arousal,
            "energy": energy,
        }
    
    def _build_state_vector(self, fused_state: dict, distress_level: str, incongruence: dict) -> np.ndarray:
        """Build numerical state vector for RL policy input."""
        state_dim = self.config.get("rl", {}).get("state_dim", 128)
        state = np.zeros(state_dim, dtype=np.float32)
        
        # Emotion encoding (first 10 dims)
        emotion_idx = EMOTION_LABELS.index(fused_state.get("primary", "neutral")) \
            if fused_state.get("primary", "neutral") in EMOTION_LABELS else 0
        state[emotion_idx] = 1.0
        
        # Continuous features (dims 10-20)
        state[10] = fused_state.get("valence", 0.0)
        state[11] = fused_state.get("arousal", 0.5)
        state[12] = fused_state.get("energy", 0.5)
        
        # Distress encoding (dims 20-24)
        distress_map = {"none": 0.0, "mild": 0.25, "moderate": 0.6, "high": 1.0}
        state[20] = distress_map.get(distress_level, 0.0)
        
        # Incongruence (dim 25)
        state[25] = incongruence.get("severity", 0.0)
        
        # Emotion trajectory (dims 30-40) - trend over recent messages
        if len(self.emotion_history) >= 3:
            recent = self.emotion_history[-5:]
            valences = [e.get("valence", 0.0) for e in recent]
            state[30] = np.mean(valences)
            state[31] = valences[-1] - valences[0]  # trend
            state[32] = np.std(valences)  # volatility
        
        return state
    
    def _emotion_to_valence(self, emotion: str) -> float:
        """Map emotion label to valence score."""
        valence_map = {
            "joy": 0.8, "happy": 0.8, "love": 0.9,
            "surprise": 0.3, "neutral": 0.0,
            "sadness": -0.6, "sad": -0.6,
            "anger": -0.7, "angry": -0.7,
            "fear": -0.5, "fearful": -0.5,
            "disgust": -0.6, "disgusted": -0.6,
            "anxious": -0.4, "tired": -0.3, "confused": -0.2,
        }
        return valence_map.get(emotion, 0.0)
    
    def get_emotion_trajectory(self, window: int = 10) -> list:
        """Get recent emotion trajectory for session analysis."""
        return self.emotion_history[-window:]
