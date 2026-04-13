"""Emotion Detector — Extract emotional features from voice audio."""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class VoiceEmotionDetector:
    """Extracts prosodic and emotional features from voice audio.
    
    Features extracted:
    - Pitch (F0): mean, std, contour
    - Energy: RMS energy level
    - Speech rate: syllables per second
    - Pause ratio: silence vs. speech
    - Jitter: pitch perturbation (stress indicator)
    - Shimmer: amplitude perturbation
    - MFCC: spectral features for emotion classification
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.sample_rate = 16000
    
    def extract_features(self, audio: np.ndarray, sr: int = 16000) -> dict:
        """Extract all prosodic features from audio."""
        if audio is None or len(audio) == 0:
            return {}
        
        try:
            import librosa
            
            # Ensure correct format
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            if sr != self.sample_rate:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
                sr = self.sample_rate
            
            features = {}
            
            # Pitch (F0)
            f0, voiced_flag, _ = librosa.pyin(
                audio, fmin=50, fmax=500, sr=sr
            )
            f0_valid = f0[~np.isnan(f0)] if f0 is not None else np.array([])
            
            if len(f0_valid) > 0:
                features["pitch_mean"] = float(np.mean(f0_valid))
                features["pitch_std"] = float(np.std(f0_valid))
                features["pitch_range"] = float(np.ptp(f0_valid))
            else:
                features["pitch_mean"] = 0.0
                features["pitch_std"] = 0.0
                features["pitch_range"] = 0.0
            
            # Energy
            rms = librosa.feature.rms(y=audio)[0]
            features["energy"] = float(np.mean(rms))
            features["energy_std"] = float(np.std(rms))
            
            # Speech rate (estimate from onset detection)
            onsets = librosa.onset.onset_detect(y=audio, sr=sr)
            duration = len(audio) / sr
            features["speech_rate"] = float(len(onsets) / max(duration, 0.01))
            
            # Pause detection
            silence_threshold = np.mean(rms) * 0.3
            silence_frames = np.sum(rms < silence_threshold)
            total_frames = len(rms)
            features["pause_ratio"] = float(silence_frames / max(total_frames, 1))
            
            # Spectral features
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
            features["spectral_centroid_mean"] = float(np.mean(spectral_centroid))
            
            # Zero crossing rate (rough vs smooth speech)
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            features["zcr_mean"] = float(np.mean(zcr))
            
            # Jitter (pitch perturbation — stress indicator)
            if len(f0_valid) > 1:
                jitter = np.mean(np.abs(np.diff(f0_valid))) / np.mean(f0_valid)
                features["jitter"] = float(jitter)
            else:
                features["jitter"] = 0.0
            
            # Duration
            features["duration"] = float(duration)
            
            # MFCC (for downstream emotion classification)
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            features["mfcc_mean"] = np.mean(mfcc, axis=1).tolist()
            
            return features
        
        except ImportError:
            logger.warning("librosa not available — skipping voice features")
            return {}
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            return {}
    
    def classify_emotion(self, features: dict) -> dict:
        """Classify emotion from extracted features.
        
        Rule-based classification. In production, replace with
        a fine-tuned wav2vec2 emotion classifier.
        """
        if not features:
            return {"emotion": "neutral", "confidence": 0.0}
        
        pitch_std = features.get("pitch_std", 0)
        energy = features.get("energy", 0)
        speech_rate = features.get("speech_rate", 0)
        pause_ratio = features.get("pause_ratio", 0)
        jitter = features.get("jitter", 0)
        
        # Simple rule-based emotion detection
        scores = {
            "neutral": 0.5,
            "happy": 0.0,
            "sad": 0.0,
            "angry": 0.0,
            "anxious": 0.0,
            "tired": 0.0,
        }
        
        # High pitch variation + high energy = happy/excited
        if pitch_std > 30 and energy > 0.05:
            scores["happy"] += 0.4
        
        # Low energy + low speech rate + high pause ratio = sad/tired
        if energy < 0.02 and speech_rate < 2.5:
            scores["sad"] += 0.3
            scores["tired"] += 0.2
        
        # High energy + high speech rate + high jitter = angry/anxious
        if energy > 0.06 and speech_rate > 4.0:
            scores["angry"] += 0.3
        if jitter > 0.03 and speech_rate > 3.5:
            scores["anxious"] += 0.3
        
        # High pause ratio = hesitant/anxious
        if pause_ratio > 0.4:
            scores["anxious"] += 0.2
        
        # Low everything = tired
        if energy < 0.015 and speech_rate < 2.0:
            scores["tired"] += 0.4
        
        # Find primary emotion
        primary = max(scores, key=scores.get)
        confidence = scores[primary]
        
        return {
            "emotion": primary,
            "confidence": float(confidence),
            "scores": {k: round(v, 3) for k, v in scores.items()},
        }
