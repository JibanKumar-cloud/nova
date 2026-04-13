"""Personality Cloner — Extract personality and voice style from reference media.

Given a YouTube link, audio file, or video clip, this module:
1. Extracts audio → clones voice into TTS
2. Extracts transcript → analyzes communication style
3. Builds a personality profile that the LLM adopts

The AI doesn't BECOME that person. It captures their ENERGY:
- Vocabulary patterns
- Sentence structure
- Humor style
- How they give advice
- Energy level and emotional expressiveness
- Catchphrases and verbal habits
"""

import os
import json
import re
import logging
import numpy as np
from typing import Optional, Dict, List
from datetime import datetime
from collections import Counter

logger = logging.getLogger(__name__)


class PersonalityCloner:
    """Extracts personality traits and voice from reference media."""
    
    def __init__(self, config: dict):
        self.config = config
        self.output_dir = config.get("local", {}).get("storage_path", "./data") + "/cloned_personalities"
        os.makedirs(self.output_dir, exist_ok=True)
    
    async def clone_from_audio(self, audio_path: str, name: str = "custom") -> Dict:
        """Clone personality + voice from an audio file.
        
        Args:
            audio_path: Path to audio file (mp3, wav, m4a)
            name: Name for this personality profile
        
        Returns:
            Dict with voice_reference path and personality profile
        """
        result = {
            "name": name,
            "voice_reference": None,
            "personality": {},
            "source": audio_path,
        }
        
        # 1. Extract voice reference for TTS cloning
        voice_ref = self._prepare_voice_reference(audio_path)
        result["voice_reference"] = voice_ref
        
        # 2. Transcribe to get text
        transcript = await self._transcribe(audio_path)
        
        # 3. Analyze communication style from transcript
        if transcript:
            personality = self._analyze_communication_style(transcript)
            result["personality"] = personality
        
        # 4. Analyze voice prosody for energy/emotion profile
        prosody = self._analyze_prosody(audio_path)
        if prosody:
            result["personality"]["voice_profile"] = prosody
        
        # Save profile
        self._save_profile(name, result)
        
        logger.info(f"Personality cloned from audio: {name}")
        return result
    
    async def clone_from_youtube(self, url: str, name: str = "custom") -> Dict:
        """Clone personality from a YouTube video.
        
        Downloads audio, transcribes, analyzes personality.
        """
        logger.info(f"Cloning personality from YouTube: {url}")
        
        # Download audio from YouTube
        audio_path = self._download_youtube_audio(url)
        if not audio_path:
            logger.error("YouTube download failed")
            return {}
        
        # Clone from the downloaded audio
        result = await self.clone_from_audio(audio_path, name)
        result["source"] = url
        result["source_type"] = "youtube"
        
        return result
    
    async def clone_from_transcript(self, text: str, name: str = "custom") -> Dict:
        """Clone personality from text only (no voice).
        
        Useful when you have chat logs, tweets, or written content
        from someone whose communication style you want to capture.
        """
        personality = self._analyze_communication_style(text)
        
        result = {
            "name": name,
            "voice_reference": None,
            "personality": personality,
            "source": "text_input",
            "source_type": "transcript",
        }
        
        self._save_profile(name, result)
        logger.info(f"Personality cloned from text: {name}")
        return result
    
    def _analyze_communication_style(self, text: str) -> Dict:
        """Extract personality traits from text content."""
        if not text:
            return {}
        
        sentences = re.split(r'[.!?]+', text)
        words = text.lower().split()
        word_count = len(words)
        
        if word_count == 0:
            return {}
        
        profile = {}
        
        # ─── Vocabulary Analysis ───────────────────────────
        slang_words = {
            "bro", "dude", "bruh", "fam", "lowkey", "highkey", "bet",
            "fire", "sus", "cap", "fr", "ngl", "tbh", "deadass",
            "slay", "vibe", "mood", "periodt", "lit", "goated",
            "gonna", "wanna", "kinda", "gotta", "ya", "yeah", "nah",
        }
        formal_words = {
            "therefore", "furthermore", "consequently", "nevertheless",
            "regarding", "concerning", "indeed", "essentially",
            "subsequently", "fundamentally", "accordingly",
        }
        
        slang_count = sum(1 for w in words if w in slang_words)
        formal_count = sum(1 for w in words if w in formal_words)
        
        formality = 1.0 - min(1.0, slang_count / max(word_count * 0.05, 1))
        if formal_count > 3:
            formality = min(1.0, formality + 0.3)
        
        profile["formality"] = round(formality, 2)
        
        # Capture actual vocabulary used
        found_slang = [w for w in words if w in slang_words]
        profile["learned_vocabulary"] = list(set(found_slang))[:20]
        
        # ─── Sentence Structure ────────────────────────────
        avg_sentence_length = np.mean([len(s.split()) for s in sentences if s.strip()])
        
        if avg_sentence_length < 8:
            profile["directness"] = 0.8  # Short, punchy
        elif avg_sentence_length > 20:
            profile["directness"] = 0.3  # Long, flowing
        else:
            profile["directness"] = 0.5
        
        # ─── Humor Detection ──────────────────────────────
        humor_indicators = [
            "haha", "lol", "lmao", "😂", "funny", "joke", "kidding",
            "hilarious", "💀", "dead", "bruh", "stfu",
        ]
        humor_count = sum(1 for w in words if w in humor_indicators)
        profile["humor"] = round(min(1.0, humor_count / max(word_count * 0.02, 1)), 2)
        
        # ─── Sarcasm Detection ─────────────────────────────
        sarcasm_patterns = [
            "oh really", "sure thing", "yeah right", "totally",
            "wow shocking", "no way", "obviously", "clearly",
        ]
        text_lower = text.lower()
        sarcasm_count = sum(1 for p in sarcasm_patterns if p in text_lower)
        profile["sarcasm"] = round(min(0.85, sarcasm_count * 0.15), 2)
        
        # ─── Energy Level ─────────────────────────────────
        exclamation_count = text.count("!")
        caps_words = sum(1 for w in text.split() if w.isupper() and len(w) > 1)
        energy_score = (exclamation_count + caps_words) / max(word_count * 0.05, 1)
        profile["energy"] = round(min(1.0, max(0.2, energy_score)), 2)
        
        # ─── Question Style ───────────────────────────────
        question_count = text.count("?")
        rhetorical_patterns = ["right?", "you know?", "isn't it?", "don't you think?"]
        rhetorical_count = sum(1 for p in rhetorical_patterns if p in text_lower)
        profile["uses_rhetorical_questions"] = rhetorical_count > 2
        
        # ─── Empathy Indicators ────────────────────────────
        empathy_words = [
            "understand", "feel", "hear you", "must be", "that's tough",
            "i get it", "makes sense", "valid", "of course",
        ]
        empathy_count = sum(1 for p in empathy_words if p in text_lower)
        profile["warmth"] = round(min(1.0, max(0.5, 0.5 + empathy_count * 0.1)), 2)
        
        # ─── Push/Accountability Style ─────────────────────
        push_words = [
            "come on", "let's go", "stop", "enough", "seriously",
            "no excuses", "get up", "do it", "now", "right now",
        ]
        push_count = sum(1 for p in push_words if p in text_lower)
        profile["pushiness"] = round(min(0.9, push_count * 0.1), 2)
        
        # ─── Catchphrases ─────────────────────────────────
        # Find repeated 2-3 word phrases
        bigrams = [" ".join(words[i:i+2]) for i in range(len(words)-1)]
        trigrams = [" ".join(words[i:i+3]) for i in range(len(words)-2)]
        
        phrase_counts = Counter(bigrams + trigrams)
        catchphrases = [phrase for phrase, count in phrase_counts.most_common(20)
                       if count >= 3 and len(phrase) > 5]
        profile["catchphrases"] = catchphrases[:10]
        
        # ─── Example Responses (for prompt injection) ──────
        # Find sentences that look like advice or responses
        advice_sentences = []
        for sent in sentences:
            sent = sent.strip()
            if len(sent.split()) > 5 and any(w in sent.lower() for w in 
                ["you should", "try to", "just", "listen", "remember", "think about"]):
                advice_sentences.append(sent)
        profile["example_responses"] = advice_sentences[:5]
        
        profile["patience"] = round(1.0 - profile.get("pushiness", 0.2), 2)
        
        return profile
    
    def _analyze_prosody(self, audio_path: str) -> Optional[Dict]:
        """Analyze voice characteristics for energy/emotion baseline."""
        try:
            import librosa
            
            audio, sr = librosa.load(audio_path, sr=16000, duration=120)
            
            # Pitch analysis
            f0, voiced, _ = librosa.pyin(audio, fmin=50, fmax=500, sr=sr)
            f0_valid = f0[~np.isnan(f0)] if f0 is not None else np.array([])
            
            # Energy
            rms = librosa.feature.rms(y=audio)[0]
            
            # Speech rate
            onsets = librosa.onset.onset_detect(y=audio, sr=sr)
            duration = len(audio) / sr
            
            profile = {
                "pitch_mean": float(np.mean(f0_valid)) if len(f0_valid) > 0 else 0,
                "pitch_range": float(np.ptp(f0_valid)) if len(f0_valid) > 0 else 0,
                "energy_mean": float(np.mean(rms)),
                "speech_rate": float(len(onsets) / max(duration, 1)),
                "pitch_variability": float(np.std(f0_valid)) if len(f0_valid) > 0 else 0,
            }
            
            # Classify voice energy type
            if profile["energy_mean"] > 0.05 and profile["pitch_variability"] > 30:
                profile["voice_energy_type"] = "expressive"
            elif profile["energy_mean"] < 0.02:
                profile["voice_energy_type"] = "calm"
            else:
                profile["voice_energy_type"] = "moderate"
            
            return profile
        
        except Exception as e:
            logger.warning(f"Prosody analysis failed: {e}")
            return None
    
    def _prepare_voice_reference(self, audio_path: str) -> Optional[str]:
        """Extract a clean 10-second voice reference for TTS cloning."""
        try:
            import librosa
            import soundfile as sf
            
            audio, sr = librosa.load(audio_path, sr=24000)
            
            # Take a 10-second segment with good energy (not silence)
            segment_length = 10 * sr
            if len(audio) <= segment_length:
                best_segment = audio
            else:
                # Find the segment with highest average energy
                rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
                
                # Slide window to find best segment
                hop = sr  # 1 second hops
                best_start = 0
                best_energy = 0
                
                for start in range(0, len(audio) - segment_length, hop):
                    end = start + segment_length
                    segment_rms = np.mean(np.abs(audio[start:end]))
                    if segment_rms > best_energy:
                        best_energy = segment_rms
                        best_start = start
                
                best_segment = audio[best_start:best_start + segment_length]
            
            # Save reference clip
            ref_path = os.path.join(self.output_dir, "voice_reference.wav")
            sf.write(ref_path, best_segment, sr)
            
            logger.info(f"Voice reference saved: {ref_path} ({len(best_segment)/sr:.1f}s)")
            return ref_path
        
        except Exception as e:
            logger.warning(f"Voice reference extraction failed: {e}")
            return None
    
    def _download_youtube_audio(self, url: str) -> Optional[str]:
        """Download audio from YouTube video."""
        try:
            import subprocess
            
            output_path = os.path.join(self.output_dir, "youtube_audio.wav")
            
            # Try yt-dlp first (most reliable)
            cmd = [
                "yt-dlp",
                "-x", "--audio-format", "wav",
                "--audio-quality", "0",
                "-o", output_path,
                url,
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0 and os.path.exists(output_path):
                logger.info(f"YouTube audio downloaded: {output_path}")
                return output_path
            
            logger.warning(f"yt-dlp failed: {result.stderr}")
            logger.info("Install yt-dlp: pip install yt-dlp")
            return None
        
        except FileNotFoundError:
            logger.warning("yt-dlp not found. Install: pip install yt-dlp")
            return None
        except Exception as e:
            logger.warning(f"YouTube download failed: {e}")
            return None
    
    async def _transcribe(self, audio_path: str) -> Optional[str]:
        """Transcribe audio to text using Whisper."""
        try:
            import whisper
            model = whisper.load_model("base")
            result = model.transcribe(audio_path)
            transcript = result.get("text", "")
            logger.info(f"Transcribed: {len(transcript)} characters")
            return transcript
        except Exception as e:
            logger.warning(f"Transcription failed: {e}")
            return None
    
    def _save_profile(self, name: str, profile: Dict):
        """Save cloned personality profile to disk."""
        path = os.path.join(self.output_dir, f"{name}_profile.json")
        
        # Make numpy types serializable
        serializable = json.loads(json.dumps(profile, default=str))
        
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)
        
        logger.info(f"Profile saved: {path}")
    
    def load_profile(self, name: str) -> Optional[Dict]:
        """Load a previously cloned personality profile."""
        path = os.path.join(self.output_dir, f"{name}_profile.json")
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return None
    
    def list_profiles(self) -> List[str]:
        """List all saved personality profiles."""
        profiles = []
        if os.path.exists(self.output_dir):
            for f in os.listdir(self.output_dir):
                if f.endswith("_profile.json"):
                    profiles.append(f.replace("_profile.json", ""))
        return profiles
    
    def apply_profile_to_personality(self, profile: Dict, personality_engine) -> None:
        """Apply a cloned profile to the personality evolution engine.
        
        This sets the personality traits as a starting point,
        which then continues to evolve through interaction.
        """
        personality_data = profile.get("personality", {})
        
        trait_keys = ["humor", "sarcasm", "pushiness", "warmth", 
                     "directness", "energy", "patience", "formality"]
        
        for key in trait_keys:
            if key in personality_data:
                personality_engine.traits[key] = personality_data[key]
        
        # Apply vocabulary
        if personality_data.get("learned_vocabulary"):
            personality_engine.learned_vocabulary = personality_data["learned_vocabulary"]
        
        # Apply catchphrases as inside jokes / references
        if personality_data.get("catchphrases"):
            for phrase in personality_data["catchphrases"]:
                personality_engine.inside_jokes.append({
                    "ref": phrase,
                    "session": "cloned",
                    "timestamp": datetime.now().isoformat(),
                })
        
        # Apply example responses to communication insights
        if personality_data.get("example_responses"):
            personality_engine.communication_insights["example_style"] = personality_data["example_responses"]
        
        # Set voice reference
        voice_ref = profile.get("voice_reference")
        if voice_ref:
            personality_engine.communication_insights["voice_reference"] = voice_ref
        
        logger.info(f"Applied cloned profile: {profile.get('name', 'unknown')}")
