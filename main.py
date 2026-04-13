"""Nova — Main Entry Point.

Usage:
    python main.py                    # Voice + Vision mode (full experience)
    python main.py --no-vision        # Voice only
    python main.py --mode text        # Text mode (no mic needed)
    python main.py --mode api         # FastAPI server
    python main.py --train            # Train RL policy offline
"""

import asyncio
import argparse
import yaml
import sys
import os
import uuid
import logging

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.agents.orchestrator import Orchestrator
from src.memory.storage_factory import StorageFactory
from src.personality.evolution_engine import PersonalityEvolutionEngine
from src.utils.logger import setup_logging
from src.utils.permissions import PermissionManager


def load_config(path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


async def run_text_mode(config: dict):
    """Run Nova in text-only mode (no voice/vision needed)."""
    print("\n" + "="*60)
    print("  🧠 Nova — Your AI Companion")
    print("  Text Mode | Type 'quit' to exit")
    print("="*60 + "\n")
    
    # Initialize
    storage = StorageFactory.create(config)
    personality = PersonalityEvolutionEngine(
        config, config.get("local", {}).get("storage_path", "./data")
    )
    orchestrator = Orchestrator(config, personality_engine=personality)
    
    await orchestrator.initialize()
    
    # User setup
    user_id = "default_user"
    
    # Try to load existing personality
    if not personality.load(user_id):
        print("Nova: Hey, I'm brand new here. I don't really know you yet,")
        print("        so I might be a bit awkward at first. Just talk to me")
        print("        like you'd talk to anyone. I'll figure out our vibe")
        print("        as we go. What should I call you?\n")
    else:
        print(f"Nova: Hey! Welcome back. (personality v{personality.version})\n")
    
    session_id = orchestrator.start_session(user_id)
    
    try:
        while True:
            # Get user input
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            
            if not user_input:
                continue
            
            if user_input.lower() in ["quit", "exit", "bye", "goodbye"]:
                print("\nNova: Take care! I'll remember everything for next time. 💙\n")
                break
            
            if user_input.lower() == "/personality":
                state = personality.get_current_state()
                print(f"\n📊 Personality State (v{state.get('version', 0)}):")
                for trait, value in state.items():
                    if isinstance(value, float):
                        bar = "█" * int(value * 20) + "░" * (20 - int(value * 20))
                        print(f"  {trait:15s} [{bar}] {value:.2f}")
                print()
                continue
            
            if user_input.lower() == "/history":
                sessions = await storage.list_sessions(user_id)
                print(f"\n📁 Sessions: {len(sessions)}")
                for s in sessions[-5:]:
                    print(f"  - {s}")
                print()
                continue
            
            if user_input.lower() == "/delete":
                confirm = input("Delete ALL your data? Type 'yes' to confirm: ")
                if confirm.lower() == "yes":
                    await storage.delete_user_data(user_id)
                    print("All data deleted.\n")
                continue
            
            # Process message
            result = await orchestrator.process_message(
                user_id=user_id,
                text=user_input,
            )
            
            # Display response
            response = result["response_text"]
            safety = result.get("safety_level", "safe")
            intervention = result.get("intervention_type", "")
            
            # Color coding for safety level
            if safety == "crisis":
                print(f"\n🔴 Nova: {response}\n")
            elif safety in ["high_risk", "elevated"]:
                print(f"\n🟡 Nova: {response}\n")
            else:
                print(f"\nNova: {response}\n")
            
            # Show tool action requests
            for action in result.get("tool_actions", []):
                if action.get("requires_confirmation"):
                    print(f"  🔧 [Action requested: {action.get('type')}]")
                    confirm = input("  Approve? (yes/no): ")
                    if confirm.lower() == "yes":
                        print("  ✅ Action approved (would execute in production)")
                    else:
                        print("  ❌ Action denied")
    
    finally:
        # End session and save
        summary = await orchestrator.end_session(user_id)
        personality.save(user_id)
        await orchestrator.shutdown()
        
        if summary:
            print(f"Session saved: {summary.get('session_id', 'unknown')}")


async def run_voice_mode(config: dict, enable_vision: bool = True):
    """Run Nova in voice mode with optional vision."""
    print("\n" + "="*60)
    print("  🧠 Nova — Your AI Companion")
    print(f"  Voice Mode {'+ Vision' if enable_vision else ''}")
    print("  Press Ctrl+C to stop")
    print("="*60 + "\n")
    
    # Initialize components
    storage = StorageFactory.create(config)
    personality = PersonalityEvolutionEngine(
        config, config.get("local", {}).get("storage_path", "./data")
    )
    orchestrator = Orchestrator(config, personality_engine=personality)
    await orchestrator.initialize()
    
    # Initialize voice
    from src.voice.stt import SpeechToText
    from src.voice.tts import TextToSpeech
    from src.voice.emotion_detector import VoiceEmotionDetector
    
    stt = SpeechToText(config)
    tts = TextToSpeech(config)
    emotion_detector = VoiceEmotionDetector(config)
    
    stt.initialize()
    tts.initialize()
    
    # Initialize vision
    vision = None
    if enable_vision:
        from src.voice.vision import VisionModule
        vision = VisionModule(config)
        vision.initialize()
    
    user_id = "default_user"
    personality.load(user_id)
    orchestrator.start_session(user_id)
    
    print("🎤 Listening... (speak naturally)\n")
    
    try:
        import sounddevice as sd
        import numpy as np
        import tempfile
        import soundfile as sf
        
        sample_rate = 16000
        
        while True:
            # Record audio (simplified — press Enter to start/stop)
            input("Press Enter to speak (or 'q' to quit)...")
            
            print("🔴 Recording... (press Enter to stop)")
            
            audio_chunks = []
            recording = True
            
            def callback(indata, frames, time, status):
                if recording:
                    audio_chunks.append(indata.copy())
            
            stream = sd.InputStream(
                samplerate=sample_rate, channels=1,
                dtype="float32", callback=callback
            )
            stream.start()
            input()  # Wait for Enter to stop
            recording = False
            stream.stop()
            stream.close()
            
            if not audio_chunks:
                continue
            
            audio = np.concatenate(audio_chunks, axis=0).squeeze()
            
            # Transcribe
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, audio, sample_rate)
                result = stt.transcribe(f.name)
                os.unlink(f.name)
            
            text = result.get("text", "").strip()
            if not text:
                print("(didn't catch that)\n")
                continue
            
            print(f"You: {text}")
            
            # Extract voice features
            audio_features = emotion_detector.extract_features(audio, sample_rate)
            
            # Capture vision if available
            vision_features = {}
            if vision and vision.should_capture():
                vision_features = vision.capture_and_analyze()
            
            # Process through pipeline
            response = await orchestrator.process_message(
                user_id=user_id,
                text=text,
                audio_features=audio_features,
                vision_features=vision_features,
            )
            
            print(f"Nova: {response['response_text']}\n")
            
            # Speak the response
            tts.synthesize(
                response["response_text"],
                emotion=response.get("response_emotion", {}),
            )
    
    except KeyboardInterrupt:
        print("\n\nShutting down...")
    finally:
        summary = await orchestrator.end_session(user_id)
        personality.save(user_id)
        if vision:
            vision.shutdown()
        await orchestrator.shutdown()


async def run_api_mode(config: dict):
    """Run Nova as a FastAPI server."""
    import uvicorn
    from src.api.server import create_app
    
    storage = StorageFactory.create(config)
    personality = PersonalityEvolutionEngine(
        config, config.get("local", {}).get("storage_path", "./data")
    )
    orchestrator = Orchestrator(config, personality_engine=personality)
    await orchestrator.initialize()
    
    app = create_app(orchestrator, config)
    
    host = config.get("api", {}).get("host", "0.0.0.0")
    port = config.get("api", {}).get("port", 8000)
    
    config_uvicorn = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config_uvicorn)
    await server.serve()


def run_training(config: dict):
    """Train RL policy offline against simulated users."""
    from src.rl.trainer import PPOTrainer
    
    print("\n" + "="*60)
    print("  🧠 Nova — RL Policy Training")
    print("="*60 + "\n")
    
    trainer = PPOTrainer(config)
    
    # Try to load existing policy
    policy_path = os.path.join(
        config.get("local", {}).get("storage_path", "./data"),
        "models", "policy"
    )
    os.makedirs(policy_path, exist_ok=True)
    
    if trainer.load_policy(os.path.join(policy_path, "best_policy.pt")):
        print("Loaded existing policy — continuing training\n")
    
    num_episodes = config.get("rl", {}).get("simulation", {}).get("num_episodes", 1000)
    
    history = trainer.train_offline(
        num_episodes=num_episodes,
        save_path=policy_path,
    )
    
    print(f"\nTraining complete. {len(history)} checkpoints saved.")
    print(f"Policy saved to: {policy_path}")


def main():
    parser = argparse.ArgumentParser(description="Nova — AI Companion")
    parser.add_argument("--mode", choices=["voice", "text", "api"], default="text",
                       help="Interaction mode")
    parser.add_argument("--no-vision", action="store_true",
                       help="Disable camera/vision")
    parser.add_argument("--config", default="config/config.yaml",
                       help="Config file path")
    parser.add_argument("--train", action="store_true",
                       help="Train RL policy offline")
    parser.add_argument("--user", default="default_user",
                       help="User ID")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Setup logging
    setup_logging(config)
    
    if args.train:
        run_training(config)
        return
    
    if args.mode == "text":
        asyncio.run(run_text_mode(config))
    elif args.mode == "voice":
        asyncio.run(run_voice_mode(config, enable_vision=not args.no_vision))
    elif args.mode == "api":
        asyncio.run(run_api_mode(config))


if __name__ == "__main__":
    main()
