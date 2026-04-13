"""Setup Models — Downloads all required open-source models.

Run once: python setup_models.py

Total download: ~8GB (with 4-bit quantization)
"""

import os
import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)


def download_gguf():
    """Download pre-quantized GGUF model for llama.cpp."""
    logger.info("📥 Downloading GGUF model: DeepSeek-R1-7B Q4_K_M...")
    try:
        from src.inference.llama_server import download_gguf_model
        path = download_gguf_model(
            quantization="Q4_K_M",
            output_dir="./data/models",
        )
        if path:
            logger.info(f"  ✅ GGUF model ready: {path}")
            logger.info("  To use: set inference.model_path in config/config.yaml")
        else:
            logger.info("  ℹ️ Auto-download failed. Download manually:")
            logger.info("     huggingface-cli download bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf --local-dir ./data/models")
    except Exception as e:
        logger.warning(f"  ⚠️ GGUF download failed: {e}")


def download_reasoning_model():
    """Download DeepSeek-R1-Distill-Qwen-7B."""
    logger.info("📥 Downloading reasoning model: DeepSeek-R1-Distill-Qwen-7B...")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
        logger.info(f"  Downloading tokenizer: {model_name}")
        AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        logger.info(f"  Downloading model (4-bit): {model_name}")
        # Just download, don't load into GPU
        from huggingface_hub import snapshot_download
        snapshot_download(model_name)
        
        logger.info("  ✅ Reasoning model ready")
    except Exception as e:
        logger.warning(f"  ⚠️ Reasoning model download failed: {e}")
        logger.info("  You can download manually from: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")


def download_whisper():
    """Download Whisper STT model."""
    logger.info("📥 Downloading STT model: Whisper base...")
    try:
        import whisper
        whisper.load_model("base")
        logger.info("  ✅ Whisper ready")
    except Exception as e:
        logger.warning(f"  ⚠️ Whisper download failed: {e}")
        logger.info("  Install: pip install openai-whisper")


def download_embeddings():
    """Download sentence embedding model for RAG."""
    logger.info("📥 Downloading embedding model: all-MiniLM-L6-v2...")
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        logger.info("  ✅ Embedding model ready")
    except Exception as e:
        logger.warning(f"  ⚠️ Embedding model download failed: {e}")


def download_emotion_model():
    """Download text emotion classification model."""
    logger.info("📥 Downloading emotion model: distilroberta-emotion...")
    try:
        from transformers import pipeline
        pipeline("sentiment-analysis", model="j-hartmann/emotion-english-distilroberta-base")
        logger.info("  ✅ Emotion model ready")
    except Exception as e:
        logger.warning(f"  ⚠️ Emotion model download failed: {e}")


def check_tts():
    """Check TTS availability."""
    logger.info("📥 Checking TTS availability...")
    try:
        from chatterbox.tts import ChatterboxTTS
        logger.info("  ✅ Chatterbox TTS available")
    except ImportError:
        logger.info("  ℹ️ Chatterbox not installed. Install with: pip install chatterbox-tts")
        try:
            import pyttsx3
            logger.info("  ✅ Fallback TTS (pyttsx3) available")
        except ImportError:
            logger.warning("  ⚠️ No TTS available. Install: pip install pyttsx3")


def create_directories():
    """Create required directories."""
    dirs = ["data/users", "logs", "data/models/policy"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    logger.info("📁 Directories created")


def main():
    print("\n" + "=" * 60)
    print("  🧠 Nova — Model Setup")
    print("  This will download ~8GB of model files")
    print("=" * 60 + "\n")
    
    create_directories()
    
    # Core models
    download_embeddings()
    download_emotion_model()
    download_whisper()
    check_tts()
    
    # Large model — two options
    print()
    print("Choose reasoning model format:")
    print("  1. GGUF (recommended) — llama.cpp + TurboQuant, runs on 8GB GPU (~4.5GB)")
    print("  2. HuggingFace — transformers + bitsandbytes, needs more RAM (~4.5GB)")
    print("  3. Skip — download later")
    choice = input("Choice [1/2/3]: ").strip()
    
    if choice == "1":
        download_gguf()
    elif choice == "2":
        download_reasoning_model()
    else:
        logger.info("⏭️ Skipping reasoning model (can download later)")
    
    print("\n" + "=" * 60)
    print("  ✅ Setup complete!")
    print()
    print("  Run Nova:")
    print("    python main.py              # Text mode")
    print("    python main.py --mode voice  # Voice mode")
    print("    python main.py --train       # Train RL policy")
    print()
    print("  Memory report (TurboQuant):")
    print("    python -m src.inference.llama_server")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
