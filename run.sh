#!/bin/bash
# ═══════════════════════════════════════════════════════════
#  Nova — One-Click Setup & Run
#  
#  Clone the repo, run this script, everything works.
#  Usage:
#    chmod +x run.sh
#    ./run.sh              # Full setup + run text mode
#    ./run.sh --skip-train # Skip RL training
#    ./run.sh --voice      # Run in voice mode
#    ./run.sh --api        # Run as API server
#    ./run.sh --train-only # Only train RL policy
#    ./run.sh --memory     # Show memory budget report
# ═══════════════════════════════════════════════════════════

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ─── Parse Arguments ───────────────────────────────────────
SKIP_TRAIN=false
MODE="text"
TRAIN_ONLY=false
MEMORY_ONLY=false
SKIP_SETUP=false
FINETUNE=false

for arg in "$@"; do
    case $arg in
        --skip-train)  SKIP_TRAIN=true ;;
        --voice)       MODE="voice" ;;
        --api)         MODE="api" ;;
        --train-only)  TRAIN_ONLY=true ;;
        --memory)      MEMORY_ONLY=true ;;
        --skip-setup)  SKIP_SETUP=true ;;
        --finetune)    FINETUNE=true ;;
        --help|-h)
            echo "Usage: ./run.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  (none)         Full setup + train + run text mode"
            echo "  --skip-train   Skip RL training, go straight to chat"
            echo "  --skip-setup   Skip pip install (already installed)"
            echo "  --voice        Run in voice mode (needs mic)"
            echo "  --api          Run as FastAPI server"
            echo "  --train-only   Only train RL policy, then exit"
            echo "  --finetune     Fine-tune LLM on therapeutic datasets (needs GPU or Colab)"
            echo "  --memory       Show TurboQuant memory budget report"
            echo "  -h, --help     Show this help"
            exit 0
            ;;
    esac
done

echo -e "${BLUE}"
echo "  ╔══════════════════════════════════════════════╗"
echo "  ║  🧠 Nova — AI Companion Setup               ║"
echo "  ║  One script. Everything ready.               ║"
echo "  ╚══════════════════════════════════════════════╝"
echo -e "${NC}"

# ─── Memory Report Mode ───────────────────────────────────
if [ "$MEMORY_ONLY" = true ]; then
    python -m src.inference.llama_server
    exit 0
fi

# ─── Fine-tune Mode ───────────────────────────────────────
if [ "$FINETUNE" = true ]; then
    echo -e "${BLUE}Starting LoRA fine-tuning on therapeutic datasets...${NC}"
    echo "This trains the LLM to sound like a caring friend, not a chatbot."
    echo ""
    python src/training/finetune_lora.py --dataset all --epochs 3
    exit 0
fi

# ─── Step 1: Python Check ─────────────────────────────────
echo -e "${YELLOW}[1/7] Checking Python...${NC}"
if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo -e "${RED}Python 3.10+ required. Install from https://python.org${NC}"
    exit 1
fi

PYTHON=$(command -v python3 || command -v python)
PY_VERSION=$($PYTHON -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo -e "  ${GREEN}✓ Python $PY_VERSION${NC}"

# ─── Step 2: Virtual Environment ──────────────────────────
echo -e "${YELLOW}[2/7] Setting up virtual environment...${NC}"
if [ ! -d "venv" ]; then
    $PYTHON -m venv venv
    echo -e "  ${GREEN}✓ Virtual environment created${NC}"
else
    echo -e "  ${GREEN}✓ Virtual environment exists${NC}"
fi

# Activate
source venv/bin/activate 2>/dev/null || source venv/Scripts/activate 2>/dev/null

# ─── Step 3: Install Dependencies ─────────────────────────
if [ "$SKIP_SETUP" = false ]; then
    echo -e "${YELLOW}[3/7] Installing dependencies...${NC}"
    pip install --upgrade pip -q
    pip install -r requirements.txt -q 2>/dev/null
    echo -e "  ${GREEN}✓ Dependencies installed${NC}"
else
    echo -e "${YELLOW}[3/7] Skipping install (--skip-setup)${NC}"
fi

# ─── Step 4: Create Directories ───────────────────────────
echo -e "${YELLOW}[4/7] Creating directories...${NC}"
mkdir -p data/users data/models/policy logs
echo -e "  ${GREEN}✓ Directories ready${NC}"

# ─── Step 5: Download Models ──────────────────────────────
echo -e "${YELLOW}[5/7] Downloading models...${NC}"

# Embedding model (small, always download)
python -c "
try:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    print('  ✓ Embedding model ready')
except Exception as e:
    print(f'  ⚠ Embedding model failed: {e}')
" 2>/dev/null

# Emotion model (small, always download)
python -c "
try:
    from transformers import pipeline
    p = pipeline('sentiment-analysis', model='j-hartmann/emotion-english-distilroberta-base')
    print('  ✓ Emotion model ready')
except Exception as e:
    print(f'  ⚠ Emotion model failed: {e}')
" 2>/dev/null

# Whisper (small, always download)
python -c "
try:
    import whisper
    m = whisper.load_model('base')
    print('  ✓ Whisper STT ready')
except Exception as e:
    print(f'  ⚠ Whisper failed: {e}')
" 2>/dev/null

# GGUF reasoning model (large, check if exists)
GGUF_PATH="data/models/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf"
if [ -f "$GGUF_PATH" ]; then
    echo -e "  ${GREEN}✓ Reasoning model already downloaded${NC}"
else
    echo ""
    echo -e "  ${BLUE}Reasoning model not found.${NC}"
    echo "  Download DeepSeek-R1-7B Q4_K_M (~4.5GB)?"
    echo "  This is needed for intelligent responses."
    echo ""
    read -p "  Download now? [Y/n]: " DOWNLOAD_CHOICE
    DOWNLOAD_CHOICE=${DOWNLOAD_CHOICE:-Y}
    
    if [[ "$DOWNLOAD_CHOICE" =~ ^[Yy]$ ]]; then
        echo "  Downloading..."
        python -c "
try:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        repo_id='bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF',
        filename='DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf',
        local_dir='data/models',
    )
    print(f'  ✓ Model downloaded: {path}')
except Exception as e:
    print(f'  ⚠ Download failed: {e}')
    print('  Manual download:')
    print('    huggingface-cli download bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf --local-dir data/models')
" 2>/dev/null
    else
        echo -e "  ${YELLOW}⏭ Skipped (Nova will use heuristic fallback)${NC}"
    fi
fi

# Update config with model path if it exists
if [ -f "$GGUF_PATH" ]; then
    python -c "
import yaml
with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)
config.setdefault('inference', {})['model_path'] = '$GGUF_PATH'
with open('config/config.yaml', 'w') as f:
    yaml.dump(config, f, default_flow_style=False, sort_keys=False)
print('  ✓ Config updated with model path')
" 2>/dev/null
fi

# ─── Step 6: Train RL Policy ──────────────────────────────
if [ "$TRAIN_ONLY" = true ]; then
    echo -e "${YELLOW}[6/7] Training RL policy...${NC}"
    python main.py --train
    echo -e "${GREEN}Training complete!${NC}"
    exit 0
fi

if [ "$SKIP_TRAIN" = false ]; then
    POLICY_PATH="data/models/policy/best_policy.pt"
    if [ -f "$POLICY_PATH" ]; then
        echo -e "${YELLOW}[6/7] RL policy already trained${NC}"
        echo -e "  ${GREEN}✓ Using existing policy${NC}"
    else
        echo -e "${YELLOW}[6/7] Training RL policy (first time only)...${NC}"
        echo "  This trains the intervention planner on simulated conversations."
        echo "  Takes ~1-2 minutes..."
        echo ""
        python main.py --train
        echo -e "  ${GREEN}✓ RL policy trained${NC}"
    fi
else
    echo -e "${YELLOW}[6/7] Skipping RL training (--skip-train)${NC}"
fi

# ─── Step 7: Launch Nova ──────────────────────────────────
echo -e "${YELLOW}[7/7] Launching Nova...${NC}"
echo ""

# Check llama.cpp availability
LLAMA_AVAILABLE=false
if command -v llama-server &> /dev/null; then
    LLAMA_AVAILABLE=true
fi

if [ "$LLAMA_AVAILABLE" = false ] && [ -f "$GGUF_PATH" ]; then
    echo -e "${YELLOW}  ℹ llama-server not found in PATH${NC}"
    echo "  Install llama.cpp for best performance:"
    echo "    macOS:  brew install llama.cpp"
    echo "    Linux:  git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp && make -j"
    echo ""
    echo "  Running with transformers backend instead..."
    echo ""
fi

# Print final status
echo -e "${GREEN}"
echo "  ╔══════════════════════════════════════════════╗"
echo "  ║  🧠 Nova is ready!                          ║"
echo "  ║                                              ║"
if [ "$MODE" = "text" ]; then
echo "  ║  Mode: Text Chat                             ║"
echo "  ║  Commands: /personality /history /delete      ║"
echo "  ║  Type 'quit' to exit                         ║"
elif [ "$MODE" = "voice" ]; then
echo "  ║  Mode: Voice + Vision                        ║"
echo "  ║  Press Enter to speak, Ctrl+C to exit        ║"
elif [ "$MODE" = "api" ]; then
echo "  ║  Mode: API Server                            ║"
echo "  ║  Endpoint: http://localhost:8000              ║"
echo "  ║  WebSocket: ws://localhost:8000/ws/{user_id}  ║"
fi
echo "  ╚══════════════════════════════════════════════╝"
echo -e "${NC}"

# Launch
if [ "$MODE" = "voice" ]; then
    python main.py --mode voice
elif [ "$MODE" = "api" ]; then
    python main.py --mode api
else
    python main.py --mode text
fi
