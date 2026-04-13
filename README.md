# 🧠 Nova — Autonomous AI Companion with RL-Driven Personality Evolution

> A voice-first, vision-enabled AI companion that evolves into your personal friend through Reinforcement Learning — with expert-level mental health knowledge, proactive life management, and a personality that organically adapts to YOU.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Models](https://img.shields.io/badge/Models-100%25%20Open%20Source-orange)

---

## 🎯 What is Nova?

Nova is **not** a therapy chatbot. It's an AI friend that:

- **Talks & sees you naturally** — real emotions, pauses, humor via voice + camera awareness
- **Evolves its personality** — starts blank, becomes YOUR unique friend through RL
- **Expert mental health knowledge** — CBT, DBT, crisis support, delivered like a friend
- **Manages your life** — calls, texts, books appointments (always with permission)
- **Learns YOU deeply** — patterns, moods, triggers, what motivates you
- **Gets smarter every day** — RL optimizes when to push, when to support

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────┐
│              Perception Layer (MiniCPM-o 4.5)         │
│   Voice In (STT) + Camera (Vision) + Emotion Detection│
│              Voice Out (TTS + Emotion Control)         │
└────────────────────────┬─────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────┐
│                Agent Orchestrator (LangGraph)          │
│                                                        │
│  ┌───────────┐ ┌────────────┐ ┌───────────────────┐  │
│  │ Assessment │ │   Safety    │ │      Memory        │  │
│  │   Agent    │ │  Guardian   │ │      Agent         │  │
│  └─────┬─────┘ └─────┬──────┘ └────────┬──────────┘  │
│        │              │                 │              │
│  ┌─────▼──────────────▼─────────────────▼──────────┐  │
│  │         RL Intervention Planner (DeepSeek-R1)    │  │
│  │    POMDP + PPO + Personality Evolution Engine     │  │
│  └──────────────────┬──────────────────────────────┘  │
│                     │                                  │
│  ┌──────────────────▼──────────────────────────────┐  │
│  │              Empathy Agent                       │  │
│  │     DeepSeek-R1 + Evolved Personality            │  │
│  └──────────────────┬──────────────────────────────┘  │
│                     │                                  │
│  ┌──────────────────▼──────────────────────────────┐  │
│  │               Tool Agent                         │  │
│  │      Calls, Texts, Calendar, Email               │  │
│  └─────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────┐
│                  Storage Layer                         │
│   Local: JSON + FAISS + Pickle (default)               │
│   Prod:  Redis + PostgreSQL + Managed FAISS            │
└────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- GPU with 8GB+ VRAM (or free Google Colab T4)
- Microphone + Camera (for full experience)

### Installation

```bash
git clone https://github.com/yourusername/nova.git
cd nova
pip install -r requirements.txt
python setup_models.py  # Downloads models (~8GB)
```

### Run

```bash
# Voice + Vision mode (full experience)
python main.py

# Voice only (no camera)
python main.py --no-vision

# Text mode (no mic needed)
python main.py --mode text

# API server
python main.py --mode api
```

### First Interaction

```
Nova: "Hey, I'm brand new here. I don't really know you
         yet, so I might be a bit awkward at first. Just talk
         to me like you'd talk to anyone. I'll figure out our
         vibe as we go. What should I call you?"
```

## 🧩 Dual-Model Architecture

| Model | Role | VRAM |
|-------|------|------|
| **MiniCPM-o 4.5** (9B) | Eyes, ears, mouth — sees, hears, speaks | ~4GB (4-bit) |
| **DeepSeek-R1-Distill-Qwen-7B** | Brain — reasons, plans, decides | ~4.5GB (4-bit) |

MiniCPM-o handles real-time perception and speech. DeepSeek-R1 handles deep reasoning and therapeutic strategy in the background. Together: fast AND smart.

## 🎭 Personality Evolution

No presets. No templates. The AI starts neutral and evolves through interaction:

```
Day 1:   Polite, feeling you out
Week 1:  Getting comfortable, learning your humor
Month 1: Inside jokes, knows your habits
Month 3: Finishes your thoughts, reads your moods
Month 6: Knows you better than most humans do
```

The RL agent continuously learns:
- When to push vs. support
- Your humor tolerance
- Which topics need gentleness
- Your vocabulary and communication style
- What motivates YOU specifically

## 🔒 Safety & Permissions

### Three-Tier Permission System
- **Tier 1 (Always ask):** Calls, texts, emails, bookings
- **Tier 2 (Ask once):** Reminders, calendar, alarms
- **Tier 3 (Automatic):** Memory, mood tracking, RL learning

### Safety Guardian
- Runs in parallel with every response
- Veto power over all agents
- Crisis detection and de-escalation
- Personality always softens during genuine distress
- Never fabricates memories

## 📁 Project Structure

```
nova/
├── main.py                          # Entry point
├── setup_models.py                  # Download all models
├── requirements.txt
├── config/
│   └── config.yaml                  # All configuration
├── src/
│   ├── agents/                      # Multi-agent system
│   │   ├── base_agent.py
│   │   ├── assessment_agent.py      # Emotion + state analysis
│   │   ├── safety_guardian.py       # Crisis detection + veto
│   │   ├── memory_agent.py          # RAG retrieval
│   │   ├── intervention_planner.py  # RL-driven decisions
│   │   ├── empathy_agent.py         # Response generation
│   │   ├── tool_agent.py            # External actions
│   │   └── orchestrator.py          # LangGraph coordination
│   ├── rl/                          # Reinforcement Learning
│   │   ├── environment.py           # POMDP environment
│   │   ├── policy.py                # PPO policy network
│   │   ├── reward_model.py          # Composite reward
│   │   └── trainer.py               # Training loop + simulation
│   ├── personality/                 # Personality evolution
│   │   ├── evolution_engine.py      # RL-driven growth
│   │   └── traits.py                # Trait definitions + floors
│   ├── voice/                       # Voice + Vision
│   │   ├── stt.py                   # Speech-to-text
│   │   ├── tts.py                   # Text-to-speech + emotion
│   │   ├── emotion_detector.py      # Voice emotion analysis
│   │   └── vision.py                # Camera + facial analysis
│   ├── memory/                      # Dual-mode storage
│   │   ├── storage_factory.py       # Local/Prod switch
│   │   ├── local_storage.py         # JSON + FAISS on disk
│   │   ├── prod_storage.py          # Redis + PostgreSQL
│   │   └── faiss_index.py           # Vector search
│   ├── knowledge/                   # Mental health expertise
│   │   ├── mental_health_kb.py      # Knowledge retrieval
│   │   └── data/                    # Technique databases
│   ├── utils/
│   │   ├── permissions.py           # Action permission system
│   │   └── logger.py                # Observability + tracing
│   └── api/
│       ├── server.py                # FastAPI server
│       └── websocket_handler.py     # Real-time voice streaming
├── tests/
├── docs/
│   └── ARCHITECTURE.md
├── data/                            # User data (gitignored)
│   └── users/
└── .gitignore
```

## 🔧 Configuration

```yaml
# config/config.yaml
mode: "local"  # "local" or "prod"

models:
  reasoning: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
  perception: "openbmb/MiniCPM-o-2_6"
  quantization: "4bit"

voice:
  mode: "preset"
  preset: "warm_friend"
  enable_vision: true
  snapshot_interval: 30

personality:
  start_blank: true
  safety_floor:
    warmth_min: 0.5
    never_cruel: true
    soften_on_crisis: true
```

## 🔄 Production Upgrade

Switch from local to production with one config change:

```yaml
mode: "prod"

prod:
  redis_url: "redis://localhost:6379"
  postgres_url: "postgresql://user:pass@localhost/nova"
  celery_broker: "amqp://localhost"
```

Same code, different backend. Storage abstraction handles the switch.

## 📊 VRAM Budget

| Component | Size |
|-----------|------|
| MiniCPM-o 4.5 (4-bit) | ~4.0 GB |
| DeepSeek-R1-7B (4-bit) | ~4.5 GB |
| FAISS index | ~0.1 GB |
| **Total** | **~8.6 GB** |

✅ Fits on free Google Colab T4 (16GB)
✅ Runs on RTX 3060 (12GB)
✅ Comfortable on RTX 3090/4090 (24GB)

## 🤝 Contributing

Contributions welcome! See [CONTRIBUTING.md](docs/CONTRIBUTING.md) for guidelines.

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

## ⚠️ Disclaimer

Nova is an AI companion with mental health knowledge, **not** a licensed therapist. It is designed to support wellbeing and encourage professional help when needed. If you are in crisis, please contact emergency services or a crisis hotline directly.
