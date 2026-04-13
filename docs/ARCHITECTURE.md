# Architecture Documentation

## Overview

Nova uses a dual-model, multi-agent architecture where fast perception (MiniCPM-o) handles real-time voice/vision and deep reasoning (DeepSeek-R1) drives therapeutic strategy — coordinated by an RL-trained intervention planner.

## Dual-Model Design

### MiniCPM-o 4.5 (Perception Layer)
- Handles: STT, TTS, vision, emotion detection
- Latency: ~1-2 seconds
- Role: Eyes, ears, and mouth

### DeepSeek-R1-Distill-Qwen-7B (Reasoning Layer)
- Handles: Response generation, intervention reasoning, chain-of-thought
- Latency: ~2-4 seconds (runs async, hidden by filler responses)
- Role: Brain

## Agent Pipeline

```
User Input → Assessment → Safety(1) → Memory → RL Planner → Empathy → Tools → Safety(2) → Output
```

Each agent reads from and writes to a shared `AgentContext` object.

## RL System (POMDP)

**State**: 128-dim vector encoding emotion, distress, energy, mood trajectory, incongruence
**Action**: 12 intervention types (empathetic reflection, push, celebrate, etc.)
**Reward**: Composite of engagement, mood improvement, action completion, safety

Training: Offline against simulated users (PPO), fine-tuned with real interactions (conservative updates).

## Personality Evolution

No presets. Starts blank. Evolves through momentum-based updates:
- Traits shift slowly based on user response signals
- Safety floors prevent harmful personality drift
- Vocabulary, inside jokes, and communication insights accumulate organically

## Storage Abstraction

```python
StorageFactory.create(config)  # Returns LocalStorage or ProdStorage
```

Same interface, different backend. Switch with `mode: "prod"` in config.

## Safety Architecture

- Safety Guardian runs twice: input check + output review
- Crisis detection triggers personality softening + professional referral
- Memory hallucination detection prevents fabricated memories
- Three-tier permission system for all external actions
- All actions logged for transparency
