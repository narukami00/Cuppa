<div align="center">
  <img src="assets/readme.gif" alt="Cuphead Logo" width="600"/>
  <h1>Cuppa: RL Agent & LLM Coach</h1>
  <p><strong>A Deep Reinforcement Learning Agent playing a Custom Cuphead Engine<br>coached by a fully autonomous, offline, multi-modal LLM.</strong></p>
</div>

---

## 📖 Table of Contents
- [🌟 Project Overview](#-project-overview)
- [🧠 The Reinforcement Learning Architecture](#-the-reinforcement-learning-architecture)
  - [Environment Details](#environment-details)
  - [Observation & Action Space](#observation--action-space)
  - [Reward System](#reward-system)
  - [Curriculum Learning Strategy](#curriculum-learning-strategy)
- [🧠 The Cognitive Architecture](#-the-cognitive-architecture)
  - [1. The Reasoning Engine](#1-the-reasoning-engine-system-2---gemma-3-4b)
  - [2. The Acting Persona](#2-the-acting-persona-system-1---qwen3-vl-8b)
  - [3. Distributed Memory System](#3-distributed-memory-system)
- [⚙️ Tech Stack Summary](#️-tech-stack-summary)

---

## 🌟 Project Overview
**Cuppa** is a two-part AI project. 

The first half is a highly tuned **Proximal Policy Optimization (PPO)** Reinforcement Learning agent learning to defeat a custom-built, painfully difficult PyGame clone of a *Cuphead* boss fight. 

The second half is **Cuppa** herself: a fully offline, multi-modal Large Language Model (LLM) housed in a frameless desktop overlay. She acts as a perpetually unimpressed "Coach" observing the training metrics. Not only can she converse, listen, and see your screen, but she possesses **full agentic control** over the RL environment—capable of starting training jobs, spinning up live game simulations, rendering telemetry graphs, and saving models entirely on her own based on natural language requests.

---

<div align="center">
  <img src="assets/player.png" alt="Cuphead Logo" width="200"/>
  <p><strong>The "totally not a ripoff" Cuphead</strong></p>
</div>

## 🧠 The Reinforcement Learning Architecture

### Environment Details
The game engine is built from scratch in `PyGame`, wrapped in a standard `Gymnasium` `Env`. The game runs physics at 60 FPS, maintaining complex collision detection, projectile pooling, and highly tuned movement mechanics identical to the original *Cuphead* (including jumping, dashing, firing, and charged shots).

### Observation & Action Space
- **Observation Space (44-Dimensional Continuous Vector):**
  - **Player State (8):** Position, velocity, HP ratio, grounded status, i-frames, dash cooldown.
  - **Boss State (11):** Position, velocity, HP ratio, and a 6-state one-hot encoded finite state machine (Idle, Aimed Attack, Spread Attack, Targeted Attack, Dash, Jump).
  - **Relative State (3):** Delta X, Delta Y, and absolute Hypotenuse Distance.
  - **Combat Status (2):** Projectile density and optimal facing direction.
  - **Projectile Tracking (20):** Relative position and velocity vectors for the **5 most immediate** hazardous projectiles, dynamically sorted by distance to the player to ensure the agent is aware of immediate threats.
- **Action Space (MultiDiscrete 6):** 
  - `[Left, Right, Jump, Shoot, Dash, Fast-Fall]`

### Reward System
A dense, highly engineered reward structure is used to overcome the sparsity of boss fights:
- **`+1.5`** per projectile hit on the boss, and major milestone bonuses (`+5.0`) at 75%, 50%, and 25% boss HP.
- **`+1.0`** survival tick every 3 seconds of taking zero damage.
- Spatial rewards for maintaining the optimal shooting distance (`150px - 500px`) and facing the boss.
- Complex nested rewards for sequence dodging (e.g. jumping over a boss dash yields `+2.0`, following it up with an air-dash yields `+3.0`, and surviving the full encounter adds another `+5.0`).
- **Heavy Punishments** for taking damage (`-10.0`), dying (`-50.0`), or cornering closely to an attacking boss.
- Massive victory bonus heavily weighted by remaining player HP and time-to-kill speed.

### Curriculum Learning Strategy
Directly training an agent to defeat a 300 HP boss with 3 HP is nearly impossible due to sparse rewards. We employ a dynamic curriculum tracking 100-episode win-rate block averages. Once the agent hits **30% Win Rate**, it automatically "graduates" to a harder difficulty: 
1. **Easy:** 10 HP, 150 Boss HP, Sluggish Attacks
2. **Medium:** 7 HP, 200 Boss HP
3. **Medium-Hard:** 6 HP, 225 Boss HP
4. **Pre-Hard:** 4 HP, 250 Boss HP
5. **Hard:** Original 3 HP, 300 Boss HP, Max Aggression
6. **Nightmare:** 1 HP, 300 Boss HP, Max Aggression

---
<div align="center">
  <img src="llm/avatar/avatar_happy.png" alt="Lisa" width="200"/>
  <p><strong>("Totally not" Lucy)</strong></p>
</div>

## 🧠 The Cognitive Architecture

Cuppa operates on a sophisticated **System 1 / System 2 Cognitive Architecture**, mimicking human-like dual-process theory to balance fast acting with deep reasoning.

### 1. The Reasoning Engine (System 2 - Gemma 3 4B)
All background cognition, logic, and memory management is offloaded to **Gemma 3 4B**. This "Reasoning Model" handles the heavy lifting:
- **Deep Cognitive Routing**: Gemma decides which specific fact categories to load based on the current topic.
- **Episodic Journaling**: Summarizing daily interactions into a timestamped long-term journal.
- **Soul Evaluation**: Analyzing emotional sliders to generate precise acting directions.
- **Tool Planning**: Sequencing complex system operations before Qwen even speaks.

### 2. The Acting Persona (System 1 - Qwen3-VL-8B)
The main conversational interface is handled by **Qwen3-VL-8B**. By offloading logic to Gemma, Qwen's context window stays clean, allowing it to focus 100% on:
- **Direct Multimodal Synthesis**: Qwen processes high-fidelity visual data (Webcam snaps and screenshots) directly, allowing for immediate, character-driven roasts and observations.
- **Proactive Visual Awareness**: Periodically monitors the screen to detect "slacking off" (e.g., YouTube, gaming) and initiates roasts independently.
- **Character Consistency**: Maintaining the deadpan, blunt persona.
- **TTS Optimization**: Formatting responses specifically for human-like speech synthesis.

### 3. Distributed Memory System
The legacy `memory.json` has been replaced with a distributed, prioritized memory filesystem:
- **Semantic Memory (`facts.json`)**: Long-term categorized facts about the user, the agent, and the AI itself.
- **Episodic Memory (`episodic_journal.json`)**: A compressed, searchable log of every previous session for long-term recall.
- **Working Memory (`working_memory.json`)**: Current active tasks and goals.
- **The Soul (`soul.json`)**: Real-time emotional state sliders (Patience, Smugness, Excitement).

---

## ⚙️ Tech Stack Summary

| Domain                  | Technologies Used                                                                                   |
| :---------------------- | :-------------------------------------------------------------------------------------------------- |
| **RL Engine**           | `Stable-Baselines3`, `PyTorch`, `Gymnasium`                                                         |
| **RL Environment**      | `PyGame`, `NumPy`                                                                                   |
| **LLM Inference**       | `OpenAI API` (LM Studio running **Qwen3-VL-8B** & **Gemma-3-4B**)  |
| **Desktop Application** | `PyQt6` (Transparent Frameless Widgets)                                                             |
| **Audio (VAD/STT/TTS)** | `SpeechRecognition`, `faster_whisper`, `kokoro_onnx`, `edge-tts`, `soundfile`                       |
| **Vision**              | `Pillow` (`ImageGrab`), `OpenCV`                                                                    |

---

<div align="center">
  <i>"The agent is learning to survive longer, but not to win." - Cuppa </i>
</div>
