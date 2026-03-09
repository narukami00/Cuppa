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
- [🗣️ The LLM "Coach" Architecture](#-the-llm-coach-architecture)
  - [Core Responsibilities](#core-responsibilities)
  - [Multi-Modal Pipeline](#multi-modal-pipeline)
  - [Agentic System Control](#agentic-system-control)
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
  <p><strong>(Yes, I like Lisa)</strong></p>
</div>

## 🗣️ The LLM "Coach" Architecture

### Core Responsibilities
Housed in `app.py`, **Cuppa** is an autonomous desktop widget powered entirely by local AI. She appears as a transparent, reactive PyQt6 floating sprite reacting to your commands and the real-time outcome of the ML operations occurring silently over your machine.

### Multi-Modal Pipeline
- **Memory & Personality (`chat.py`)**: Utilizes an asynchronous LLM worker thread to analyze conversations and output rigid JSON operations (`ADD`, `UPDATE`, `DELETE`, `MODIFY_EMOTION`). This forms a persistent state (`memory.json`) mapping the user's name, preferences, and the agent's current "mood."
- **Vision (`vision.py`)**: Seamless `Pillow` and `OpenCV2` integration. Cuppa can take instantaneous screen grabs or webcam photos to look at your face or inspect your code. She will even randomly wake up from idle tracking to roast you if a screenshot reveals you are watching YouTube instead of coding.
- **Speech & Audio (`audio.py`)**: 
  - **STT**: Uses `faster_whisper` (`base.en` via INT8 quantization) for nearly instantaneous offline microphone transcription.
  - **TTS**: Driven primarily by `kokoro-onnx` for bleeding-edge human-like voice synthesis generated directly on CPU, dynamically altering its generation speed based on her simulated impatience layer.

### Agentic System Control
Powered by a deterministic zero-temperature planning pass logic step in the core loop:
- Cuppa has access to `tools.py`, hooking directly into the Python `subprocess` tree and Windows `wmic`.
- **Live PyGame Threading**: If the user instructs her to "play a simulation", she boots a subprocess of `play_trained.py`. Results ("WON!", "LOST!") are marshaled via a thread-safe callback directly back into Cuppa's prompt window, allowing her to provide play-by-play commentary of the agent playing in the corner of your screen. 
- She can parse raw `training_live.csv` metrics on the fly, close/open Matplotlib figures of learning curves, and trigger batch checkpoints.

---

## ⚙️ Tech Stack Summary

| Domain                  | Technologies Used                                                                                   |
| :---------------------- | :-------------------------------------------------------------------------------------------------- |
| **RL Engine**           | `Stable-Baselines3`, `PyTorch`, `Gymnasium`                                                         |
| **RL Environment**      | `PyGame`, `NumPy`                                                                                   |
| **LLM Inference**       | `OpenAI API` (bound to `LM Studio` locally running **Qwen3-VL-8B**)                                 |
| **Desktop Application** | `PyQt6` (Transparent Frameless Widgets)                                                             |
| **Audio (VAD/STT/TTS)** | `SpeechRecognition`, `faster_whisper`, `kokoro_onnx`, `edge-tts`, `soundfile`                       |
| **Vision**              | `Pillow` (`ImageGrab`), `OpenCV`                                                                    |

---

<div align="center">
  <i>"The agent is learning to survive longer, but not to win." - Cuppa </i>
</div>
