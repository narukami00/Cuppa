import sys
import os
import json
import threading
import pygame
import random
import time
import re
import traceback

# ML Dependencies MUST be imported before PyQt6 on Windows to prevent WinError 1114 DLL initialization clashes
from openai import OpenAI
from audio import listen_and_transcribe, speak, stop_audio
from vision import capture_screen_base64, capture_webcam_base64
from chat import load_persona, update_knowledge_base, router
from PIL import Image, ImageFilter

# UI Dependencies
from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTextEdit, QLineEdit
from PyQt6.QtGui import QPixmap, QColor, QFont, QIcon, QImage
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QPoint, QSize, QMetaObject, Q_ARG, pyqtSlot

try:
    import tools
except ImportError:
    import llm.tools as tools

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AVATAR_DIR = os.path.join(BASE_DIR, "avatar")

# ----------------------------------------------------
# Background Threads for Non-Blocking UI
# ----------------------------------------------------

class STTThread(QThread):
    finished_signal = pyqtSignal(str)
    
    def run(self):
        # This blocks while listening/whisper processing
        text = listen_and_transcribe()
        self.finished_signal.emit(text)

class LLMThread(QThread):
    """Processes the multimodal prompt, streams/gets response, and speaks it."""
    reply_signal = pyqtSignal(str)
    mood_signal = pyqtSignal(str)
    tool_signal = pyqtSignal(dict)
    
    def __init__(self, client, messages, memory_data, allow_tool_planner=True):
        super().__init__()
        self.client = client
        self.messages = messages
        self.memory_data = memory_data
        self.allow_tool_planner = allow_tool_planner

    @staticmethod
    def _extract_balanced_json_with_tool(text):
        """Find and parse the first balanced JSON object containing a TOOL key."""
        for start_idx, char in enumerate(text):
            if char != "{":
                continue

            depth = 0
            in_string = False
            escaped = False

            for end_idx in range(start_idx, len(text)):
                ch = text[end_idx]

                if in_string:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        in_string = False
                    continue

                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start_idx : end_idx + 1]
                        if '"TOOL"' not in candidate:
                            break
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict) and "TOOL" in parsed:
                                return parsed, (start_idx, end_idx + 1)
                        except Exception:
                            break
        return None, None

    @classmethod
    def _extract_tool_call(cls, text):
        # Prefer fenced JSON blocks first.
        fenced_matches = list(re.finditer(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, re.IGNORECASE))
        for m in fenced_matches:
            try:
                parsed = json.loads(m.group(1))
                if isinstance(parsed, dict) and "TOOL" in parsed:
                    return parsed, m.span()
            except Exception:
                continue

        # Fallback to scanning for a balanced JSON object in plain text.
        return cls._extract_balanced_json_with_tool(text)

    @staticmethod
    def _latest_user_text_from_messages(messages):
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content", "")
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
                return " ".join([p for p in parts if p]).strip()
            return str(content).strip()
        return ""

    @staticmethod
    def _dedupe_sentences(text: str) -> str:
        """Remove verbatim duplicate sentences within a single reply.

        The model sometimes repeats the exact same line twice in one response.
        This normalizes the reply by keeping only the first occurrence of each
        sentence, preserving order.
        """
        if not text:
            return text

        # Rough sentence split on periods; we keep the delimiter in reconstruction.
        parts = [p.strip() for p in text.split(".") if p.strip()]
        seen = set()
        kept = []
        for p in parts:
            key = p.lower()
            if key in seen:
                continue
            seen.add(key)
            kept.append(p)

        if not kept:
            return text

        normalized = ". ".join(kept)
        # Ensure we end with a period to keep TTS happy.
        if not normalized.endswith("."):
            normalized += "."
        return normalized

    def _plan_tool_call(self):
        """Deterministic planner pass: always returns JSON with TOOL/ARGS."""
        user_text = self._latest_user_text_from_messages(self.messages)
        planner_messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict action planner.\n"
                    "Decide whether the user's latest message requires a tool call.\n"
                    "Return ONLY one JSON object and nothing else.\n"
                    "Schema: {\"TOOL\":\"name_or_none\",\"ARGS\":{...}}\n\n"
                    "Allowed TOOL values:\n"
                    "- none\n"
                    "- get_training_status\n"
                    "- show_training_graph\n"
                    "- show_live_graph\n"
                    "- close_training_graph\n"
                    "- run_simulation\n"
                    "- start_training\n"
                    "- stop_training\n"
                    "- backup_model\n\n"
                    "Rules:\n"
                    "- If user asks to see/show/open graph/chart -> show_training_graph\n"
                    "- If user asks for live graph -> show_live_graph\n"
                    "- If user asks to close graph -> close_training_graph\n"
                    "- If user asks for status/progress/win rate/timesteps -> get_training_status\n"
                    "- If user asks to run/watch/play simulation -> run_simulation\n"
                    "- If user asks to start/resume training -> start_training\n"
                    "- If user asks to stop/halt/cancel training -> stop_training\n"
                    "- If user asks backup/save model -> backup_model\n"
                    "- Otherwise TOOL must be none with empty ARGS."
                ),
            },
            {"role": "user", "content": user_text},
        ]

        response = self.client.chat.completions.create(
            model="google/gemma-3-4b",
            messages=planner_messages,
            temperature=0.0,
        )
        planner_raw = str(response.choices[0].message.content)
        print(f"[TOOL PLANNER] Raw planner reply={planner_raw!r}")

        tool_call, _ = self._extract_tool_call(planner_raw)
        if not tool_call:
            try:
                parsed = json.loads(planner_raw.strip())
                if isinstance(parsed, dict) and "TOOL" in parsed:
                    tool_call = parsed
            except Exception:
                pass

        if not isinstance(tool_call, dict):
            print("[TOOL PLANNER] Failed to parse planner JSON. Defaulting to none.")
            return None

        tool_name = str(tool_call.get("TOOL", "")).strip()
        args = tool_call.get("ARGS", {})
        if not isinstance(args, dict):
            args = {}
        if tool_name.lower() == "none" or not tool_name:
            print("[TOOL PLANNER] Planner returned none.")
            return None

        normalized = {"TOOL": tool_name, "ARGS": args}
        print(f"[TOOL PLANNER] Parsed planner tool call: {normalized}")
        return normalized


    @staticmethod
    def _latest_tool_result(messages):
        """Return (tool_name, result_text) for the most recent TOOL_RESULT system message."""
        for msg in reversed(messages):
            if msg.get("role") != "system":
                continue
            content = str(msg.get("content", "")).strip()
            if not content.startswith("TOOL_RESULT ("):
                continue
            # Example: TOOL_RESULT (show_training_graph): Training graph opened in a new window.
            try:
                tool_name = content.split("TOOL_RESULT (", 1)[1].split("):", 1)[0].strip()
                result = content.split("):", 1)[1].strip()
            except Exception:
                return "action", content
            return tool_name, result
        return None, None

    @staticmethod
    def _summarize_training_status(result: str) -> str | None:
        """Parse the raw get_training_status string into a short, sarcastic summary."""
        if not result:
            return None

        # Expected pattern from tools.get_training_status():
        # "Training Status: 123,456 timesteps. Latest Reward: 1.2. Win Rate: 6.8% (10W / 130L). ..."
        m = re.search(
            r"Training Status:\s*([\d,]+)\s+timesteps\.\s*Latest Reward:\s*([\-0-9\.]+)\.\s*Win Rate:\s*([0-9\.]+)%\s*\((\d+)W\s*/\s*(\d+)L\)",
            result,
        )
        if not m:
            return None

        timesteps_str, reward_str, win_str, wins_str, losses_str = m.groups()

        def _tts_int(n: int) -> str:
            """Format integers in a TTS-safe, spoken-friendly way."""
            try:
                value = int(n)
            except Exception:
                return str(n)

            # Avoid commas; prefer simple "thousand" phrasing for large round numbers.
            if value >= 1000 and value % 1000 == 0:
                thousands = value // 1000
                return f"{thousands} thousand"
            return str(value)

        def _tts_float(x: float) -> str:
            """Format decimals as '6 point 8', no symbols."""
            try:
                v = float(x)
            except Exception:
                return str(x)
            # One decimal place is plenty for spoken feedback.
            s = f"{v:.1f}"
            if "." in s:
                whole, frac = s.split(".", 1)
                frac = frac.rstrip("0")
                if frac:
                    return f"{int(whole)} point {int(frac)}"
                return str(int(whole))
            return s

        try:
            timesteps_val = int(timesteps_str.replace(",", ""))
            reward_val = float(reward_str)
            win_rate_val = float(win_str)
            wins_val = int(wins_str)
            losses_val = int(losses_str)
        except Exception:
            # If parsing fails midway, still try to produce something readable.
            timesteps_val = timesteps_str
            reward_val = reward_str
            win_rate_val = win_str
            wins_val = wins_str
            losses_val = losses_str

        # Tone: dry coach, one sentence, TTS-safe.
        if isinstance(win_rate_val, (int, float)) and win_rate_val < 5:
            tail = "You are still miles away from that 70 percent target."
        elif isinstance(win_rate_val, (int, float)) and win_rate_val < 20:
            tail = "It is progress, but nowhere near a reliable boss killer yet."
        else:
            tail = "Now it is finally starting to look like a real agent."

        # TTS-safe spoken values.
        timesteps_spoken = _tts_int(timesteps_val)
        reward_spoken = _tts_float(reward_val) if isinstance(reward_val, (int, float, float)) else str(reward_val)
        win_rate_spoken = _tts_float(win_rate_val) if isinstance(win_rate_val, (int, float, float)) else str(win_rate_val)
        wins_spoken = _tts_int(wins_val)
        losses_spoken = _tts_int(losses_val)

        return (
            f"Done. After {timesteps_spoken} timesteps you are averaging {reward_spoken} reward "
            f"with a {win_rate_spoken} percent win rate, {wins_spoken} wins and {losses_spoken} losses. {tail}"
        )

    @classmethod
    def _fallback_followup_from_tool_result(cls, messages):
        """Build a safe follow-up sentence if the model returns an empty reply."""
        tool_name, result = cls._latest_tool_result(messages)

        if not tool_name:
            return "Done."

        if not result:
            return "Done."

        # Special handling for training status: turn the raw string into a short, sarcastic summary.
        if tool_name == "get_training_status":
            summary = cls._summarize_training_status(result)
            if summary:
                return summary

        # Generic fallback: keep it concise and TTS-safe.
        if result.endswith("."):
            return f"Done. {result}"
        return f"Done. {result}."

    @staticmethod
    def _tool_ack_phrase(tool_name: str) -> str:
        """Deterministic first-line acknowledgement when a tool is about to run."""
        name = (tool_name or "").lower()
        if name == "get_training_status":
            return "Let me pull the latest training stats."
        if name == "show_training_graph":
            return "Hang on, I'll pull up the training graph."
        if name == "show_live_graph":
            return "Let me bring up the live training graph."
        if name == "close_training_graph":
            return "Fine, I'll close the graph window."
        if name == "run_simulation":
            return "Let me boot up a fresh simulation run."
        if name == "start_training":
            return "Alright, I'll spin up a new training run."
        if name == "stop_training":
            return "Okay, I'll kill the current training process."
        if name == "backup_model":
            return "Let me back up the latest model so you don't nuke it by accident."
        return "On it."

    def run(self):
        try:
            # Check mood before generating to set speed
            emotions = self.memory_data.get("emotions", {})
            patience = emotions.get("patience", 100)
            smugness = emotions.get("smugness", 0)
            disappointment = emotions.get("disappointment", 0)
            excitement = emotions.get("excitement", 0)

            speed_multiplier = 1.0
            if patience < 30:
                speed_multiplier = 1.3
            elif smugness > 70 or disappointment > 70:
                speed_multiplier = 0.9
            elif excitement > 70:
                speed_multiplier = 1.2
            elif emotions.get("mood") == "angry":
                speed_multiplier = 1.2

            # Deterministic tool planner pass (independent of persona style drift)
            tool_call = self._plan_tool_call() if self.allow_tool_planner else None
            if not self.allow_tool_planner:
                print("[TOOL PLANNER] Skipped for follow-up response.")

            chat_messages = list(self.messages)
            if tool_call and self.allow_tool_planner:
                chat_messages.append(
                    {
                        "role": "system",
                        "content": (
                            "[EXECUTION PHASE] A tool has just been selected for execution. "
                            "Reply with one short sentence acknowledging you are doing it now. "
                            "Do NOT claim completion, do NOT report stats, do NOT invent outcomes yet."
                        ),
                    }
                )

            response = self.client.chat.completions.create(
                model="qwen/qwen3-vl-8b",
                messages=chat_messages,
                temperature=0.2,
            )
            ai_reply = response.choices[0].message.content
            raw_reply = str(ai_reply or "")
            print(f"[TOOL DISPATCH] Raw model reply len={len(raw_reply)}")
            print(f"[TOOL DISPATCH] Raw model reply content={raw_reply!r}")

            # Follow-up turns sometimes return empty content. Retry once with a stricter prompt.
            if not raw_reply.strip() and not self.allow_tool_planner:
                try:
                    retry_messages = list(chat_messages)
                    retry_messages.append(
                        {
                            "role": "system",
                            "content": (
                                "Your previous reply was empty. "
                                "Reply now with exactly one concise sentence grounded in the latest TOOL_RESULT. "
                                "No empty output."
                            ),
                        }
                    )
                    retry = self.client.chat.completions.create(
                        model="qwen/qwen3-vl-8b",
                        messages=retry_messages,
                        temperature=0.0,
                    )
                    ai_reply = retry.choices[0].message.content
                    raw_reply = str(ai_reply or "")
                    print(f"[TOOL DISPATCH] Retry follow-up reply len={len(raw_reply)}")
                    print(f"[TOOL DISPATCH] Retry follow-up reply content={raw_reply!r}")
                except Exception as retry_err:
                    print(f"[TOOL DISPATCH] Retry follow-up failed: {retry_err}")

            # Optional backward compatibility: if main reply still includes tool JSON, strip it.
            extracted_tool_call, span = self._extract_tool_call(ai_reply)
            if extracted_tool_call and span:
                try:
                    start, end = span
                    ai_reply = (ai_reply[:start] + ai_reply[end:]).replace("```json", "").replace("```", "").strip()
                    print(f"[TOOL DISPATCH] Parsed tool JSON from chat reply: {extracted_tool_call}")
                    if not tool_call:
                        tool_call = extracted_tool_call
                except Exception as e:
                    print(f"Tool parse error: {e}")
            else:
                preview = str(ai_reply).replace("\n", " ")[:260]
                print(f"[TOOL DISPATCH] No tool JSON found. model_reply_preview={preview!r}")
                try:
                    debug_dir = os.path.join(BASE_DIR, "debug")
                    os.makedirs(debug_dir, exist_ok=True)
                    debug_log_path = os.path.join(debug_dir, "tool_dispatch_no_json.log")
                    with open(debug_log_path, "a", encoding="utf-8") as debug_file:
                        ts = time.strftime("%Y-%m-%d %H:%M:%S")
                        debug_file.write(f"[{ts}] NO_JSON_REPLY len={len(raw_reply)}\n{raw_reply}\n---\n")
                    print(f"[TOOL DISPATCH] Full no-JSON reply appended to {debug_log_path}")
                except Exception as log_err:
                    print(f"[TOOL DISPATCH] Failed to write no-JSON debug log: {log_err}")

            # Normalize reply text.
            ai_reply = str(ai_reply or "").strip()

            # If this is a follow-up to a tool result, prefer a deterministic summary over whatever
            # the model babbles, so you always get a clear, on-tone report.
            if not self.allow_tool_planner:
                tool_name, result = self._latest_tool_result(self.messages)
                if tool_name == "get_training_status" and result:
                    summary = self._summarize_training_status(result)
                    if summary:
                        ai_reply = summary

            # Handle empty replies (after any tool-specific overrides above).
            if not ai_reply:
                if tool_call:
                    ai_reply = "Executing tool..."
                elif not self.allow_tool_planner:
                    ai_reply = self._fallback_followup_from_tool_result(self.messages)
                    print(f"[TOOL DISPATCH] Used fallback follow-up reply: {ai_reply!r}")
                else:
                    ai_reply = "(No response from AI)"

            # Clean up obvious intra-reply repetition.
            ai_reply = self._dedupe_sentences(ai_reply)

            # If a tool was selected on this turn, clamp the first reply to a fixed,
            # TTS-safe acknowledgement so it doesn't hallucinate results before the tool runs.
            if tool_call and self.allow_tool_planner:
                ai_reply = self._tool_ack_phrase(tool_call.get("TOOL"))

            # Emit text to UI
            self.reply_signal.emit(ai_reply)

            # Speak it (this is blocking but we are in a thread)
            if ai_reply:
                speak(ai_reply, speed=speed_multiplier)

            # Signal the tool AFTER speaking so the follow-up LLM response
            # doesn't race Kokoro trying to write coach_response.wav simultaneously.
            if tool_call:
                self.tool_signal.emit(tool_call)

        except Exception as e:
            print(f"[LLMThread] Fatal error: {e}")
            print(traceback.format_exc())
            self.reply_signal.emit(f"[Error connecting to AI: {e}]")

class MemoryUpdateThread(QThread):
    """Silently updates memory in the background"""
    def __init__(self, client, memory_data, recent_history):
        super().__init__()
        self.client = client
        self.memory_data = memory_data
        self.recent_history = recent_history
        
    def run(self):
        try:
            print(f"[Memory Queue] Worker start | recent_history_items={len(self.recent_history)}")
            updated = update_knowledge_base(self.client, self.memory_data, self.recent_history)
            if updated:
                router.save_legacy_memory_dict(self.memory_data)
                print("[Memory Queue] Worker saved memory through router.")
            else:
                print("[Memory Queue] Worker had no persistent changes")
                
            # Always evaluate the soul override after the history updates
            context = self.memory_data.get("short_term_context", "")
            override = router.evaluate_soul(recent_context=context)
            if override:
                print(f"[Soul Update] Generated override: {override}")
        except Exception as e:
            print(f"Memory thread crashed: {e}")

class ProactiveVisionThread(QThread):
    reply_signal = pyqtSignal(str)
    
    def __init__(self, client, memory_data):
        super().__init__()
        self.client = client
        self.memory_data = memory_data
        
    def run(self):
        try:
            # Silent screenshot
            base64_img = capture_screen_base64()
            if not base64_img:
                return

            persona = load_persona()
            system_prompt = (f"{persona}\n\n[SYSTEM DIRECTIVE: PROACTIVE SCREEN CHECK]\n"
                             "You have silently captured a screenshot of the user's screen without them asking. "
                             "Scan it. If the user is clearly slacking off - watching videos, browsing social media, playing games unrelated to this project, or otherwise idle - "
                             "make one dry, pointed remark about it in a single sentence. Plain text, no emojis, TTS-safe. "
                             "If they are working, coding, or nothing notable is happening, "
                             "reply with exactly: ALL_GOOD")
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": "What is currently on my screen?"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                ]}
            ]
            
            response = self.client.chat.completions.create(
                model="qwen/qwen3-vl-8b", 
                messages=messages,
                temperature=0.8,
            )
            ai_reply = response.choices[0].message.content.strip()
            
            if "ALL_GOOD" not in ai_reply:
                self.reply_signal.emit(ai_reply)
            if "ALL_GOOD" not in ai_reply:
                self.reply_signal.emit(ai_reply)
        except Exception:
            pass

# ----------------------------------------------------
# Main Application UI
# ----------------------------------------------------

class CuppaApp(QWidget):
    def __init__(self):
        super().__init__()
        
        self.client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="not-needed")
        self.persona = load_persona()
        self.memory_data = router.get_legacy_memory_dict()
        self.rolling_history = self.memory_data.get("history", [])[-6:]
        self.memory_thread = None
        self.pending_memory_history = None

        # UI State
        self.is_listening = False
        self.idle_seconds = 0
        self.is_asleep = False
        self.bounce_scale = 1.0
        self.bounce_up = True
        
        # Concurrency queue
        self.message_queue = []
        self.is_llm_running = False
        
        # Transparent, frameless, floating window
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.resize(400, 500)
        self.old_pos = None

        self.init_ui()
        self.update_avatar_for_mood()
        
        # Timers
        self.idle_timer = QTimer(self)
        self.idle_timer.timeout.connect(self.check_idle)
        self.idle_timer.start(1000) # Check every second
        
        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self.update_animation)
        self.anim_timer.start(50) # 20fps for lip sync bounce
        
    def init_ui(self):
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        # The Avatar Display
        self.avatar_label = QLabel(self)
        self.avatar_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.avatar_label.setMinimumHeight(260)
        
        # Image Speech Bubble (Floating overlay)
        self.image_bubble = QLabel(self)
        self.image_bubble.setStyleSheet("background-color: white; border-radius: 10px; border: 2px solid #ff5252; padding: 5px;")
        self.image_bubble.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_bubble.hide()
        
        # Chat container
        self.bg_widget = QWidget()
        self.bg_widget.setStyleSheet("background-color: rgba(20, 20, 20, 220); border-radius: 15px;")
        bg_layout = QVBoxLayout(self.bg_widget)
        
        # Chat History
        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setStyleSheet("background-color: transparent; color: white; border: none;")
        self.chat_display.setFont(QFont("Consolas", 10))
        self.chat_display.append(f"<b style='color:#ff5252'>{self.get_assistant_name()}:</b> I'm awake. Don't die immediately.")
        
        # Input Area
        input_layout = QHBoxLayout()
        self.text_input = QLineEdit()
        self.text_input.setStyleSheet("background-color: #333; color: white; border-radius: 5px; padding: 5px;")
        self.text_input.setPlaceholderText("Type or say 'Look'...")
        self.text_input.returnPressed.connect(lambda: self.process_user_input(self.text_input.text().strip()))
        
        self.btn_mic = QPushButton("🎤")
        self.btn_mic.setFixedSize(32, 32)
        self.btn_mic.setStyleSheet("background-color: #d32f2f; color: white; border-radius: 16px; font-weight: bold;")
        self.btn_mic.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mic.clicked.connect(self.toggle_listening)
        
        self.btn_quit = QPushButton("❌")
        self.btn_quit.setFixedSize(32, 32)
        self.btn_quit.setStyleSheet("background-color: #555; color: white; border-radius: 16px; font-weight: bold;")
        self.btn_quit.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_quit.clicked.connect(self.close)
        
        input_layout.addWidget(self.btn_mic)
        input_layout.addWidget(self.text_input)
        input_layout.addWidget(self.btn_quit)
        
        bg_layout.addWidget(self.chat_display)
        bg_layout.addLayout(input_layout)
        
        main_layout.addWidget(self.avatar_label, alignment=Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(self.bg_widget)
        self.setLayout(main_layout)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Position the bubble top-right of the avatar roughly, higher up
        self.image_bubble.setGeometry(self.width() - 170, 0, 150, 150)

    def closeEvent(self, event):
        print("\n[System] Shutting down app... compiling episodic journal.")
        
        # 8.4 Fix: Wait for any background memory update thread to finish first
        if hasattr(self, "memory_thread") and self.memory_thread and self.memory_thread.isRunning():
            print("[System] Waiting for background memory sync to finish...")
            self.memory_thread.wait(3000) # Wait up to 3 seconds

        if hasattr(self, 'rolling_history') and self.rolling_history:
            router.summarize_and_clear_history(self.rolling_history)
        super().closeEvent(event)

    def get_assistant_name(self):
        for fact in self.memory_data.get("facts", []):
            if "act as" in fact.lower() or "name" in fact.lower():
                match = re.search(r'act as "([^"]+)"|named (\w+)', fact, re.IGNORECASE)
                if match:
                    return match.group(1) or match.group(2)
        return "Coach"

    def show_latest_image_bubble(self):
        vision_dir = os.path.join(BASE_DIR, "vision_history")
        if not os.path.exists(vision_dir): return
        
        files = [os.path.join(vision_dir, f) for f in os.listdir(vision_dir) if f.endswith(".jpg")]
        if not files: return
        
        latest_img = max(files, key=os.path.getmtime)
        pixmap = QPixmap(latest_img).scaled(140, 140, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.image_bubble.setPixmap(pixmap)
        self.image_bubble.show()
        QTimer.singleShot(7000, self.image_bubble.hide)

    def add_outline_to_image(self, image_path, outline_width=5):
        """Uses PIL to dynamically draw a solid white outline around the transparent sprite."""
        img = Image.open(image_path).convert("RGBA")
        
        # Extract alpha channel to use as a mask
        alpha = img.split()[-1]
        
        # Dilate the alpha mask to create a thicker silhouette
        mask = alpha.filter(ImageFilter.MaxFilter(1 + 2 * outline_width))
        
        # Create a solid White image matching the silhouette mask
        outline_img = Image.new("RGBA", img.size, color=(255, 255, 255, 255))
        outline_img.putalpha(mask)
        
        # Paste the original colored sprite precisely on top
        outline_img.alpha_composite(img)
        
        return outline_img

    def set_avatar(self, emotion):
        """Loads and scales the requesting sprite with a dynamic outline."""
        self.current_sprite_name = emotion
        path = os.path.join(AVATAR_DIR, f"avatar_{emotion}.png")
        if not os.path.exists(path):
            path = os.path.join(AVATAR_DIR, "avatar_neutral.png")
            
        # Draw outline with Pillow
        pil_img = self.add_outline_to_image(path)
        
        # Convert Pillow Image to QPixmap
        data = pil_img.tobytes("raw", "RGBA")
        qimg = QImage(data, pil_img.width, pil_img.height, QImage.Format.Format_RGBA8888)
        self.base_pixmap = QPixmap.fromImage(qimg)
        
        self.apply_bounce_transform()

    def update_avatar_for_mood(self):
        """Maps internal dictionary memory mood to local sprite files"""
        if self.is_listening:
            self.set_avatar("listen")
            return
            
        if self.is_asleep:
            self.set_avatar("sleep")
            return
            
        mood = self.memory_data.get("emotions", {}).get("mood", "neutral").lower()
        if "angry" in mood or "frustrated" in mood:
            self.set_avatar("frustrated")
        elif "skeptical" in mood or "disappointed" in mood:
            self.set_avatar("dissapointed")
        elif "smug" in mood or "determined" in mood:
            self.set_avatar("smug")
        elif "excited" in mood or "happy" in mood:
            # 50/50 chance to use happy or excited
            self.set_avatar(random.choice(["excited", "happy"]))
        else:
            self.set_avatar("neutral")

    def toggle_listening(self):
        # Stop any audio if speaking
        stop_audio()
        
        if self.is_listening:
            return
            
        self.is_listening = True
        self.idle_seconds = 0
        self.is_asleep = False
        self.update_avatar_for_mood()
        self.btn_mic.setStyleSheet("background-color: #4caf50; color: white; border-radius: 16px;") # Green
        self.chat_display.append("<i style='color:#aaa'>Listening...</i>")
        
        # Start background STT
        self.stt_thread = STTThread()
        self.stt_thread.finished_signal.connect(self.on_stt_finished)
        self.stt_thread.start()
        
    def on_stt_finished(self, text):
        self.is_listening = False
        self.btn_mic.setStyleSheet("background-color: #d32f2f; color: white; border-radius: 16px;")
        self.update_avatar_for_mood()
        
        if text:
            self.process_user_input(text)
        else:
            self.chat_display.append("<i style='color:#aaa'>(Heard nothing)</i>")

    @pyqtSlot(str)
    def process_user_input(self, text):
        if not text:
            return
            
        self.idle_seconds = 0
        self.is_asleep = False
        
        # Only stop audio if the user physically spoke (prevent cutting off her own sim commentary randomly)
        if not text.startswith("[SYSTEM ALERT:"):
            stop_audio()
            
        self.message_queue.append(text)
        self._process_next_message()

    def _process_next_message(self):
        if hasattr(self, 'llm_thread') and self.llm_thread and self.llm_thread.isRunning():
            return
            
        if not self.message_queue:
            return
            
        text = self.message_queue.pop(0)
        
        is_system_alert = text.startswith("[SYSTEM ALERT:")
        
        if not is_system_alert:
            self.chat_display.append(f"<b style='color:#76ff03'>You:</b> {text}")
            
        self.text_input.clear()
        
        # Trigger 'bored' waiting sprite
        self.set_avatar("bored")
        
        user_text_lower = text.lower()
        base64_img = None
        
        # Check explicit show image triggers
        image_bubble_triggered = False
        if any(w in user_text_lower for w in ["show me", "show it", "what did you see", "show picture", "show that"]):
            self.show_latest_image_bubble()
            image_bubble_triggered = True
        
        # Check Vision triggers
        if any(w in user_text_lower for w in ["webcam", "camera", "look at me", "see me"]):
            if not is_system_alert:
                self.chat_display.append("<i style='color:#4dd0e1'>[Turning on webcam...]</i>")
            QApplication.processEvents()
            base64_img = capture_webcam_base64()
            
        elif any(w in user_text_lower for w in ["look", "screen", "see this", "did you see", "did u see"]):
            if not is_system_alert:
                self.chat_display.append("<i style='color:#4dd0e1'>[Taking a screenshot...]</i>")
            QApplication.processEvents()
            base64_img = capture_screen_base64()

        # Build message payload
        payload_content = text
        if image_bubble_triggered:
            payload_content += "\n\n[SYSTEM NOTE: You have just displayed the requested image in a floating bubble above your head. It is visible to the user right now. Mention it or roast them for needing to see it.]"

        if base64_img:
            msg_content = [
                {"type": "text", "text": payload_content},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
            ]
            self.latest_messages_payload = {"role": "user", "content": msg_content}
        else:
            self.latest_messages_payload = {"role": "user", "content": payload_content}
            
        # Add to history (store text-only in rolling history)
        self.rolling_history.append({"role": "user", "content": text})
        
        # Decide whether this turn should be allowed to trigger tools, based on the raw text.
        allow_tools = self._should_enable_tool_planner(text)
        self.trigger_llm(allow_tool_planner=allow_tools)

    def trigger_llm(self, allow_tool_planner=True, use_latest_user_payload=True):
        # Build prompt
        emotions = self.memory_data.get("emotions", {})
        patience = emotions.get("patience", 100)
        smugness = emotions.get("smugness", 0)
        disappointment = emotions.get("disappointment", 0)
        excitement = emotions.get("excitement", 0)
        
        soul_data = router.load_soul()
        mood_override = soul_data.get("current_override", "")
        if mood_override:
            mood_override += "\n"

        user_input_for_router = ""
        if use_latest_user_payload and isinstance(self.latest_messages_payload.get("content"), str):
            user_input_for_router = self.latest_messages_payload["content"]
        elif self.rolling_history and self.rolling_history[-1].get("role") == "user":
            user_input_for_router = self.rolling_history[-1].get("content", "")
            if isinstance(user_input_for_router, list):
                text_parts = [c.get("text", "") for c in user_input_for_router if isinstance(c, dict) and c.get("type") == "text"]
                user_input_for_router = " ".join(text_parts)

        facts_str, short_context, relevant_episodes = router.get_context(str(user_input_for_router))
        
        from datetime import datetime
        current_datetime = datetime.now().strftime("%B %d, %Y, %I:%M %p")
        
        system_prompt = f"{self.persona}\n\n[SYSTEM CLOCK: It is currently {current_datetime}]\n\nFacts:\n{facts_str}\n\nShort-Term Memory (Context of discussion):\n{short_context}\n\n"
        
        if relevant_episodes:
            system_prompt += f"Relevant Past Episodes:\n{relevant_episodes}\n\n"
            
        system_prompt += """
[TOOLING NOTE]
Tool execution is handled by a separate planner. Do not output JSON tool blocks in your reply.
Just respond directly via text/voice.
"""
        if not use_latest_user_payload:
            system_prompt += "\n[FOLLOW-UP MODE]\nYou are replying after a completed tool action. Use one concise sentence, ground it in the latest TOOL_RESULT, and do not repeat prior wording verbatim.\n"
        
        messages = [{"role": "system", "content": system_prompt}]
        if use_latest_user_payload and self.rolling_history and self.rolling_history[-1].get("role") == "user":
            # Replace the final user text-only history item with the multimodal/latest payload.
            messages.extend(self.rolling_history[:-1])
            messages.append(self.latest_messages_payload)
        else:
            # For TOOL_RESULT follow-ups, include full rolling history as-is.
            messages.extend(self.rolling_history)
        
        if mood_override:
            messages.append({"role": "system", "content": f"[FINAL REMINDER: {mood_override}]"})
        
        # Start Worker
        self.llm_thread = LLMThread(self.client, messages, self.memory_data, allow_tool_planner=allow_tool_planner)
        self.llm_thread.reply_signal.connect(self.on_llm_reply)
        self.llm_thread.tool_signal.connect(self.on_tool_call)
        self.llm_thread.finished.connect(self._on_llm_thread_finished)
        self.llm_thread.start()
        
    def _on_llm_thread_finished(self):
        # When Cuppa finishes speaking/generating, let the next queued message trigger
        if hasattr(self, 'llm_thread') and self.llm_thread is self.sender():
            self._process_next_message()

    def _debug_tool_event(self, event, **fields):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        details = " | ".join(f"{k}={fields[k]}" for k in sorted(fields))
        if details:
            print(f"[TOOL DISPATCH {ts}] {event} | {details}")
        else:
            print(f"[TOOL DISPATCH {ts}] {event}")

    def _should_enable_tool_planner(self, text: str) -> bool:
        """Heuristic gate: only enable the tool planner when the user is clearly asking
        for an action, not just chatting about training in general.

        This prevents casual conversation like 'I started pre_hard, it’s getting crushed'
        from repeatedly spamming get_training_status.
        """
        t = (text or "").lower()

        # System alerts and internal prompts should not trigger tools by default;
        # they generally describe events rather than request actions.
        if t.startswith("[system alert:"):
            return False

        # Strong action phrases that clearly map to tools.
        action_keywords = [
            "show graph",
            "show the graph"
            "open graph",
            "open the graph",
            "training graph",
            "live graph",
            "graph window",
            "close graph",
            "close the graph",
            "status",
            "stats",
            "training progress",
            "how is training going",
            "how's training going",
            "what's the current training",
            "what is the current training",
            "backup model",
            "save the model",
            "save model",
            "start training",
            "stop training",
            "run a simulation",
            "run simulation",
            "play a simulation",
            "play the simulation",
            "watch a simulation",
        ]

        if any(k in t for k in action_keywords):
            return True

        # If the user explicitly says "show" or "open" with "graph" or "chart" in a question,
        # treat it as a graph request.
        if "?" in t and ("show" in t or "open" in t):
            if "graph" in t or "chart" in t:
                return True

        # Otherwise, default to pure conversation (no tools).
        return False

    def on_tool_call(self, tool_call):
        tool_name = tool_call.get("TOOL", "")
        args = tool_call.get("ARGS", {})
        self._debug_tool_event("received", raw=repr(tool_call), tool=tool_name)

        try:
            if not isinstance(args, dict):
                self._debug_tool_event("invalid_args_type", tool=tool_name, args_type=type(args).__name__)
                args = {}

            if tool_name == "get_training_status":
                self.set_avatar("coding")
                result = tools.get_training_status()
                self._debug_tool_event("tool_completed", tool=tool_name, result=repr(result))
                self.rolling_history.append({"role": "system", "content": f"TOOL_RESULT ({tool_name}): {result}"})
                self.trigger_llm(allow_tool_planner=False, use_latest_user_payload=False) # Automatically respond to the new data
            elif tool_name == "show_training_graph":
                self.set_avatar("chart")
                result = tools.show_training_graph()
                self._debug_tool_event("tool_completed", tool=tool_name, result=repr(result))
                self.rolling_history.append({"role": "system", "content": f"TOOL_RESULT ({tool_name}): {result}"})
                self.trigger_llm(allow_tool_planner=False, use_latest_user_payload=False)
            elif tool_name == "show_live_graph":
                self.set_avatar("chart")
                result = tools.show_live_graph()
                self._debug_tool_event("tool_completed", tool=tool_name, result=repr(result))
                self.rolling_history.append({"role": "system", "content": f"TOOL_RESULT ({tool_name}): {result}"})
                self.trigger_llm(allow_tool_planner=False, use_latest_user_payload=False)
            elif tool_name == "close_training_graph":
                self.set_avatar("coding")
                result = tools.close_training_graph()
                self._debug_tool_event("tool_completed", tool=tool_name, result=repr(result))
                self.rolling_history.append({"role": "system", "content": f"TOOL_RESULT ({tool_name}): {result}"})
                self.trigger_llm(allow_tool_planner=False, use_latest_user_payload=False)
            elif tool_name == "run_simulation":
                self.set_avatar("gaming")
                diff = args.get("difficulty", "medium_hard")

                # Create a thread-safe callback to let Cuppa narrate the live game results
                def sim_callback(result_text):
                    self._debug_tool_event("run_simulation_callback", payload=repr(result_text))
                    # We must marshal this back to the main UI thread
                    if "Results:" in result_text:
                        prompt = f"[SYSTEM ALERT: Simulation complete.] {result_text}"
                    else:
                        prompt = f"[SYSTEM ALERT: Episode finished.] {result_text}"

                    QMetaObject.invokeMethod(self, "process_user_input",
                                           Qt.ConnectionType.QueuedConnection,
                                           Q_ARG(str, prompt))

                result = tools.run_simulation(difficulty=diff, callback=sim_callback)
                self._debug_tool_event("tool_completed", tool=tool_name, difficulty=diff, result=repr(result))
                self.rolling_history.append({"role": "system", "content": f"TOOL_RESULT ({tool_name}): {result}"})
                self.trigger_llm(allow_tool_planner=False, use_latest_user_payload=False)
            elif tool_name == "start_training":
                self.set_avatar("coding")
                diff = args.get("difficulty", "medium_hard")
                steps = args.get("timesteps", 5000000)
                result = tools.start_training(difficulty=diff, timesteps=steps)
                self._debug_tool_event("tool_completed", tool=tool_name, difficulty=diff, timesteps=steps, result=repr(result))
                self.rolling_history.append({"role": "system", "content": f"TOOL_RESULT ({tool_name}): {result}"})
                self.trigger_llm(allow_tool_planner=False, use_latest_user_payload=False)
            elif tool_name == "stop_training":
                self.set_avatar("coding")
                result = tools.stop_training()
                self._debug_tool_event("tool_completed", tool=tool_name, result=repr(result))
                self.rolling_history.append({"role": "system", "content": f"TOOL_RESULT ({tool_name}): {result}"})
                self.trigger_llm(allow_tool_planner=False, use_latest_user_payload=False)
            elif tool_name == "backup_model":
                self.set_avatar("coding")
                result = tools.backup_model()
                self._debug_tool_event("tool_completed", tool=tool_name, result=repr(result))
                self.rolling_history.append({"role": "system", "content": f"TOOL_RESULT ({tool_name}): {result}"})
                self.trigger_llm(allow_tool_planner=False, use_latest_user_payload=False)
            else:
                self._debug_tool_event("unknown_tool", tool=tool_name, args=repr(args))
                self.rolling_history.append({"role": "system", "content": f"TOOL_RESULT ({tool_name}): Unknown tool requested."})
                self.trigger_llm(allow_tool_planner=False, use_latest_user_payload=False)
        except Exception as e:
            self._debug_tool_event("tool_execution_error", tool=tool_name, error=repr(e))
            print(traceback.format_exc())
            self.rolling_history.append({"role": "system", "content": f"TOOL_RESULT ({tool_name}): ERROR - {e}"})
            self.trigger_llm(allow_tool_planner=False, use_latest_user_payload=False)

    def queue_memory_update(self, recent_history):
        """Serialize memory updates to avoid overlapping threads racing on the same dict/file."""
        if not recent_history:
            print("[Memory Queue] Skip enqueue: empty recent_history")
            return

        payload = [dict(msg) for msg in recent_history]
        print(
            f"[Memory Queue] Enqueue request | running={bool(self.memory_thread and self.memory_thread.isRunning())} | pending={self.pending_memory_history is not None}"
        )

        if self.memory_thread and self.memory_thread.isRunning():
            self.pending_memory_history = payload
            print("[Memory Queue] Worker busy -> replaced pending payload")
            return

        self.pending_memory_history = None
        self.memory_thread = MemoryUpdateThread(self.client, self.memory_data, payload)
        self.memory_thread.finished.connect(self._on_memory_update_finished)
        print("[Memory Queue] Starting worker")
        self.memory_thread.start()

    def _on_memory_update_finished(self):
        print(f"[Memory Queue] Worker finished | pending={self.pending_memory_history is not None}")
        if self.pending_memory_history:
            pending = self.pending_memory_history
            self.pending_memory_history = None
            self.queue_memory_update(pending)

    def on_llm_reply(self, reply_text):
        # Avoid back-to-back identical assistant messages; if the model repeats itself
        # verbatim, collapse it into a single, shorter acknowledgement.
        last_assistant = None
        for msg in reversed(self.rolling_history):
            if msg.get("role") == "assistant":
                last_assistant = str(msg.get("content", "")).strip()
                break

        normalized_reply = str(reply_text or "").strip()
        if last_assistant and normalized_reply == last_assistant:
            normalized_reply = "You already heard that once."

        self.chat_display.append(f"<br><b style='color:#ff5252'>{self.get_assistant_name()}:</b> {normalized_reply}<br>")
        
        # V-ScrollBar to bottom
        scrollbar = self.chat_display.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
        
        self.rolling_history.append({"role": "assistant", "content": normalized_reply})
        if len(self.rolling_history) > 10:
            print("\n[System] UI history approaching limit. Compressing...")
            self.rolling_history = router.compress_rolling_history(self.rolling_history, max_retained=6)
            
        self.memory_data["history"] = self.rolling_history
        self.update_avatar_for_mood() # Reverts from bored
        
        # Trigger memory update in background
        if len(self.rolling_history) >= 2:
            self.queue_memory_update(self.rolling_history[-2:])

    # ----------------------------------------------------
    # Animations & Idle Logic
    # ----------------------------------------------------
    
    def check_idle(self):
        """Ticks 1 time per second"""
        # If talking or listening or processing LLM, reset idle
        if pygame.mixer.get_init() and pygame.mixer.music.get_busy() or self.is_listening or getattr(self, "current_sprite_name", "") == "bored":
            self.idle_seconds = 0
            if self.is_asleep:
                self.is_asleep = False
                self.update_avatar_for_mood()
            return
            
        self.idle_seconds += 1
        
        # Go to sleep after 60 seconds
        if self.idle_seconds == 60 and not self.is_asleep:
            self.is_asleep = True
            self.update_avatar_for_mood()
            self.chat_display.append("<i style='color:#777'>[Cuppa fell asleep...]</i>")
            
        # Spontaneous wake-up trash talk (e.g. at 120 seconds, or 1% chance every second after sleep)
        if self.is_asleep and self.idle_seconds > 60:
            if self.idle_seconds % 300 == 0:
                self.proactive_thread = ProactiveVisionThread(self.client, self.memory_data)
                self.proactive_thread.reply_signal.connect(self.on_proactive_reply)
                self.proactive_thread.start()
            elif random.random() < 0.01: # 1% chance every second to wake up randomly
                self.idle_seconds = 0
                self.is_asleep = False
                self.update_avatar_for_mood()
                # Simulate a user message to trigger her spontaneously
                self.rolling_history.append({"role": "user", "content": "[SYSTEM: The user has been silent and idle for several minutes. Make a single dry observation about their absence or the current state of the project, unprompted and in character.]"})
                self.latest_messages_payload = {"role": "user", "content": "[SYSTEM: The user has been silent and idle for several minutes. Make a single dry observation about their absence or the current state of the project, unprompted and in character.]"}
                self.trigger_llm(allow_tool_planner=False)

    def on_proactive_reply(self, reply_text):
        # Wake up
        self.idle_seconds = 0
        self.is_asleep = False
        self.update_avatar_for_mood()
        
        self.chat_display.append(f"<br><i style='color:#ff9800'>[Cuppa wakes up...]</i>")
        self.chat_display.append(f"<b style='color:#ff5252'>{self.get_assistant_name()}:</b> {reply_text}<br>")
        
        # Scroll down
        scrollbar = self.chat_display.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
        
        # Speak using background thread so UI doesn't freeze
        speed = 1.0
        if "angry" in self.memory_data.get("emotions", {}).get("mood", ""): speed = 1.2
        threading.Thread(target=speak, args=(reply_text, speed), daemon=True).start()
        
        self.rolling_history.append({"role": "assistant", "content": reply_text})
        if len(self.rolling_history) > 6:
            self.rolling_history = self.rolling_history[-6:]
            
        self.memory_data["history"] = self.rolling_history
        
        # Trigger memory update in background
        if len(self.rolling_history) >= 2:
            self.queue_memory_update(self.rolling_history[-2:])

    def update_animation(self):
        """Ticks 20 times per second to animate the sprite"""
        is_talking = False
        try:
            if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                is_talking = True
        except Exception:
            pass
            
        # If talking, bounce scale between 1.0 and 1.06 rapidly
        # If idle, deeply breathe scale between 1.0 and 1.02 slowly
        target_max = 1.08 if is_talking else 1.02
        speed = 0.02 if is_talking else 0.002
        
        if self.bounce_up:
            self.bounce_scale += speed
            if self.bounce_scale >= target_max:
                self.bounce_up = False
        else:
            self.bounce_scale -= speed
            if self.bounce_scale <= 1.0:
                self.bounce_up = True
                
        self.apply_bounce_transform()

    def apply_bounce_transform(self):
        if not hasattr(self, 'base_pixmap'): return
        
        base_size = 250
        new_size = int(base_size * self.bounce_scale)
        scaled_pixmap = self.base_pixmap.scaled(
            new_size, new_size, 
            Qt.AspectRatioMode.KeepAspectRatio, 
            Qt.TransformationMode.SmoothTransformation
        )
        self.avatar_label.setPixmap(scaled_pixmap)

    # ----------------------------------------------------
    # Frameless Window Dragging Logic
    # ----------------------------------------------------
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.old_pos = event.globalPosition().toPoint()

    def mouseMoveEvent(self, event):
        if self.old_pos is not None:
            delta = QPoint(event.globalPosition().toPoint() - self.old_pos)
            self.move(self.x() + delta.x(), self.y() + delta.y())
            self.old_pos = event.globalPosition().toPoint()

    def mouseReleaseEvent(self, event):
        self.old_pos = None

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = CuppaApp()
    ex.show()
    sys.exit(app.exec())



