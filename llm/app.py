import sys
import os
import json
import threading
import pygame
import random
import time
import re

# ML Dependencies MUST be imported before PyQt6 on Windows to prevent WinError 1114 DLL initialization clashes
from openai import OpenAI
from audio import listen_and_transcribe, speak, stop_audio
from vision import capture_screen_base64, capture_webcam_base64
from chat import load_persona, load_memory, save_memory, update_knowledge_base
from PIL import Image, ImageFilter

# UI Dependencies
from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTextEdit, QLineEdit
from PyQt6.QtGui import QPixmap, QColor, QFont, QIcon, QImage
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QPoint, QSize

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
    
    def __init__(self, client, messages, memory_data):
        super().__init__()
        self.client = client
        self.messages = messages
        self.memory_data = memory_data
        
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
                
            response = self.client.chat.completions.create(
                model="qwen/qwen3-vl-8b", 
                messages=self.messages,
                temperature=0.8,
            )
            ai_reply = response.choices[0].message.content
            
            # Emit text to UI
            self.reply_signal.emit(ai_reply)
            
            # Speak it (this is blocking but we are in a thread)
            speak(ai_reply, speed=speed_multiplier)
            
        except Exception as e:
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
                save_memory(self.memory_data)
                print("[Memory Queue] Worker saved memory.json")
            else:
                print("[Memory Queue] Worker had no persistent changes")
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
            system_prompt = (f"{persona}\n\n[SYSTEM DIRECTIVE FOR PROACTIVE PEEKING]\n"
                             "You are silently watching the user's screen unprompted. "
                             "Check if the user is playing a game and on a 'You Died' screen, "
                             "or if they are slacking off (e.g., watching YouTube, browsing Reddit) "
                             "while their agent is supposed to be training. "
                             "If you catch them doing something roast-worthy, reply with a 1-sentence snarky roast. "
                             "IF THEY ARE JUST CODING OR WORKING NORMALLY, or if nothing interesting is happening, "
                             "reply with EXACTLY 'ALL_GOOD'. Do not say anything else.")
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": "What is on my screen right now? If I'm slacking or dead in a game, roast me!"},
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
        self.memory_data = load_memory()
        self.rolling_history = self.memory_data.get("history", [])[-6:]
        self.memory_thread = None
        self.pending_memory_history = None

        # UI State
        self.is_listening = False
        self.idle_seconds = 0
        self.is_asleep = False
        self.bounce_scale = 1.0
        self.bounce_up = True
        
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

    def process_user_input(self, text):
        if not text:
            return
            
        stop_audio() # Interrupt
        self.idle_seconds = 0
        self.is_asleep = False
        
        self.chat_display.append(f"<b style='color:#76ff03'>You:</b> {text}")
        self.text_input.clear()
        
        # Trigger 'bored' waiting sprite
        self.set_avatar("bored")
        
        user_text_lower = text.lower()
        base64_img = None
        
        # Check explicit show image triggers
        if any(w in user_text_lower for w in ["show me", "show it", "what did you see", "show picture", "show that"]):
            self.show_latest_image_bubble()
        
        # Check Vision triggers
        if any(w in user_text_lower for w in ["webcam", "camera", "look at me", "see me"]):
            self.chat_display.append("<i style='color:#4dd0e1'>[Turning on webcam...]</i>")
            QApplication.processEvents()
            base64_img = capture_webcam_base64()
            
        elif any(w in user_text_lower for w in ["look", "screen", "see this", "did you see", "did u see"]):
            self.chat_display.append("<i style='color:#4dd0e1'>[Taking a screenshot...]</i>")
            QApplication.processEvents()
            base64_img = capture_screen_base64()

        # Build message payload
        if base64_img:
            msg_content = [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
            ]
            self.latest_messages_payload = {"role": "user", "content": msg_content}
        else:
            self.latest_messages_payload = {"role": "user", "content": text}
            
        # Add to history (store text-only in rolling history to save context space)
        self.rolling_history.append({"role": "user", "content": text})
        
        self.trigger_llm()

    def trigger_llm(self):
        # Build prompt
        emotions = self.memory_data.get("emotions", {})
        patience = emotions.get("patience", 100)
        smugness = emotions.get("smugness", 0)
        disappointment = emotions.get("disappointment", 0)
        excitement = emotions.get("excitement", 0)
        
        mood_override = ""
        if patience < 30:
            mood_override = "[CRITICAL MOOD OVERRIDE: YOU ARE FURIOUS AND ANNOYED AT USER. YELL AT HIM AND SPEAK CONCISELY.]\n"
        elif smugness > 70:
            mood_override = "[CRITICAL MOOD OVERRIDE: YOU ARE EXTREMELY SMUG, CONDESCENDING, AND SUPERIOR.]\n"
        elif disappointment > 70:
            mood_override = "[CRITICAL MOOD OVERRIDE: YOU ARE DEEPLY DISAPPOINTED IN USER. HEAVY SIGHS, VERY DRY.]\n"
        elif excitement > 70:
            mood_override = "[CRITICAL MOOD OVERRIDE: YOU ARE ACTUALLY IMPRESSED AND HYPED. BE ENERGETIC!]\n"

        facts_str = "\n".join([f"- {fact}" for fact in self.memory_data.get("facts", [])])
        short_context = self.memory_data.get("short_term_context", "No recent context.")
        current_time = time.strftime("%I:%M %p")
        
        system_prompt = f"{self.persona}\n\n[SYSTEM CLOCK: It is currently {current_time}]\n\nFacts:\n{facts_str}\n\nShort-Term Memory (Context of current casual discussion):\n{short_context}\n\n{mood_override}"
        
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self.rolling_history[:-1]) # add history except the very last one we just appended
        messages.append(self.latest_messages_payload) # Add the latest (potentially multimodal) message
        
        # Start Worker
        self.llm_thread = LLMThread(self.client, messages, self.memory_data)
        self.llm_thread.reply_signal.connect(self.on_llm_reply)
        self.llm_thread.start()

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
        self.chat_display.append(f"<br><b style='color:#ff5252'>{self.get_assistant_name()}:</b> {reply_text}<br>")
        
        # V-ScrollBar to bottom
        scrollbar = self.chat_display.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
        
        self.rolling_history.append({"role": "assistant", "content": reply_text})
        if len(self.rolling_history) > 6:
            self.rolling_history = self.rolling_history[-6:]
            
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
                self.rolling_history.append({"role": "user", "content": "(The user has been completely silent and inactive for a long time. Say something unprompted to wake them up or roast their inactivity.)"})
                self.latest_messages_payload = {"role": "user", "content": "(The user has been completely silent and inactive for a long time. Say something unprompted to wake them up or roast their inactivity.)"}
                self.trigger_llm()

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



