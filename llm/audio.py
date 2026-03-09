import os
import io
import asyncio
import threading
import speech_recognition as sr
from faster_whisper import WhisperModel
import edge_tts
import pygame
import soundfile as sf
from kokoro_onnx import Kokoro

# Initialize components
print("Loading Voice Modules...")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" # Prevent OpenMP crashing on windows with ctranslate2

model_size = "base.en"
whisper_model = WhisperModel(model_size, device="cpu", compute_type="int8")
recognizer = sr.Recognizer()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Note: Kokoro loading can be delayed until first use, but we do it here for simplicity
kokoro_model_path = os.path.join(BASE_DIR, "models", "kokoro", "kokoro-v0_19.onnx")
kokoro_voices_path = os.path.join(BASE_DIR, "models", "kokoro", "voices.bin")
kokoro_tts = None
if os.path.exists(kokoro_model_path) and os.path.exists(kokoro_voices_path):
    try:
        kokoro_tts = Kokoro(kokoro_model_path, kokoro_voices_path)
    except Exception as e:
        print(f"Kokoro initialization failed: {e}")

def listen_and_transcribe():
    with sr.Microphone() as source:
        print("\n\n🎤 Listening... (speak now)")
        # Let the recognizer adjust to ambient noise levels
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        recognizer.pause_threshold = 2.0 # Wait 2 seconds of silence before stopping
        try:
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=30)
        except sr.WaitTimeoutError:
            return ""
        
    print("⏳ Transcribing...")
    # Convert speech_recognition AudioData to a wav stream
    wav_bytes = audio.get_wav_data(convert_rate=16000, convert_width=2)
    wav_stream = io.BytesIO(wav_bytes)
    
    # Transcribe audio stream directly
    segments, info = whisper_model.transcribe(wav_stream, beam_size=5)
    text = "".join([segment.text for segment in segments]).strip()
    return text

def speak(text, speed=1.0):
    print("🔊 Synthesizing speech...")
    # Do NOT auto-stop existing playback here; we want queued, FIFO speech.
    # User-driven interrupts still call stop_audio() explicitly from the UI.
    if kokoro_tts:
        try:
            output_file = "coach_response.wav"
            # af_bella is a great female voice. Base speed 1.1 * emotional speed modifier
            final_speed = 1.1 * speed
            samples, sample_rate = kokoro_tts.create(text, voice="af_bella", speed=final_speed, lang="en-us")
            sf.write(output_file, samples, sample_rate)
            play_audio_file(output_file)
            return
        except Exception as e:
            print(f"Kokoro TTS generation failed: {e}. Falling back to Edge-TTS")
            
    # Fallback to edge_tts
    output_file = "coach_response.mp3"
    voice = "en-US-AriaNeural" # Dry, clear female voice
    
    async def generate_speech():
        communicate = edge_tts.Communicate(text, voice, rate="+10%") # slightly faster 
        await communicate.save(output_file)
        
    asyncio.run(generate_speech())
    play_audio_file(output_file)

def play_audio_file(output_file):
    """Play audio to completion before starting the next one.

    This enforces FIFO behavior so Cuppa always finishes her current line
    before starting the next, unless explicitly interrupted via stop_audio().
    """
    if not os.path.exists(output_file):
        return

    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init()

        # If something is already speaking, wait for it to finish instead of cutting it off.
        # This keeps speech sequential unless stop_audio() is called explicitly (e.g. user talks).
        try:
            while pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
        except Exception:
            # If mixer is in a bad state, try to re-init once.
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            try:
                pygame.mixer.init()
            except Exception:
                pass

        pygame.mixer.music.load(output_file)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
    except pygame.error:
        # Swallow playback errors to avoid crashing the coach.
        pass
    finally:
        try:
            pygame.mixer.music.unload()
        except AttributeError:
            pass
        except pygame.error:
            pass
        try:
            os.remove(output_file)
        except OSError:
            pass

def stop_audio():
    """Immediately stops playback if any is happening, allowing the user to interrupt."""
    try:
        if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
            try:
                pygame.mixer.music.unload()
            except AttributeError:
                pass
    except Exception:
        pass
