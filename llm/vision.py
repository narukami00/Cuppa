import base64
import io
import os
import cv2
from PIL import ImageGrab

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VISION_HISTORY_DIR = os.path.join(BASE_DIR, "vision_history")
os.makedirs(VISION_HISTORY_DIR, exist_ok=True)

def capture_screen_base64(max_width=1024):
    """
    Captures the primary monitor, resizes it to a reasonable width while preserving aspect ratio,
    and returns it as a base64 encoded JPEG string suitable for the Vision API.
    """
    try:
        # Capture the entire screen
        screenshot = ImageGrab.grab()
        
        # Calculate new height maintaining aspect ratio
        original_width, original_height = screenshot.size
        if original_width > max_width:
            ratio = max_width / float(original_width)
            new_height = int((float(original_height) * float(ratio)))
            screenshot = screenshot.resize((max_width, new_height))
            
        # Convert to JPEG bytes
        buffered = io.BytesIO()
        screenshot.convert("RGB").save(buffered, format="JPEG", quality=80)
        
        # Save a copy locally for the future App UI
        local_path = os.path.join(VISION_HISTORY_DIR, "latest_screenshot.jpg")
        screenshot.convert("RGB").save(local_path, format="JPEG", quality=90)
        print(f"🖼️ Screenshot saved locally to {local_path}")
        
        # Encode as base64 string
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        return img_str
        
    except Exception as e:
        print(f"Error capturing screen: {e}")
        return None

def capture_webcam_base64(max_width=1024):
    """
    Briefly opens the primary webcam, captures a single frame, saves it locally for the App UI, 
    and returns a base64 encoded JPEG string.
    """
    try:
        # 0 is usually the primary built-in or USB webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not open the webcam.")
            return None
            
        # Give the camera a split second to adjust lighting
        for _ in range(5):
            cap.read()
            
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print("❌ Error: Failed to grab frame from webcam.")
            return None
            
        # Convert BGR (OpenCV default) to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        from PIL import Image
        img = Image.fromarray(frame_rgb)
        
        # Calculate new height maintaining aspect ratio
        original_width, original_height = img.size
        if original_width > max_width:
            ratio = max_width / float(original_width)
            new_height = int((float(original_height) * float(ratio)))
            img = img.resize((max_width, new_height))
            
        # Convert to JPEG bytes
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG", quality=80)
        
        # Save a copy locally for the future App UI
        local_path = os.path.join(VISION_HISTORY_DIR, "latest_webcam.jpg")
        img.save(local_path, format="JPEG", quality=90)
        print(f"📷 Webcam snap saved locally to {local_path}")
        
        # Encode as base64 string
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        return img_str
        
    except Exception as e:
        print(f"Error capturing webcam: {e}")
        return None
