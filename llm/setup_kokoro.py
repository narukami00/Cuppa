import os
import requests
import sys

def download_file(url, out_path):
    if os.path.exists(out_path):
        print(f"Already exists: {out_path}")
        return
        
    print(f"Downloading {url} to {out_path}...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        downloaded = 0
        
        with open(out_path, 'wb') as f:
            for chunk in response.iter_content(block_size):
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = int(50 * downloaded / total_size)
                    sys.stdout.write(f"\r[{'=' * percent}{' ' * (50 - percent)}] {downloaded / (1024*1024):.2f} MB")
                    sys.stdout.flush()
        print("\nDownload complete!")
    except Exception as e:
        print(f"\nFailed to download {url}: {e}")

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx"
    voices_url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.json"
    
    model_dir = os.path.join(base_dir, "models", "kokoro")
    os.makedirs(model_dir, exist_ok=True)
    
    download_file(model_url, os.path.join(model_dir, "kokoro-v0_19.onnx"))
    download_file(voices_url, os.path.join(model_dir, "voices.json"))

if __name__ == "__main__":
    main()
