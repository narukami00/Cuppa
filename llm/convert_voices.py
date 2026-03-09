import json
import numpy as np
import os

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(base_dir, "voices.json")
    bin_path = os.path.join(base_dir, "voices.bin")
    
    print(f"Loading voices from {json_path}...")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    print(f"Converting to NumPy array for kokoro-onnx...")
    voices_dict = {k: np.array(v, dtype=np.float32) for k, v in data.items()}
    np.save(bin_path, voices_dict)
    print(f"Successfully saved {bin_path}")

if __name__ == "__main__":
    main()
