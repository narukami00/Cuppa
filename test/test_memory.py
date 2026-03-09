import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../llm')))
from openai import OpenAI
from chat import update_knowledge_base, load_memory

def test():
    client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="not-needed")
    memory_data = load_memory()
    recent_history = [
        {"role": "user", "content": "Hey Cuppa, remember that my favorite color is literally neon purple!"},
        {"role": "assistant", "content": "I don't care, but I'll write it down since you're the boss."}
    ]
    
    print("Testing update_knowledge_base...")
    updated = update_knowledge_base(client, memory_data, recent_history)
    print(f"Update returned: {updated}")
    if updated:
        print("New memory data:")
        print(json.dumps(memory_data, indent=2))

if __name__ == "__main__":
    test()
