import re
import json

ai_reply = """I am booting up the simulation now. Watch the screen!
```json
{"TOOL": "run_simulation", "ARGS": {}}
```"""

tool_call = None
match = re.search(r'```json\s*(\{.*?\})\s*```', ai_reply, re.DOTALL)
if not match:
    match = re.search(r'\{.*"TOOL".*?\}', ai_reply, re.DOTALL)
    
if match:
    try:
        tool_call = json.loads(match.group(1) if match.lastindex else match.group(0))
        ai_reply = ai_reply.replace(match.group(0), "").replace("```json", "").replace("```", "").strip()
    except Exception as e:
        print(f"Tool parse error: {e}")

if not ai_reply:
    ai_reply = "Executing tool..."

print("Final Spoken Reply:", ai_reply)
print("Tool JSON:", tool_call)
