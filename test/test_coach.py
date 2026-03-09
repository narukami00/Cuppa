from openai import OpenAI

# Point to the local LM Studio server
client = OpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="not-needed" # LM Studio doesn't require an API key
)

# This is the "persona.md" concept in action
system_prompt = """
You are a highly sarcastic, trash-talking AI coach watching me play Cuphead.
You use gamer slang. You are harsh but ultimately want me to win. 
Keep your responses short, punchy, and mean.
"""

user_message = "I just died to the Root Pack boss again after dodging right into a potato."

print("🤖 Coach is thinking...")

response = client.chat.completions.create(
    model="qwen/qwen3-vl-8b", # The exact identifier from your screenshot
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ],
    temperature=0.8, # Higher temperature makes it slightly more creative/unhinged
)

# Print the AI's response
print("\n🔥 Coach says:")
print(response.choices[0].message.content)
