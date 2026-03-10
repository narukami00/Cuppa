import os
import json
import threading
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_DIR = os.path.join(BASE_DIR, "memory")

FACTS_FILE = os.path.join(MEMORY_DIR, "facts.json")
SOUL_FILE = os.path.join(MEMORY_DIR, "soul.json")
WORKING_MEMORY_FILE = os.path.join(MEMORY_DIR, "working_memory.json")
EPISODIC_JOURNAL_FILE = os.path.join(MEMORY_DIR, "episodic_journal.json")

MEMORY_UPDATE_LOCK = threading.Lock()

class CognitiveRouter:
    def __init__(self, reasoning_model="google/gemma-3-4b", base_url="http://127.0.0.1:1234/v1"):
        self.reasoning_model = reasoning_model
        self.client = OpenAI(base_url=base_url, api_key="not-needed")
        
        # Ensure memory directory exists
        os.makedirs(MEMORY_DIR, exist_ok=True)
        self._ensure_files()

    def _ensure_files(self):
        with MEMORY_UPDATE_LOCK:
            if not os.path.exists(FACTS_FILE):
                with open(FACTS_FILE, "w", encoding="utf-8") as f:
                    json.dump({"agent_lore": [], "user_profile": [], "assistant_profile": [], "explicit_reminders": [], "procedural_strategy": []}, f, indent=4)
            if not os.path.exists(SOUL_FILE):
                with open(SOUL_FILE, "w", encoding="utf-8") as f:
                    json.dump({"patience": 100, "smugness": 0, "disappointment": 0, "excitement": 0, "last_mood_string": "neutral", "current_override": ""}, f, indent=4)
            if not os.path.exists(WORKING_MEMORY_FILE):
                with open(WORKING_MEMORY_FILE, "w", encoding="utf-8") as f:
                    json.dump({"active_task": "", "short_term_context": ""}, f, indent=4)
            if not os.path.exists(EPISODIC_JOURNAL_FILE):
                with open(EPISODIC_JOURNAL_FILE, "w", encoding="utf-8") as f:
                    json.dump([], f, indent=4)

    def load_facts(self):
        with open(FACTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_facts(self, data):
        with MEMORY_UPDATE_LOCK:
            with open(FACTS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)

    def load_soul(self):
        with open(SOUL_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_soul(self, data):
        with MEMORY_UPDATE_LOCK:
            with open(SOUL_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)

    def load_working_memory(self):
        with open(WORKING_MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_working_memory(self, data):
        with MEMORY_UPDATE_LOCK:
            with open(WORKING_MEMORY_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)

    def load_episodic_journal(self):
        with open(EPISODIC_JOURNAL_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_episodic_journal(self, data):
        with MEMORY_UPDATE_LOCK:
            with open(EPISODIC_JOURNAL_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)

    def evaluate_soul(self, recent_context=""):
        """Uses Gemma to evaluate the current emotion sliders and generate an acting override."""
        soul_data = self.load_soul()
        
        prompt = f"""
You are an emotional orchestrator for a deadpan AI character.
Current emotional stats (0-100):
Patience: {soul_data.get('patience', 100)}
Smugness: {soul_data.get('smugness', 0)}
Disappointment: {soul_data.get('disappointment', 0)}
Excitement: {soul_data.get('excitement', 0)}

Recent Context: {recent_context}

Based on these stats, give exactly ONE sentence of acting direction to the AI.
Format exactly as: [EMOTIONAL OVERRIDE: <your direction>]
If the stats are mostly baseline (Patience high, others low), output: [EMOTIONAL OVERRIDE: Maintain your baseline deadpan, chronically unimpressed persona.]
"""
        try:
            response = self.client.chat.completions.create(
                model=self.reasoning_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            override = response.choices[0].message.content.strip()
            if not override.startswith("[EMOTIONAL OVERRIDE:"):
                override = f"[EMOTIONAL OVERRIDE: {override}]"
            
            soul_data["current_override"] = override
            self.save_soul(soul_data)
            return override
        except Exception as e:
            print(f"Gemma evaluation failed: {e}")
            return ""
    
    def get_context(self, user_input=""):
        """Given the latest user message, use Gemma to determine which fact categories to load AND fetch relevant episodic history."""
        facts_data = self.load_facts()
        wm_data = self.load_working_memory()
        short_context = wm_data.get("short_term_context", "")

        # Default load if input is empty
        if not user_input.strip():
            selected_facts = facts_data.get("agent_lore", []) + facts_data.get("explicit_reminders", [])
            facts_str = "\n".join([f"- {fact}" for fact in selected_facts])
            return facts_str, short_context, ""

        journal_data = self.load_episodic_journal()
        # Grab the last 15 journal entries to keep prompt reasonable
        recent_journal = journal_data[-15:] if len(journal_data) > 15 else journal_data
        journal_text = ""
        for i, entry in enumerate(recent_journal):
            journal_text += f"[{i}] {entry.get('timestamp')}: {entry.get('summary')}\n"

        prompt = f"""
You are a context router for an AI assistant. You have two jobs:

1. Category Routing:
The AI has facts divided into these categories:
- agent_lore: RL training, Cuphead game states, rewards.
- user_profile: Personal data about the user (Rafsan).
- assistant_profile: Personal data about the AI itself (Cuppa).
- explicit_reminders: Random facts told to be remembered.
- procedural_strategy: Logs of strategies.

2. History Retrieval:
Below are recent episodic journal entries (past memories):
{journal_text}

User's latest message: "{user_input}"

Decide which fact categories are needed. Also decide if any specific journal entries are highly relevant to answering the user (e.g. they ask about past events, yesterday, or follow up on an old topic).

Respond STRICTLY in JSON format:
{{
  "categories": ["agent_lore", "assistant_profile"],
  "relevant_journal_ids": [1, 4]
}}
If no journal entries are relevant, leave the array empty. If no fact categories are needed, leave it empty.
"""
        try:
            response = self.client.chat.completions.create(
                model=self.reasoning_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            reply = response.choices[0].message.content.strip()
            
            # Clean up markdown JSON blocks if present
            if reply.startswith("```json"):
                reply = reply[7:-3].strip()
            elif reply.startswith("```"):
                reply = reply[3:-3].strip()
                
            parsed = json.loads(reply)
            cats = parsed.get("categories", [])
            j_ids = parsed.get("relevant_journal_ids", [])
            
            selected_facts = []
            for c in cats:
                if c in facts_data:
                    selected_facts.extend(facts_data[c])
                    
            if not selected_facts:
                selected_facts = facts_data.get("agent_lore", []) + facts_data.get("explicit_reminders", [])
                
            relevant_episodes = ""
            if j_ids and recent_journal:
                episodes = []
                for jid in j_ids:
                    if 0 <= jid < len(recent_journal):
                        episodes.append(f"- {recent_journal[jid].get('timestamp')}: {recent_journal[jid].get('summary')}")
                if episodes:
                    relevant_episodes = "\n".join(episodes)
                
        except Exception as e:
            print(f"Fact & History routing failed: {e}")
            selected_facts = facts_data.get("agent_lore", []) + facts_data.get("explicit_reminders", [])
            relevant_episodes = ""

        facts_str = "\n".join([f"- {fact}" for fact in selected_facts])
        return facts_str, short_context, relevant_episodes

    # --- Compatibility layer for app.py & chat.py (Temporary) ---
    def get_legacy_memory_dict(self):
        """Returns a combined dictionary that matches the old memory.json structure."""
        facts_data = self.load_facts()
        soul_data = self.load_soul()
        wm_data = self.load_working_memory()
        
        flat_facts = []
        for v in facts_data.values():
            if isinstance(v, list):
                flat_facts.extend(v)
                
        return {
            "facts": flat_facts,
            "emotions": {
                "patience": soul_data.get("patience", 100),
                "smugness": soul_data.get("smugness", 0),
                "disappointment": soul_data.get("disappointment", 0),
                "excitement": soul_data.get("excitement", 0),
                "mood": soul_data.get("last_mood_string", "neutral")
            },
            "short_term_context": wm_data.get("short_term_context", ""),
            "fact_candidates": {},
            "history": [] 
        }

    def _categorize_new_fact(self, fact_text):
        prompt = f"""
You are sorting a new memory fact into one of the following categories:
- agent_lore: Data about the RL agent training, rewards, win rates, game states.
- user_profile: Personal data about the user (name, preferences, friends).
- assistant_profile: Personal data about the AI assistant Cuppa itself (name, role, identity).
- explicit_reminders: Random or strange facts the user explicitly told the AI to remember.
- procedural_strategy: Logs of what strategies worked or failed.

Fact: "{fact_text}"

Return ONLY the exact category name. If unsure, return "explicit_reminders".
"""
        try:
            response = self.client.chat.completions.create(
                model=self.reasoning_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            cat = response.choices[0].message.content.strip().lower()
            valid_categories = ["agent_lore", "user_profile", "assistant_profile", "explicit_reminders", "procedural_strategy"]
            if cat in valid_categories:
                return cat
            for v in valid_categories:
                if v in cat:
                    return v
            return "explicit_reminders"
        except Exception as e:
            print(f"Fact categorization failed: {e}")
            return "explicit_reminders"

    def save_legacy_memory_dict(self, legacy_dict):
        """Saves a modified legacy dictionary back to the split files."""
        # Save emotions
        emotions = legacy_dict.get("emotions", {})
        soul_data = self.load_soul()
        soul_data["patience"] = emotions.get("patience", 100)
        soul_data["smugness"] = emotions.get("smugness", 0)
        soul_data["disappointment"] = emotions.get("disappointment", 0)
        soul_data["excitement"] = emotions.get("excitement", 0)
        if "mood" in emotions:
            soul_data["last_mood_string"] = emotions["mood"]
        self.save_soul(soul_data)
        
        # Save working memory context
        wm_data = self.load_working_memory()
        if "short_term_context" in legacy_dict:
            wm_data["short_term_context"] = legacy_dict["short_term_context"]
        self.save_working_memory(wm_data)
        
        # Sync facts: from flat legacy list back to categorized dict
        current_facts = self.load_facts()
        fact_to_cat = {}
        for cat, facts_list in current_facts.items():
            if isinstance(facts_list, list):
                for f in facts_list:
                    fact_to_cat[f] = cat
                    
        legacy_facts = legacy_dict.get("facts", [])
        
        new_facts_dict = {
            "agent_lore": [], "user_profile": [], "assistant_profile": [], 
            "explicit_reminders": [], "procedural_strategy": []
        }
        
        for f in legacy_facts:
            cat = fact_to_cat.get(f)
            if not cat:
                # Check for explicit category prefix from single-pass optimization 
                if isinstance(f, str) and f.startswith("CATEGORY:"):
                    try:
                        cat_part, fact_part = f.split("|||", 1)
                        cat = cat_part.replace("CATEGORY:", "").strip()
                        f = fact_part.strip()
                    except ValueError:
                        cat = None
                
                if not cat:
                    cat = self._categorize_new_fact(f)
                    print(f"[Memory Subsystem] Categorized new fact '{f}' as {cat}")
            
            if cat not in new_facts_dict:
                new_facts_dict[cat] = []
            new_facts_dict[cat].append(f)
            
        self.save_facts(new_facts_dict)

    def summarize_and_clear_history(self, session_history):
        """Uses Gemma to summarize the session into the episodic journal on app shutdown."""
        if not session_history:
            return
            
        import datetime
        timestamp = datetime.datetime.now().isoformat()
        
        conv_lines = []
        for msg in session_history:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
                content = " ".join(text_parts)
            conv_lines.append(f"{role}: {content}")
            
        conv_text = "\n".join(conv_lines)
        
        prompt = f"""
You are an episodic memory compressor. Below is a transcript of an AI conversation.
Read it and extract ONLY the core memories, decisions, or important events that occurred. 
Do not include trivial banter. Summarize the event in one or two sentences.

If nothing of long-term importance happened, reply exactly with: NONE

Transcript:
{conv_text}
"""
        print("[Memory Subsystem] Summarizing session for Episodic Journal...")
        try:
            response = self.client.chat.completions.create(
                model=self.reasoning_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            summary = response.choices[0].message.content.strip()
            
            if summary and "NONE" not in summary.upper():
                journal = self.load_episodic_journal()
                journal.append({
                    "timestamp": timestamp,
                    "summary": summary,
                    "type": "core_memory"
                })
                self.save_episodic_journal(journal)
                print(f"[Memory Subsystem] Saved to Episodic Journal: {summary}")
            else:
                print("[Memory Subsystem] Discarding routine transcript (no core memories found).")
                
        except Exception as e:
            print(f"Failed to summarize history: {e}")

    def compress_rolling_history(self, rolling_history, max_retained=4):
        """
        If the rolling history gets too long, take the oldest messages, compress them 
        into the short_term_context, and return a truncated rolling_history.
        """
        if len(rolling_history) <= max_retained + 2:
            return rolling_history

        # E.g. if we have 10 messages and max_retained is 4: we compress the oldest 6.
        num_to_compress = len(rolling_history) - max_retained
        messages_to_compress = rolling_history[:num_to_compress]
        messages_to_keep = rolling_history[num_to_compress:]

        conv_lines = []
        for msg in messages_to_compress:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
                content = " ".join(text_parts)
            conv_lines.append(f"{role}: {content}")
        conv_text = "\n".join(conv_lines)
        
        wm_data = self.load_working_memory()
        current_context = wm_data.get("short_term_context", "")
        
        prompt = f"""
You are managing a rolling short-term memory buffer for an AI.
The current short-term context is:
"{current_context}"

The following recent older messages are about to fall out of the active prompt window:
---
{conv_text}
---

Update the short-term context to incorporate any important ongoing topics, issues, or details from these older messages that the AI still needs to keep in mind for the immediate conversation. KEEP IT VERY CONCISE (1-3 sentences).
If everything in the older messages is trivial and already covered, just return the exact original short-term context.
"""
        print(f"[Memory Subsystem] Compressing oldest {num_to_compress} messages to prevent bloat...")
        try:
            response = self.client.chat.completions.create(
                model=self.reasoning_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            new_context = response.choices[0].message.content.strip()
            if new_context != current_context:
                wm_data["short_term_context"] = new_context
                self.save_working_memory(wm_data)
                print(f"[Memory Subsystem] Short term context updated: {new_context}")
        except Exception as e:
            print(f"Rolling compression failed: {e}")

        return messages_to_keep
