import os
import json
import threading
import re
from openai import OpenAI

from audio import listen_and_transcribe, speak, stop_audio
from vision import capture_screen_base64, capture_webcam_base64

from cognition import CognitiveRouter

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PERSONA_FILE = os.path.join(BASE_DIR, "persona.md")

router = CognitiveRouter()

def load_persona():
    with open(PERSONA_FILE, "r", encoding="utf-8") as f:
        return f.read()


def _extract_operations(reply_text):
    """Parse model output into a list of memory operations as robustly as possible."""
    import re

    if not reply_text:
        return []

    cleaned = reply_text.strip()
    cleaned = re.sub(r"<thought>.*?</thought>", "", cleaned, flags=re.DOTALL).strip()

    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    candidates = []
    arr_start, arr_end = cleaned.find("["), cleaned.rfind("]")
    if arr_start != -1 and arr_end != -1 and arr_end >= arr_start:
        candidates.append(cleaned[arr_start : arr_end + 1])

    obj_start, obj_end = cleaned.find("{"), cleaned.rfind("}")
    if obj_start != -1 and obj_end != -1 and obj_end >= obj_start:
        candidates.append(cleaned[obj_start : obj_end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return [parsed]
            if isinstance(parsed, list):
                return parsed
        except Exception:
            continue

    print(f"Memory parser warning: could not parse operations from reply: {cleaned[:300]}")
    return []


def _normalize_action(action):
    if not action:
        return ""

    action = str(action).strip().upper()
    aliases = {
        "ADD_FACT": "ADD",
        "INSERT": "ADD",
        "CREATE": "ADD",
        "REPLACE": "UPDATE",
        "MODIFY": "UPDATE",
        "REMOVE": "DELETE",
        "DROP": "DELETE",
        "UPDATE_SHORT_TERM_CONTEXT": "UPDATE_CONTEXT",
        "SET_CONTEXT": "UPDATE_CONTEXT",
        "SET_SHORT_TERM_CONTEXT": "UPDATE_CONTEXT",
        "CHANGE_MOOD": "SET_MOOD",
    }
    return aliases.get(action, action)


def _extract_user_text(recent_conversation):
    user_text = ""
    for msg in recent_conversation:
        role = msg.get("role", "")
        content = msg.get("content", "")

        if isinstance(content, list):
            text_parts = [
                c.get("text", "")
                for c in content
                if isinstance(c, dict) and c.get("type") == "text"
            ]
            content = " ".join([part for part in text_parts if part])

        content = str(content).strip()
        if role == "user" and content:
            user_text = content
    return user_text


def _normalize_fact_text(fact_text):
    normalized = re.sub(r"\s+", " ", str(fact_text).strip())
    normalized = normalized.rstrip(" .")
    if not normalized:
        return ""
    return normalized + "."


def _fact_key(fact_text):
    return _normalize_fact_text(fact_text).lower()


def _split_clauses(user_text):
    text = re.sub(r"\s+", " ", user_text).strip()
    if not text:
        return []
    parts = re.split(r"[.!?]+|\s+and\s+", text, flags=re.IGNORECASE)
    return [p.strip(" ,;:-") for p in parts if p and p.strip(" ,;:-")]


def _extract_significant_fact_candidates(recent_conversation):
    """Extract durable facts using explicit intent + identity-style heuristics."""
    user_text = _extract_user_text(recent_conversation)
    if not user_text:
        return []

    lower = user_text.lower()
    remember_cues = ["remember", "important", "fact", "never change", "store this", "keep this"]
    has_memory_intent = any(cue in lower for cue in remember_cues)

    candidates = []

    my_bday_match = re.search(
        r"my\s+birthday\s+(?:is|=|:)?\s*([a-zA-Z]+\s+\d{1,2},?\s*\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
        user_text,
        re.IGNORECASE,
    )
    if my_bday_match:
        candidates.append({"fact": f"User's birthday is {my_bday_match.group(1).strip()}.", "priority": "high"})

    your_bday_match = re.search(
        r"your\s+birthday\s+(?:is|=|:)?\s*([a-zA-Z]+\s+\d{1,2},?\s*\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
        user_text,
        re.IGNORECASE,
    )
    if your_bday_match:
        candidates.append({"fact": f"The user says Cuppa's birthday is {your_bday_match.group(1).strip()}.", "priority": "high"})

    name_match = re.search(r"(?:my\s+name\s+is|call\s+me)\s+([A-Za-z][A-Za-z '\-]{1,60})", user_text, re.IGNORECASE)
    if name_match:
        candidates.append({"fact": f"User's name is {name_match.group(1).strip()}.", "priority": "high"})

    favorite_match = re.search(
        r"(?:remember\s+that\s+)?my\s+favorite\s+([a-zA-Z_ ]{2,30})\s+is\s+([^\.!?]+)",
        user_text,
        re.IGNORECASE,
    )
    if favorite_match:
        subject = favorite_match.group(1).strip().lower()
        value = favorite_match.group(2).strip()
        candidates.append({"fact": f"User's favorite {subject} is {value}.", "priority": "high"})

    for clause in _split_clauses(user_text):
        clause_l = clause.lower()

        if not any(x in clause_l for x in [" is ", " are "]):
            continue
        if clause_l.startswith(("you should", "please", "can you", "do not", "don't")):
            continue
        if len(clause) < 6 or len(clause) > 140:
            continue

        proper_subject = bool(re.match(r"^[A-Z][a-zA-Z0-9_'\-]+", clause))
        self_identity = clause_l.startswith(("my ", "i am ", "i'm ", "we are ", "our "))
        enduring_cue = any(x in clause_l for x in ["always", "never", "undeniable", "official", "permanent"])

        if has_memory_intent or proper_subject or self_identity or enduring_cue:
            fact = _normalize_fact_text(clause)
            if fact:
                priority = "high" if (has_memory_intent or self_identity or enduring_cue) else "normal"
                candidates.append({"fact": fact, "priority": priority})

    dedup = []
    seen = set()
    for c in candidates:
        k = _fact_key(c["fact"])
        if k and k not in seen:
            seen.add(k)
            dedup.append(c)
    return dedup


def _promote_rule_based_facts(memory_data, current_facts, recent_conversation):
    """Promote significant facts to long-term memory, with repeat-based fallback."""
    candidates_store = memory_data.setdefault("fact_candidates", {})
    extracted = _extract_significant_fact_candidates(recent_conversation)

    if extracted:
        print(f"[Memory DEBUG] Rule-based extracted candidates: {[c['fact'] for c in extracted]}")

    existing_keys = {_fact_key(f) for f in current_facts}
    added = []

    for item in extracted:
        fact = _normalize_fact_text(item.get("fact", ""))
        if not fact:
            continue

        key = _fact_key(fact)
        if key in existing_keys:
            candidates_store.pop(key, None)
            continue

        entry = candidates_store.get(key, {"count": 0, "fact": fact})
        entry["count"] = int(entry.get("count", 0)) + 1
        entry["fact"] = fact
        candidates_store[key] = entry

        threshold = 1 if item.get("priority") == "high" else 2
        if entry["count"] >= threshold:
            current_facts.append(fact)
            existing_keys.add(key)
            added.append(fact)
            candidates_store.pop(key, None)

    if len(candidates_store) > 80:
        sorted_items = sorted(candidates_store.items(), key=lambda kv: kv[1].get("count", 0), reverse=True)
        memory_data["fact_candidates"] = dict(sorted_items[:80])

    return added


def _fallback_short_term_context(recent_conversation):
    """Fallback context rewrite when the model does not emit UPDATE_CONTEXT."""
    user_text = _extract_user_text(recent_conversation)
    if not user_text:
        return ""

    compact = re.sub(r"\s+", " ", user_text).strip()
    if len(compact) > 220:
        compact = compact[:217].rstrip() + "..."

    lower = compact.lower()
    if "birthday" in lower:
        return f"The current topic is birthday details and personal memory sharing: {compact}"
    if any(word in lower for word in ["remember", "fact", "note this", "important", "never change"]):
        return f"The user is emphasizing a memorable personal detail: {compact}"
    if any(word in lower for word in ["king", "queen", "title", "nickname"]):
        return f"The user is discussing a title or nickname with Cuppa: {compact}"

    return f"Current conversation topic: {compact}"

def update_knowledge_base(client, memory_data, recent_conversation):
    """Uses the LLM to decide if any new facts should be added, updated, or deleted, and manages emotions."""
    from cognition import MEMORY_UPDATE_LOCK
    with MEMORY_UPDATE_LOCK:
        current_facts = memory_data.setdefault("facts", [])
        current_emotions = memory_data.setdefault(
            "emotions",
            {
                "patience": 100,
                "smugness": 0,
                "disappointment": 0,
                "excitement": 0,
                "mood": "neutral",
            },
        )
        short_term_context = memory_data.get("short_term_context", "")
        memory_data.setdefault("fact_candidates", {})

        conv_lines = []
        for msg in recent_conversation:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, list):
                text_parts = [c["text"] for c in content if c.get("type") == "text"]
                content = " ".join(text_parts)
            conv_lines.append(f"{role}: {content}")
        conv_text = "\n".join(conv_lines)

        facts_with_ids = (
            "\n".join([f"[{i}] {fact}" for i, fact in enumerate(current_facts)])
            if current_facts
            else "None"
        )
        emotions_str = json.dumps(current_emotions, indent=2)

        prompt = f"""
    You are a memory manager. Look at this recent conversation and the current facts you know.
    Your job is to update the facts to keep them accurate and concise, AND manage emotional state.

    Current Facts:
    {facts_with_ids}

    Current Emotions:
    {emotions_str}

    Current Short-Term Context:
    "{short_term_context}"

    Recent Conversation:
    {conv_text}

    Instructions:
    1. If there is NEW core info (Name, preferences, game state, etc.), ADD it to facts. 
       YOU MUST SPECIFY A CATEGORY: 'agent_lore', 'user_profile', 'assistant_profile', 'explicit_reminders', or 'procedural_strategy'.
    2. If a current fact is outdated, UPDATE it.
    3. If a current fact is no longer relevant, DELETE it.
    4. Important Context: Rewrite the 'short_term_context' to accurately reflect whatever temporary casual topic or event is currently being discussed. This acts as rolling short-term memory. It will be updated almost every conversation based on the topic.
    5. If the user's behavior warrants an emotional shift (e.g., they repeated themselves, failed again, succeeded, apologized), output a MODIFY_EMOTION action to change a value (0-100) or SET_MOOD action to change the mood string.
    6. IMPORTANT: To prevent getting permanently stuck in extreme moods, if the user acts normally or apologizes, you MUST naturally reset/decay extreme emotions back towards neutral baseline (patience up to 100, others down to 0).

    Respond STRICTLY with a valid JSON array of operations.
    Examples of objects inside the array:
    {{"action": "ADD", "category": "agent_lore", "fact": "User is playing on hard mode"}}
    {{"action": "UPDATE", "id": 0, "fact": "The user is training an RL agent on hard difficulty."}}
    {{"action": "DELETE", "id": 1}}
    {{"action": "UPDATE_CONTEXT", "context": "The user just complained the agent died to a potato."}}
    {{"action": "MODIFY_EMOTION", "emotion": "patience", "value": 80, "reason": "User repeated themselves"}}
    {{"action": "SET_MOOD", "mood": "angry"}}

    If no changes are needed, return an empty array: []
    """

        try:
            response = client.chat.completions.create(
                model="google/gemma-3-4b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )

            reply = response.choices[0].message.content.strip()
            print("\n[Memory DEBUG] Raw memory-manager reply (first 300 chars):")
            print(reply[:300])
            operations = _extract_operations(reply)
            action_debug = [
                _normalize_action(op.get("action", ""))
                for op in operations
                if isinstance(op, dict)
            ]
            print(f"[Memory DEBUG] Parsed operations: {len(operations)} | actions={action_debug}")

            changes_made = False
            any_fact_change = False
            context_updated_by_model = False

            def get_op_id(op):
                try:
                    val = op.get("id")
                    if val is None:
                        val = op.get("fact_id")
                    return int(val) if val is not None else -1
                except Exception:
                    return -1

            for op in sorted(operations, key=get_op_id, reverse=True):
                action = _normalize_action(op.get("action", ""))

                fact_val = op.get("fact")
                if fact_val is None:
                    fact_val = op.get("new_fact")
                if fact_val is None:
                    fact_val = op.get("content")

                id_val = get_op_id(op)

                if action == "ADD" and fact_val:
                    fact = str(fact_val).strip()
                    category = op.get("category")
                    if fact and fact not in current_facts:
                        # Optimization: pass category to router via prefix to avoid 2nd LLM call
                        if category:
                            fact_to_add = f"CATEGORY:{category}|||{fact}"
                            current_facts.append(fact_to_add)
                        else:
                            current_facts.append(fact)
                        print(f"\n[Memory ADDED]: {fact}")
                        changes_made = True
                        any_fact_change = True

                elif action == "UPDATE" and id_val != -1 and fact_val:
                    idx = id_val
                    if 0 <= idx < len(current_facts):
                        old_fact = current_facts[idx]
                        new_fact = str(fact_val).strip()
                        if new_fact and old_fact != new_fact:
                            current_facts[idx] = new_fact
                            print(
                                f"\n[Memory UPDATED - ID {idx}]: '{old_fact}' -> '{current_facts[idx]}'"
                            )
                            changes_made = True
                            any_fact_change = True

                elif action == "DELETE" and id_val != -1:
                    idx = id_val
                    if 0 <= idx < len(current_facts):
                        deleted = current_facts.pop(idx)
                        print(f"\n[Memory DELETED - ID {idx}]: '{deleted}'")
                        changes_made = True
                        any_fact_change = True

                context_val = op.get("context") or op.get("new_context") or op.get("content")
                if action == "UPDATE_CONTEXT" and context_val:
                    new_context = str(context_val).strip()
                    context_updated_by_model = True
                    if new_context != memory_data.get("short_term_context", ""):
                        memory_data["short_term_context"] = new_context
                        print(f"\n[Context UPDATED]: '{new_context}'")
                        changes_made = True
                    else:
                        print("[Memory DEBUG] Model supplied UPDATE_CONTEXT but context is unchanged.")

                elif action == "MODIFY_EMOTION" and op.get("emotion") and "value" in op:
                    emotion = str(op["emotion"]).lower()
                    if emotion in current_emotions:
                        old_val = current_emotions[emotion]
                        current_emotions[emotion] = max(0, min(100, int(op["value"])))
                        print(
                            f"\n[Emotion UPDATED]: {emotion} {old_val} -> {current_emotions[emotion]} ({op.get('reason', '')})"
                        )
                        changes_made = True

                mood_val = op.get("mood") or op.get("new_mood") or op.get("state")
                if action == "SET_MOOD" and mood_val:
                    old_mood = current_emotions.get("mood", "neutral")
                    new_mood = str(mood_val).lower()
                    if old_mood != new_mood:
                        current_emotions["mood"] = new_mood
                        print(f"\n[Mood CHANGED]: {old_mood} -> {new_mood}")
                        changes_made = True

            # Deterministic promotion pass for significant user facts.
            promoted_facts = _promote_rule_based_facts(memory_data, current_facts, recent_conversation)
            if promoted_facts:
                for pf in promoted_facts:
                    print(f"\n[Memory RULE-ADD]: {pf}")
                any_fact_change = True
                changes_made = True

            if not context_updated_by_model:
                fallback_context = _fallback_short_term_context(recent_conversation)
                if fallback_context and fallback_context != memory_data.get("short_term_context", ""):
                    memory_data["short_term_context"] = fallback_context
                    print(f"\n[Context FALLBACK UPDATED]: '{fallback_context}'")
                    changes_made = True

            print(
                f"[Memory DEBUG] Cycle complete | changed={changes_made} | facts={len(current_facts)} | short_ctx_len={len(memory_data.get('short_term_context', ''))}"
            )
            return changes_made

        except Exception as e:
            print(f"Failed to update memory: {e}")
            try:
                print(f"Raw reply was: {reply}")
            except Exception:
                pass

        return False


def main():
    print("Initializing Coach...")
    client = OpenAI(
        base_url="http://127.0.0.1:1234/v1",
        api_key="not-needed"
    )

    persona = load_persona()
    memory_data = router.get_legacy_memory_dict()

    # We will only keep a tiny rolling window of history for immediate context context
    rolling_history = memory_data.get("history", [])[-6:]

    print("Coach is ready! Type 'quit' to exit.")
    print("-" * 40)

    while True:
        try:
            print("\n" + "-"*40)
            print("[Press Enter directly to use Voice, or type your message and press Enter]")
            user_input = input("You: ").strip()

            # The instant the user hits Enter (to type or talk), cut off Cuppa's voice!
            stop_audio()

            if user_input.lower() in ['quit', 'exit']:
                break

            if not user_input:
                user_input = listen_and_transcribe()
                if not user_input:
                    print("Did not hear anything clear. Try again.")
                    continue
                print(f"\nYou (Voice): {user_input}")

            emotions = memory_data.setdefault("emotions", {
                "patience": 100, "smugness": 0, "disappointment": 0, "excitement": 0, "mood": "neutral"
            })
            patience = emotions.get("patience", 100)
            smugness = emotions.get("smugness", 0)
            disappointment = emotions.get("disappointment", 0)
            excitement = emotions.get("excitement", 0)

            soul_data = router.load_soul()
            mood_override = soul_data.get("current_override", "")
            if mood_override:
                mood_override += "\n"

            speed_multiplier = 1.0

            if patience < 30:
                speed_multiplier = 1.3
            elif smugness > 70:
                speed_multiplier = 0.9
            elif disappointment > 70:
                speed_multiplier = 0.9
            elif excitement > 70:
                speed_multiplier = 1.2
            elif emotions.get("mood") == "angry":
                speed_multiplier = 1.2

            # Build the dynamic system prompt with current facts
            facts_str, short_context, relevant_episodes = router.get_context(user_input)
            system_prompt = f"{persona}\n\nHere are the core facts you know about the user and the situation:\n{facts_str}\n\nShort-Term Memory (Context of discussion):\n{short_context}\n\n"
            if relevant_episodes:
                system_prompt += f"Relevant Past Episodes:\n{relevant_episodes}\n\n"

            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(rolling_history)
            
            # Recency Bias Fix: Inject mood at the very end as a reminder
            if mood_override:
                messages.append({"role": "system", "content": f"[FINAL REMINDER: {mood_override}]"})

            # Add new user message
            # Check if this should be a multimodal vision request
            user_text_lower = user_input.lower()

            # Webcam Triggers
            if any(word in user_text_lower for word in ["webcam", "camera", "look at me", "see me"]):
                print("📷 Turning on Webcam...")
                base64_img = capture_webcam_base64()
                if base64_img:
                    msg_content = [
                        {"type": "text", "text": user_input},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                    ]
                    messages.append({"role": "user", "content": msg_content})
                    rolling_history.append({"role": "user", "content": user_input})
                else:
                    print("❌ Failed to capture webcam. Sending as text only.")
                    messages.append({"role": "user", "content": user_input})
                    rolling_history.append({"role": "user", "content": user_input})

            # Screen Triggers
            elif any(word in user_text_lower for word in ["look", "screen", "see this", "did you see", "did u see"]):
                print("📸 Taking a look at your screen...")
                base64_img = capture_screen_base64()
                if base64_img:
                    msg_content = [
                        {"type": "text", "text": user_input},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                    ]
                    messages.append({"role": "user", "content": msg_content})
                    rolling_history.append({"role": "user", "content": user_input})
                else:
                    print("❌ Failed to capture screen. Sending as text only.")
                    messages.append({"role": "user", "content": user_input})
                    rolling_history.append({"role": "user", "content": user_input})
            else:
                messages.append({"role": "user", "content": user_input})
                rolling_history.append({"role": "user", "content": user_input})

            response = client.chat.completions.create(
                model="qwen/qwen3-vl-8b",
                messages=messages,
                temperature=0.8,
            )

            ai_reply = response.choices[0].message.content
            print(f"\nCoach: {ai_reply}\n")

            speak(ai_reply, speed=speed_multiplier) # 4. Save and rolling memory
            rolling_history.append({"role": "user", "content": user_input})
            rolling_history.append({"role": "assistant", "content": ai_reply})
            if len(rolling_history) > 10:
                print("\n[System] Chat history approaching limit. Compressing...")
                rolling_history = router.compress_rolling_history(rolling_history, max_retained=6)

            memory_data["history"] = rolling_history

            # Use the LLM to silently see if it should learn anything new from the last exchange
            # We do this in a background thread so the prompt instantly returns to the user!
            def _background_update():
                try:
                    updated = update_knowledge_base(client, memory_data, [rolling_history[-2], rolling_history[-1]])
                    if updated:
                        router.save_legacy_memory_dict(memory_data)
                    
                    # Also evaluate and set the emotional soul override
                    context = memory_data.get("short_term_context", "")
                    router.evaluate_soul(recent_context=context)
                except Exception as e:
                    pass

            threading.Thread(target=_background_update, daemon=True).start()

        except KeyboardInterrupt:
            print("\nExiting...")
            # 8.4 Fix: Ensure any background thread finishes
            for t in threading.enumerate():
                if t.name == "BackgroundMemoryUpdate" and t.is_alive():
                    print("[System] Finalizing background memory sync...")
                    t.join(timeout=3)
            break
        except Exception as e:
            print(f"Error connecting to LM Studio: {e}")
            break

    print("\n[System] Shutting down Coach... compiling episodic journal.")
    if rolling_history:
        router.summarize_and_clear_history(rolling_history)

if __name__ == "__main__":
    main()
