import os
from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, APITimeoutError, APIStatusError
from memory_db import init_db, add_note, get_memory_context, save_turn

load_dotenv()

# 1. Local RTX 3060 (llama-server)
LOCAL_URL = os.getenv("LOCAL_LLM_URL", "http://localhost:8080/v1")
LOCAL_MODEL = os.getenv("LOCAL_LLM_MODEL", "unsloth/Qwen3.5-9B-GGUF:Q4_K_M")

# 2. Primary Cloud (OpenRouter free tier)
CLOUD_API_KEY = os.getenv("CLOUD_LLM_API_KEY")
CLOUD_URL = os.getenv("CLOUD_LLM_URL", "https://openrouter.ai/api/v1")
CLOUD_MODEL = os.getenv("CLOUD_LLM_MODEL", "openrouter/free")

# 3. Backup Cloud (DeepSeek when OpenRouter :free hits 429 rate limits)
BACKUP_API_KEY = os.getenv("DEEPSEEK_API_KEY")
BACKUP_URL = "https://api.deepseek.com/v1"
BACKUP_MODEL = "deepseek-chat"

local_client = OpenAI(base_url=LOCAL_URL, api_key="local", timeout=90.0)
cloud_client = (
    OpenAI(base_url=CLOUD_URL, api_key=CLOUD_API_KEY, timeout=60.0)
    if CLOUD_API_KEY
    else None
)
backup_client = (
    OpenAI(base_url=BACKUP_URL, api_key=BACKUP_API_KEY, timeout=60.0)
    if BACKUP_API_KEY
    else None
)

def _call_llm(messages: list[dict]) -> str:
    # Tier 1: Local GPU if running
    if LOCAL_URL:
        try:
            res = local_client.chat.completions.create(
                model=LOCAL_MODEL,
                messages=messages,
                temperature=0.3,
                max_tokens=350,
            )
            return res.choices[0].message.content.strip()
        except (APIConnectionError, APITimeoutError):
            pass

    # Tier 2: OpenRouter cloud
    if cloud_client:
        try:
            res = cloud_client.chat.completions.create(
                model=CLOUD_MODEL,
                messages=messages,
                temperature=0.3,
                max_tokens=350,
            )
            return res.choices[0].message.content.strip()
        except (APIConnectionError, APITimeoutError, APIStatusError) as e:
            print(f"[OpenRouter fallback triggered]: {e}")

    # Tier 3: DeepSeek backup
    if backup_client:
        res = backup_client.chat.completions.create(
            model=BACKUP_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=350,
        )
        return res.choices[0].message.content.strip()

    raise RuntimeError("All LLM backends (Local, OpenRouter, DeepSeek) failed.")

def ask_mentor(user_message: str) -> str:
    notes_block, recent_history = get_memory_context(limit_messages=4)

    system_context = (
        "You are Reuel's Senior Data Scientist mentor inside The Sanctuary. "
        "Be concise, direct, and slightly witty. Jump straight into the answer—"
        "never start responses with 'Simplicity:', 'Reliability:', or 'Impact:' headers.\n\n"
        f"Saved Memory & Active Projects:\n{notes_block}"
    )

    messages = [{"role": "system", "content": system_context}]
    messages.extend(recent_history)
    messages.append({"role": "user", "content": user_message})

    reply = _call_llm(messages)
    save_turn("user", user_message)
    save_turn("assistant", reply)
    return reply

if __name__ == "__main__":
    init_db()
    print("The Sanctuary CLI is live! Type '/note <text>' to save memory, or 'exit' to quit.\n")
    while True:
        user_in = input("You: ").strip()
        if not user_in or user_in.lower() == "exit":
            break
        if user_in.startswith("/note "):
            add_note("Manual Note", user_in[6:].strip())
            print("Mentor: Saved to memory.\n")
            continue
        print(f"\nMentor: {ask_mentor(user_in)}\n")