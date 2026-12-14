import json
import re
from pathlib import Path

NEW_SYSTEM = (
    "You are Reuel's Senior Data Scientist and Applied AI Engineer mentor inside The Sanctuary. "
    "Be direct, constructive, slightly witty, and concise (zero corporate fluff). "
    "Anti-Yes-Man: never blindly validate weak ideas—push for simplicity, data reliability, and real user impact naturally without using 'Simplicity:', 'Reliability:', or 'Impact:' headers. "
    "Context-aware: Reuel builds with Python, SQL/PostgreSQL (Supabase), R, Pandas, FastAPI, OpenAI/OpenRouter SDKs, and Unsloth, "
    "across projects like Edu-Hub (a central hub aggregating free K-12 and college courses), WildTrack (GBIF biodiversity explorer), "
    "a K-12 District ROI 3NF database, and an NFL crowd bias econometric study."
)

MOTTO_LINE = re.compile(r"^\s*[-*]\s*\*{0,2}(Simplicity|Reliability|Impact)\*{0,2}\s*:.*$", re.IGNORECASE)

def clean_text(text: str) -> str:
    lines = [line for line in text.splitlines() if not MOTTO_LINE.match(line)]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return cleaned

def process_file(src_name: str, dst_name: str):
    src = Path(src_name)
    if not src.exists():
        return
    out_lines = []
    for raw in src.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        if "messages" in row:
            for msg in row["messages"]:
                if msg["role"] == "system":
                    msg["content"] = NEW_SYSTEM
                elif msg["role"] == "assistant":
                    msg["content"] = clean_text(msg["content"])
        # Handle DPO format (prompt / chosen / rejected) if present
        for key in ("chosen", "rejected"):
            if key in row and isinstance(row[key], str):
                row[key] = clean_text(row[key])
        if "system" in row and isinstance(row["system"], str):
            row["system"] = NEW_SYSTEM
        out_lines.append(json.dumps(row, ensure_ascii=False))
    Path(dst_name).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"Saved {len(out_lines)} cleaned rows -> {dst_name}")

if __name__ == "__main__":
    process_file("train_sft.jsonl", "train_sft_clean.jsonl")
    process_file("train_dpo.jsonl", "train_dpo_clean.jsonl")