"""Generate QLoRA instruction-tuning datasets (train.jsonl / val.jsonl) for SarkarSahayak.

Reads indexed chunks from `data/index/chunks.json` and produces ChatML-formatted
training examples in English, Hindi, and Marathi that teach the model:
1. Strict grounding in the provided `[filename, p. page]` passages.
2. Consistent inline `[filename, p. page]` citations.
3. Exact `"I don't know"` abstention (in EN/HI/MR) when the context lacks the answer.

Usage:
    python finetune/prepare_dataset.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import rag  # noqa: E402


DEFAULT_CHUNKS_PATH = PROJECT_DIR / "data" / "index" / "chunks.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data"

SYSTEM_PROMPT = (
    "You are SarkarSahayak, an official government scheme assistant. "
    "Answer ONLY using the provided context passages. "
    "Reply in the same language as the user's question (English, Hindi, or Marathi). "
    "Always cite your sources inline as [filename, p. page]. "
    "If the answer is not in the provided context, reply with the exact abstention message "
    "in the user's language and do not guess."
)

NEGATIVE_QUESTIONS = {
    "en": [
        "What is the exact interest rate for a luxury car loan under this scheme?",
        "Can I apply for a US visa using this government scheme?",
        "What is the stock market ticker symbol for this scheme?",
    ],
    "hi": [
        "इस योजना के तहत लक्ज़री कार लोन की ब्याज दर क्या है?",
        "क्या इस सरकारी योजना से विदेश यात्रा का वीज़ा मिल सकता है?",
        "इस योजना के लिए क्रिप्टोकरेंसी वॉलेट कैसे खोलें?",
    ],
    "mr": [
        "या योजनेअंतर्गत लक्झरी कार कर्जाचा व्याजदर किती आहे?",
        "या सरकारी योजनेतून परदेश प्रवासाचा व्हिसा मिळतो का?",
        "या योजनेसाठी क्रिप्टोकरन्सी खाते कसे उघडावे?",
    ],
}

POSITIVE_TEMPLATES = {
    "en": [
        "Summarize the key rules and details from {file} (page {page}).",
        "What information does {file} provide on page {page}?",
    ],
    "hi": [
        "{file} (पृष्ठ {page}) में दी गई मुख्य जानकारी और नियम बताइए।",
        "{file} के पृष्ठ {page} के अनुसार इस योजना के बारे में क्या बताया गया है?",
    ],
    "mr": [
        "{file} (पान {page}) मधील मुख्य माहिती आणि नियम सांगा.",
        "{file} च्या पान {page} वर या योजनेबद्दल कोणती माहिती दिली आहे?",
    ],
}


def _clean_excerpt(text: str, max_chars: int = 750) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0].strip() + "..."


def _build_grounded_answer(chunk: dict, lang: str) -> str:
    citation = f"[{chunk['file']}, p. {chunk['page']}]"
    excerpt = _clean_excerpt(str(chunk.get("text", "")), max_chars=420)
    if lang == "hi":
        return f"दिए गए दस्तावेज़ के अनुसार: {excerpt} {citation}"
    if lang == "mr":
        return f"दिलेल्या कागदपत्रांनुसार: {excerpt} {citation}"
    return f"Based on the official document: {excerpt} {citation}"


def _format_context(chunks: list[dict]) -> str:
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        blocks.append(
            f"[Passage {idx}] Source: [{ch['file']}, p. {ch['page']}]\n"
            f"{_clean_excerpt(str(ch.get('text', '')), max_chars=650)}"
        )
    return "\n\n".join(blocks)


def generate_examples(chunks: list[dict], *, max_examples: int = 400, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    usable = [c for c in chunks if len(str(c.get("text", "")).strip()) >= 120]
    rng.shuffle(usable)
    selected = usable[:max_examples]

    examples: list[dict] = []
    for idx, chunk in enumerate(selected):
        text = str(chunk.get("text", ""))
        lang = rag.detect_language(text)
        if lang not in ("en", "hi", "mr"):
            lang = "en"

        distractors = [c for c in usable if c.get("chunk_id") != chunk.get("chunk_id")]
        extra = rng.sample(distractors, k=min(1, len(distractors)))
        context_chunks = [chunk] + extra
        rng.shuffle(context_chunks)
        context_str = _format_context(context_chunks)

        # ~80% grounded citation examples, ~20% strict abstention examples
        if idx % 5 == 0:
            neg_q = rng.choice(NEGATIVE_QUESTIONS[lang])
            answer = rag.IDK_MESSAGES[lang]
            question = neg_q
        else:
            tmpl = rng.choice(POSITIVE_TEMPLATES[lang])
            question = tmpl.format(file=chunk["file"], page=chunk["page"])
            answer = _build_grounded_answer(chunk, lang)

        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Context:\n{context_str}\n\nQuestion: {question}",
                    },
                    {"role": "assistant", "content": answer},
                ]
            }
        )

    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare QLoRA training JSONL from indexed chunks.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-examples", type=int, default=400)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    args = parser.parse_args()

    if not args.chunks.exists():
        raise FileNotFoundError(f"Chunks file not found: {args.chunks}. Run ingest.py first.")

    chunks = json.loads(args.chunks.read_text(encoding="utf-8"))
    examples = generate_examples(chunks, max_examples=args.max_examples)

    val_count = max(1, int(len(examples) * args.val_ratio)) if len(examples) > 10 else 0
    val_examples = examples[:val_count]
    train_examples = examples[val_count:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"

    train_path.write_text(
        "\n".join(json.dumps(ex, ensure_ascii=False) for ex in train_examples) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(ex, ensure_ascii=False) for ex in val_examples) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(train_examples)} train examples -> {train_path}")
    print(f"Generated {len(val_examples)} val examples   -> {val_path}")


if __name__ == "__main__":
    main()
