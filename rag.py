"""Phase 4 RAG pipeline: Dense (BGE-M3 + NumPy), BM25, Hybrid RRF, and bge-reranker-v2-m3 (ONNX) + Ollama."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
import os
from pathlib import Path
import re
from typing import Any
import unicodedata

import numpy as np
import requests

from ingest import DEFAULT_EMBED_MODEL, DEFAULT_INDEX_DIR, DEFAULT_OLLAMA_URL, embed_texts_ollama

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

try:
    import onnxruntime as ort
    from tokenizers import Tokenizer
except ImportError:
    ort = None
    Tokenizer = None


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_LLM_MODEL = os.environ.get("OLLAMA_LLM_MODEL", "llama3.2:latest")
DEFAULT_RERANKER_DIR = PROJECT_DIR / "models" / "bge-reranker-v2-m3-onnx"
DEFAULT_RERANKER_FILE = "onnx/model_int8.onnx"
DEFAULT_MODE = "hybrid"
DEFAULT_CANDIDATE_K = 6
DEFAULT_NUM_CTX = 1024
DEFAULT_NUM_PREDICT = 160
DEFAULT_MAX_CHUNK_CHARS = 650
DEFAULT_KEEP_ALIVE = "30m"
VALID_MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")

_OLLAMA_SESSION = requests.Session()

IDK_MESSAGES = {
    "en": "I don't know based on the provided documents.",
    "hi": "दिए गए दस्तावेज़ों के आधार पर मुझे इसकी जानकारी नहीं है।",
    "mr": "दिलेल्या कागदपत्रांच्या आधारे मला याची माहिती नाही.",
}

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi (Devanagari script)",
    "mr": "Marathi (Devanagari script)",
}

# Lightweight word hints to distinguish Marathi vs Hindi when text is in Devanagari.
_MARATHI_WORDS = {
    "आहे",
    "आहेत",
    "नाही",
    "काय",
    "कसे",
    "कसा",
    "कशी",
    "मिळते",
    "मिळतो",
    "साठी",
    "कोण",
    "कोणत्या",
    "किती",
    "माहिती",
    "आणि",
    "होय",
    "असते",
    "करावे",
    "पाहिजे",
    "कोणास",
}

_HINDI_WORDS = {
    "है",
    "हैं",
    "नहीं",
    "क्या",
    "कैसे",
    "कैसा",
    "कैसी",
    "मिलता",
    "मिलती",
    "लिए",
    "कौन",
    "कितना",
    "कितनी",
    "जानकारी",
    "और",
    "का",
    "की",
    "के",
    "में",
    "पर",
    "को",
}

# Preserve ASCII words/numbers and complete Devanagari words (including matras/combining marks), excluding danda punctuation (। ॥).
_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0900-\u0963\u0966-\u097f]+")


def detect_language(text: str) -> str:
    """Detect whether a question is in English ('en'), Hindi ('hi'), or Marathi ('mr')."""
    devanagari_chars = len(re.findall(r"[\u0900-\u097F]", text))
    latin_chars = len(re.findall(r"[A-Za-z]", text))
    if devanagari_chars == 0 or devanagari_chars < latin_chars * 0.3:
        return "en"

    # 'ळ' (U+0933) is strongly characteristic of Marathi compared to Hindi.
    mr_score = 2 if "ळ" in text else 0
    hi_score = 0

    tokens = re.findall(r"[\u0900-\u097F]+", text)
    for tok in tokens:
        if tok in _MARATHI_WORDS:
            mr_score += 1
        if tok in _HINDI_WORDS:
            hi_score += 1

    return "mr" if mr_score > hi_score else "hi"


def tokenize_for_bm25(text: str) -> list[str]:
    """Unicode-aware tokenizer keeping English words/numbers and full Devanagari words intact."""
    normalized = unicodedata.normalize("NFC", text or "").lower()
    return _BM25_TOKEN_RE.findall(normalized)


def build_bm25_index(chunks: list[dict[str, Any]]) -> Any:
    """Build a rank-bm25 BM25Okapi index over chunks."""
    if BM25Okapi is None:
        raise RuntimeError("rank-bm25 is not installed (`pip install rank-bm25`).")
    corpus = [tokenize_for_bm25(c["text"]) for c in chunks]
    return BM25Okapi(corpus)


class BGERerankerONNX:
    """Lightweight ONNX Runtime wrapper for BAAI/bge-reranker-v2-m3 (no PyTorch required)."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_RERANKER_DIR,
        model_file: str = DEFAULT_RERANKER_FILE,
        max_length: int = 256,
    ) -> None:
        if ort is None or Tokenizer is None:
            raise RuntimeError(
                "onnxruntime and tokenizers are required for the reranker "
                "(`pip install onnxruntime tokenizers`)."
            )
        model_path = model_dir / model_file
        tok_path = model_dir / "tokenizer.json"
        if not model_path.exists() or not tok_path.exists():
            raise FileNotFoundError(
                f"Reranker files not found in {model_dir}. "
                f"Expected {model_file} and tokenizer.json."
            )

        self.model_dir = model_dir
        self.max_length = max_length
        raw_tokenizer = Tokenizer.from_file(str(tok_path))
        if hasattr(raw_tokenizer, "compile"):
            # tokenizers >= 1.0 API
            self._is_compiled = True
            self.tokenizer = raw_tokenizer.compile()
        else:
            # tokenizers 0.x API
            self._is_compiled = False
            raw_tokenizer.enable_truncation(max_length=max_length)
            raw_tokenizer.no_padding()
            self.tokenizer = raw_tokenizer

        self.pad_id = self.tokenizer.token_to_id("<pad>")
        if self.pad_id is None:
            self.pad_id = 1
        self.eos_id = self.tokenizer.token_to_id("</s>")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def _encode_pair(self, query: str, passage: str) -> tuple[list[int], list[int]]:
        if self._is_compiled:
            enc = self.tokenizer.encode((query, passage))
        else:
            enc = self.tokenizer.encode(query, passage)
        ids = list(enc.ids)
        mask = list(enc.attention_mask)
        if len(ids) > self.max_length:
            ids = ids[: self.max_length]
            mask = mask[: self.max_length]
            if self.eos_id is not None:
                ids[-1] = self.eos_id
        return ids, mask

    def score_pairs(self, query: str, passages: list[str], batch_size: int = 8) -> list[float]:
        """Return sigmoid relevance scores (0.0 to 1.0) for each (query, passage) pair."""
        if not passages:
            return []

        all_scores: list[float] = []
        for i in range(0, len(passages), batch_size):
            batch_passages = passages[i : i + batch_size]
            encodings = [self._encode_pair(query, p) for p in batch_passages]
            max_len = max(len(ids) for ids, _ in encodings)

            input_ids = np.full((len(encodings), max_len), self.pad_id, dtype=np.int64)
            attention_mask = np.zeros((len(encodings), max_len), dtype=np.int64)
            for row_idx, (ids, mask) in enumerate(encodings):
                length = len(ids)
                input_ids[row_idx, :length] = ids
                attention_mask[row_idx, :length] = mask

            feeds: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            logits = self.session.run(None, feeds)[0]
            flat = np.asarray(logits, dtype=np.float32).reshape(-1)
            probs = 1.0 / (1.0 + np.exp(-np.clip(flat, -50.0, 50.0)))
            all_scores.extend(float(v) for v in probs)
        return all_scores


def load_index(index_dir: Path = DEFAULT_INDEX_DIR) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Load embeddings, chunk metadata, and index metadata from disk."""
    emb_path = index_dir / "embeddings.npz"
    chunks_path = index_dir / "chunks.json"
    meta_path = index_dir / "index_meta.json"

    if not emb_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            f"Index not found in {index_dir}. Run `python ingest.py` first."
        )

    with np.load(emb_path) as data:
        embeddings = data["embeddings"].astype(np.float32)

    with chunks_path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    meta: dict[str, Any] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

    return embeddings, chunks, meta


def retrieve_dense(
    query: str,
    embeddings: np.ndarray,
    chunks: list[dict[str, Any]],
    top_k: int = 5,
    embed_model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> list[dict[str, Any]]:
    """Retrieve top_k chunks using cosine similarity over unit-normalized NumPy vectors."""
    if embeddings.size == 0 or not chunks:
        return []

    query_vec = embed_texts_ollama(
        [query],
        model=embed_model,
        ollama_url=ollama_url,
        batch_size=1,
    )[0]
    scores = embeddings @ query_vec
    k = min(top_k, len(chunks))
    top_indices = np.argsort(scores)[::-1][:k]

    results: list[dict[str, Any]] = []
    for idx in top_indices:
        chunk = dict(chunks[int(idx)])
        score = float(scores[int(idx)])
        chunk["score"] = score
        chunk["dense_score"] = score
        chunk["_idx"] = int(idx)
        results.append(chunk)
    return results


def retrieve_bm25(
    query: str,
    chunks: list[dict[str, Any]],
    bm25_index: Any = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve top_k chunks using BM25 lexical matching (Unicode/Devanagari aware)."""
    if not chunks:
        return []
    if bm25_index is None:
        bm25_index = build_bm25_index(chunks)

    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

    scores = np.asarray(bm25_index.get_scores(query_tokens), dtype=np.float32)
    k = min(top_k, len(chunks))
    top_indices = np.argsort(scores)[::-1][:k]

    results: list[dict[str, Any]] = []
    for idx in top_indices:
        score = float(scores[int(idx)])
        chunk = dict(chunks[int(idx)])
        chunk["score"] = score
        chunk["bm25_score"] = score
        chunk["_idx"] = int(idx)
        results.append(chunk)
    return results


def retrieve_hybrid(
    query: str,
    embeddings: np.ndarray,
    chunks: list[dict[str, Any]],
    *,
    bm25_index: Any = None,
    top_k: int = 5,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rrf_k: int = 60,
    embed_model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> list[dict[str, Any]]:
    """Fuse dense (BGE-M3) and BM25 rankings using Reciprocal Rank Fusion (RRF)."""
    if not chunks:
        return []

    pool_k = min(max(candidate_k, top_k), len(chunks))
    dense_hits = retrieve_dense(
        query,
        embeddings,
        chunks,
        top_k=pool_k,
        embed_model=embed_model,
        ollama_url=ollama_url,
    )
    bm25_hits = retrieve_bm25(query, chunks, bm25_index=bm25_index, top_k=pool_k)

    fused: dict[int, dict[str, Any]] = {}
    rrf_scores: dict[int, float] = {}

    for rank, item in enumerate(dense_hits, start=1):
        idx = item["_idx"]
        fused.setdefault(idx, dict(item))
        fused[idx]["dense_score"] = item["dense_score"]
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    for rank, item in enumerate(bm25_hits, start=1):
        # Skip zero-score BM25 noise when blending rankings.
        if item["bm25_score"] <= 0.0:
            continue
        idx = item["_idx"]
        if idx not in fused:
            fused[idx] = dict(item)
        else:
            fused[idx]["bm25_score"] = item["bm25_score"]
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    ranked_indices = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)[: min(top_k, len(fused))]
    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        chunk = fused[idx]
        chunk["rrf_score"] = float(rrf_scores[idx])
        chunk["score"] = float(rrf_scores[idx])
        results.append(chunk)
    return results


def retrieve(
    query: str,
    embeddings: np.ndarray,
    chunks: list[dict[str, Any]],
    *,
    mode: str = DEFAULT_MODE,
    top_k: int = 5,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rrf_k: int = 60,
    bm25_index: Any = None,
    reranker: BGERerankerONNX | None = None,
    embed_model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> list[dict[str, Any]]:
    """Unified retrieval interface supporting dense, bm25, hybrid, and hybrid_rerank."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown retrieval mode '{mode}'. Choose from: {', '.join(VALID_MODES)}")

    if mode == "dense":
        return retrieve_dense(
            query,
            embeddings,
            chunks,
            top_k=top_k,
            embed_model=embed_model,
            ollama_url=ollama_url,
        )

    if mode == "bm25":
        return retrieve_bm25(query, chunks, bm25_index=bm25_index, top_k=top_k)

    if mode == "hybrid":
        return retrieve_hybrid(
            query,
            embeddings,
            chunks,
            bm25_index=bm25_index,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            embed_model=embed_model,
            ollama_url=ollama_url,
        )

    # hybrid_rerank: get top candidate_k via Hybrid RRF, then rerank with bge-reranker-v2-m3.
    candidates = retrieve_hybrid(
        query,
        embeddings,
        chunks,
        bm25_index=bm25_index,
        top_k=max(candidate_k, top_k),
        candidate_k=candidate_k,
        rrf_k=rrf_k,
        embed_model=embed_model,
        ollama_url=ollama_url,
    )
    if not candidates:
        return []
    if reranker is None:
        reranker = BGERerankerONNX()

    rerank_scores = reranker.score_pairs(query, [c["text"] for c in candidates])
    for cand, r_score in zip(candidates, rerank_scores):
        cand["rerank_score"] = float(r_score)
        cand["score"] = float(r_score)

    candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    return candidates[: min(top_k, len(candidates))]


_CITATION_RE = re.compile(r"\[([^,\[\]]+?),\s*p\.?\s*(\d+)\]", flags=re.IGNORECASE)


def verify_citations(
    answer: str,
    retrieved: list[dict[str, Any]],
) -> tuple[str, list[str], list[str]]:
    """Keep only inline [file, p. page] citations that actually exist in retrieved sources."""
    allowed = {(s["file"].strip().lower(), int(s["page"])) for s in retrieved}
    valid: list[str] = []
    dropped: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        fname = match.group(1).strip()
        page = int(match.group(2))
        label = f"[{fname}, p. {page}]"
        if (fname.lower(), page) in allowed:
            if label not in valid:
                valid.append(label)
            return label
        dropped.append(label)
        return ""

    cleaned = _CITATION_RE.sub(_replace, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,।!?])", r"\1", cleaned).strip()
    return cleaned, valid, dropped


def build_prompt(
    question: str,
    retrieved: list[dict[str, Any]],
    lang: str,
    *,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> tuple[str, str]:
    """Construct concise, strict honesty & grounding prompts optimized for fast CPU inference."""
    lang_name = LANGUAGE_NAMES.get(lang, "English")
    idk_phrase = IDK_MESSAGES.get(lang, IDK_MESSAGES["en"])

    context_blocks = []
    for item in retrieved:
        text = " ".join(item["text"].split())
        if max_chunk_chars > 0 and len(text) > max_chunk_chars:
            text = text[:max_chunk_chars].rstrip() + "..."
        context_blocks.append(f"[{item['file']}, p. {item['page']}] {text}")
    context_text = "\n\n".join(context_blocks)

    lang_instruction = f"Reply strictly in {lang_name}. Be brief, clear, and use short bullet points."
    if lang == "mr":
        lang_instruction = (
            "Reply ONLY in clean, natural, grammatically correct Marathi (Devanagari script). "
            "Do NOT mix Hindi words or copy broken spellings. Use short, readable bullet points."
        )
    elif lang == "hi":
        lang_instruction = (
            "Reply ONLY in clean, natural, grammatically correct Hindi (Devanagari script). "
            "Do NOT mix Marathi words. Use short, readable bullet points."
        )

    system_prompt = (
        "You are SarkarSahayak, an honest government scheme helper.\n"
        "RULES:\n"
        "1. Use ONLY facts explicitly in the Excerpts. Never guess or invent schemes, amounts, dates, or documents.\n"
        "2. Cite the exact header [file, p. page] for every fact.\n"
        "3. State clearly if a requested detail is not in the Excerpts.\n"
        f"4. If the Excerpts do not answer the question, reply EXACTLY: {idk_phrase}\n"
        f"5. {lang_instruction}"
    )

    user_prompt = (
        f"Excerpts:\n{context_text}\n\n"
        f"Question: {question}\n"
        f"Answer briefly in {lang_name} using ONLY the Excerpts and cite [file, p. page]:"
    )
    return system_prompt, user_prompt


def is_low_confidence(
    top: dict[str, Any],
    mode: str,
    *,
    min_score: float = 0.35,
    min_rerank_score: float = 0.25,
) -> bool:
    """Return True if the top retrieved chunk falls below the mode's confidence threshold."""
    if mode == "hybrid_rerank" and "rerank_score" in top:
        return top["rerank_score"] < min_rerank_score
    if mode == "dense":
        return top["score"] < min_score
    if mode == "hybrid":
        return top.get("dense_score", 0.0) < min_score and top.get("bm25_score", 0.0) <= 0.0
    if mode == "bm25":
        return top["score"] <= 0.0
    return False


def is_abstention(answer: str, lang: str) -> bool:
    """Return True if the model answer indicates it could not find the answer."""
    idk_phrase = IDK_MESSAGES.get(lang, IDK_MESSAGES["en"])
    return (
        answer.strip().lower() == idk_phrase.lower()
        or "i don't know" in answer.lower()
        or "जानकारी नहीं है" in answer
        or "माहिती नाही" in answer
    )


def generate_ollama_stream(
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 180,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
) -> Iterator[str]:
    """Stream tokens from Ollama /api/chat for lower perceived latency."""
    url = f"{ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": True,
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0.0,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        resp = _OLLAMA_SESSION.post(url, json=payload, stream=True, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not connect to Ollama at {ollama_url}. Make sure Ollama is running."
        ) from exc

    if resp.status_code != 200:
        body = resp.text.strip()
        resp.close()
        raise RuntimeError(
            f"Ollama /api/chat returned HTTP {resp.status_code}: {body}. "
            f"Check that model '{model}' is installed (`ollama pull {model}`)."
        )

    try:
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            chunk = json.loads(line)
            content = chunk.get("message", {}).get("content") or ""
            if content:
                yield content
            if chunk.get("done"):
                break
    finally:
        resp.close()


def warm_models(
    embed_model: str = DEFAULT_EMBED_MODEL,
    llm_model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
) -> None:
    """Keep Ollama embedding and chat models loaded in memory so first queries are fast."""
    base = ollama_url.rstrip("/")
    try:
        _OLLAMA_SESSION.post(
            f"{base}/api/embed",
            json={"model": embed_model, "input": ["warmup"], "keep_alive": keep_alive},
            timeout=30,
        )
    except requests.RequestException:
        pass
    try:
        _OLLAMA_SESSION.post(
            f"{base}/api/chat",
            json={
                "model": llm_model,
                "stream": False,
                "keep_alive": keep_alive,
                "messages": [],
            },
            timeout=30,
        )
    except requests.RequestException:
        pass


def generate_ollama(
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 180,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
) -> str:
    """Call Ollama /api/chat with temperature=0 for grounded, reproducible answers."""
    url = f"{ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0.0,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        resp = _OLLAMA_SESSION.post(url, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not connect to Ollama at {ollama_url}. Make sure Ollama is running."
        ) from exc

    if resp.status_code != 200:
        raise RuntimeError(
            f"Ollama /api/chat returned HTTP {resp.status_code}: {resp.text.strip()}. "
            f"Check that model '{model}' is installed (`ollama pull {model}`)."
        )

    data = resp.json()
    return (data.get("message", {}).get("content") or "").strip()


def answer_question(
    question: str,
    embeddings: np.ndarray,
    chunks: list[dict[str, Any]],
    *,
    mode: str = DEFAULT_MODE,
    top_k: int = 3,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    min_score: float = 0.30,
    min_rerank_score: float = 0.10,
    bm25_index: Any = None,
    reranker: BGERerankerONNX | None = None,
    embed_model: str = DEFAULT_EMBED_MODEL,
    llm_model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    retrieved: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run full RAG flow and return answer + metadata + retrieved passages."""
    lang = detect_language(question)
    if retrieved is None:
        retrieved = retrieve(
            question,
            embeddings,
            chunks,
            mode=mode,
            top_k=top_k,
            candidate_k=candidate_k,
            bm25_index=bm25_index,
            reranker=reranker,
            embed_model=embed_model,
            ollama_url=ollama_url,
        )

    if not retrieved:
        return {
            "question": question,
            "language": lang,
            "mode": mode,
            "answer": IDK_MESSAGES.get(lang, IDK_MESSAGES["en"]),
            "abstained": True,
            "abstain_reason": "no_results",
            "top_score": 0.0,
            "sources": [],
            "llm_model": llm_model,
        }

    top = retrieved[0]
    if is_low_confidence(top, mode, min_score=min_score, min_rerank_score=min_rerank_score):
        return {
            "question": question,
            "language": lang,
            "mode": mode,
            "answer": IDK_MESSAGES.get(lang, IDK_MESSAGES["en"]),
            "abstained": True,
            "abstain_reason": "low_retrieval_score",
            "top_score": float(top["score"]),
            "sources": retrieved,
            "llm_model": llm_model,
        }

    system_prompt, user_prompt = build_prompt(question, retrieved, lang)
    # Devanagari uses ~2-3x more tokens per word than English, so give Hindi/Marathi more room.
    effective_num_predict = max(num_predict, 384) if lang in ("mr", "hi") else num_predict
    answer = generate_ollama(
        system_prompt,
        user_prompt,
        model=llm_model,
        ollama_url=ollama_url,
        num_ctx=num_ctx,
        num_predict=effective_num_predict,
    )
    abstained = is_abstention(answer, lang)
    return {
        "question": question,
        "language": lang,
        "mode": mode,
        "answer": answer,
        "abstained": abstained,
        "abstain_reason": "model_abstained" if abstained else None,
        "top_score": float(top["score"]),
        "sources": retrieved,
        "llm_model": llm_model,
    }


def _print_result(result: dict[str, Any], show_sources: bool = True) -> None:
    print(
        f"\n[Mode: {result.get('mode', 'dense')} | Language: {result['language']} | "
        f"Top score: {result['top_score']:.3f} | Abstained: {result['abstained']}]"
    )
    print("\nAnswer:")
    print(result["answer"])
    if show_sources and result["sources"]:
        print("\nSources retrieved:")
        for i, src in enumerate(result["sources"], start=1):
            preview = " ".join(src["text"].split())
            if len(preview) > 180:
                preview = preview[:180] + "..."
            extra = []
            if "dense_score" in src:
                extra.append(f"dense={src['dense_score']:.3f}")
            if "bm25_score" in src:
                extra.append(f"bm25={src['bm25_score']:.2f}")
            if "rrf_score" in src:
                extra.append(f"rrf={src['rrf_score']:.4f}")
            if "rerank_score" in src:
                extra.append(f"rerank={src['rerank_score']:.3f}")
            score_info = " ".join(extra) if extra else f"score={src['score']:.3f}"
            print(
                f"  {i}. [{src['file']}, p. {src['page']}] "
                f"{score_info} type={src.get('chunk_type', 'text')} "
                f"ocr={src.get('ocr_used', False)} | {preview}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask questions about government scheme PDFs from the command line."
    )
    parser.add_argument("question", nargs="?", help="Question in English, Hindi, or Marathi.")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--mode", type=str, default=DEFAULT_MODE, choices=VALID_MODES)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    parser.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT)
    parser.add_argument("--min-score", type=float, default=0.30)
    parser.add_argument("--min-rerank-score", type=float, default=0.10)
    parser.add_argument("--reranker-dir", type=Path, default=DEFAULT_RERANKER_DIR)
    parser.add_argument("--embed-model", type=str, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_LLM_MODEL)
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--no-sources", action="store_true")
    args = parser.parse_args()

    embeddings, chunks, meta = load_index(args.index_dir)
    embed_model = args.embed_model or meta.get("embed_model", DEFAULT_EMBED_MODEL)

    bm25_index = build_bm25_index(chunks) if args.mode in ("bm25", "hybrid", "hybrid_rerank") else None
    reranker = BGERerankerONNX(model_dir=args.reranker_dir) if args.mode == "hybrid_rerank" else None

    if args.question:
        result = answer_question(
            args.question,
            embeddings,
            chunks,
            mode=args.mode,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            min_score=args.min_score,
            min_rerank_score=args.min_rerank_score,
            bm25_index=bm25_index,
            reranker=reranker,
            embed_model=embed_model,
            llm_model=args.model,
            ollama_url=args.ollama_url,
            num_ctx=args.num_ctx,
            num_predict=args.num_predict,
        )
        _print_result(result, show_sources=not args.no_sources)
        return

    print(
        f"Loaded {len(chunks)} chunks from {args.index_dir}. "
        f"Mode={args.mode}, Embed={embed_model}, LLM={args.model}. Type 'exit' to quit."
    )
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        result = answer_question(
            question,
            embeddings,
            chunks,
            mode=args.mode,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            min_score=args.min_score,
            min_rerank_score=args.min_rerank_score,
            bm25_index=bm25_index,
            reranker=reranker,
            embed_model=embed_model,
            llm_model=args.model,
            ollama_url=args.ollama_url,
            num_ctx=args.num_ctx,
            num_predict=args.num_predict,
        )
        _print_result(result, show_sources=not args.no_sources)


if __name__ == "__main__":
    main()
