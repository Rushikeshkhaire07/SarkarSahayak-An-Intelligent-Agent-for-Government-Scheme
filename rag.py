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
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
DEFAULT_ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
DEFAULT_RERANKER_DIR = PROJECT_DIR / "models" / "bge-reranker-v2-m3-onnx"
DEFAULT_RERANKER_FILE = "onnx/model_int8.onnx"
DEFAULT_MODE = "hybrid"
DEFAULT_CANDIDATE_K = 6
DEFAULT_NUM_CTX = 1280
DEFAULT_NUM_PREDICT = 190
DEFAULT_MAX_CHUNK_CHARS = 550
DEFAULT_MIN_DENSE_SCORE = 0.56
DEFAULT_KEEP_ALIVE = "30m"
DEFAULT_REPEAT_PENALTY = 1.15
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

# Common English/Hindi/Marathi stopwords so generic words don't inflate BM25 scores.
_BM25_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been", "to", "of", "in",
    "on", "at", "by", "for", "with", "from", "as", "and", "or", "but", "not", "no", "hi",
    "hey", "hello", "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they",
    "this", "that", "these", "those", "what", "which", "who", "whom", "where", "when",
    "why", "how", "can", "could", "would", "should", "will", "do", "does", "did", "have",
    "has", "had", "please", "tell", "give", "get", "buy", "want", "need", "about", "any",
    "कुछ", "क्या", "कैसे", "कहाँ", "कब", "क्यों", "कौन", "है", "हैं", "था", "थे", "का",
    "की", "के", "को", "में", "पर", "से", "और", "या", "यह", "वह", "मैं", "मेरा", "मेरी",
    "आप", "मुझे", "एक", "भी", "ही", "तो", "लिए", "बताएं", "बताइए",
    "आहे", "आहेत", "नाही", "काय", "कसे", "कसा", "कशी", "कोण", "कोठे", "आणि", "वा",
    "हे", "ते", "हा", "ती", "मी", "माझा", "माझी", "माझे", "मला", "तुम्ही", "साठी", "एक",
    "मध्ये", "वर", "पण", "सांगा",
}

_GREETING_RE = re.compile(
    r"^(hi+|hey+|hello+|hlo+|yo+|namaste|namaskar|pranam|good\s*(morning|afternoon|evening|night)|"
    r"नमस्ते|नमस्कार|प्रणाम|हॅलो|हेलो|राम\s*राम|सुप्रभात)[\s!.,?।]*$",
    flags=re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"^(thanks|thank\s*you|thx|ty|dhanyawad|dhanyavad|shukriya|धन्यवाद|आभार|शुक्रिया|थँक्स)[\s!.,?।]*$",
    flags=re.IGNORECASE,
)
_BYE_RE = re.compile(
    r"^(bye|goodbye|see\s*you|take\s*care|alvida|अलविदा|बाय|निरोप)[\s!.,?।]*$",
    flags=re.IGNORECASE,
)
_HELP_RE = re.compile(
    r"^(help|who\s+are\s+you|what\s+can\s+you\s+do|तुम\s*कौन\s*हो|तुम्ही\s*कोण\s*आहात|मदत|मदद)[\s!.,?।]*$",
    flags=re.IGNORECASE,
)
_DISTRESS_WORDS = {
    "sick", "ill", "hospital", "emergency", "died", "death", "widow", "orphan",
    "lost", "loss", "damage", "damaged", "flood", "rain", "storm", "fire", "drought",
    "poor", "debt", "loan", "broke", "money", "afford", "hungry", "starving",
    "struggle", "struggling", "problem", "issue", "trouble", "worried", "worry",
    "stress", "stressed", "rejected", "denied", "stuck", "failed", "help", "urgent",
    "unemployed", "jobless", "accident", "disabled", "injury", "injured", "crisis",
    "बीमार", "बीमारी", "अस्पताल", "नुकसान", "बाढ़", "सूखा", "कर्ज", "गरीब", "समस्या",
    "परेशान", "मदद", "संकट", "दुर्घटना", "बेरोजगार", "आपातकाल",
    "आजारी", "रुग्णालय", "नुकसान", "पूर", "दुष्काळ", "कर्ज", "गरीब", "समस्या",
    "त्रास", "काळजी", "मदत", "अडचण", "बेरोजगार", "अपघात", "अपंग", "विधवा",
}


def detect_tone(text: str) -> str:
    """Return 'distress' when the user shares hardship/worry, otherwise 'info'."""
    low = (text or "").lower()
    # Keep normal informational phrasing like "what are benefits of loan scheme" polite & direct.
    if re.search(r"\b(what\s+(is|are)|list|benefits?\s+of|eligib\w+|documents?\s+(needed|required)|how\s+to\s+apply)\b", low):
        if not any(w in low for w in ("sick", "hospital", "died", "flood", "damage", "lost", "urgent", "emergency", "struggl", "afford", "rejected")):
            return "info"
    tokens = set(tokenize_for_bm25(text, remove_stopwords=False))
    if tokens & _DISTRESS_WORDS:
        return "distress"
    return "info"


def match_quick_reply(
    text: str,
    lang: str | None = None,
    *,
    num_docs: int = 0,
) -> str | None:
    """Return an instant warm reply for greetings, thanks, goodbyes, and help prompts."""
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) > 60:
        return None
    lang_code = lang or detect_language(cleaned)

    if _GREETING_RE.match(cleaned):
        if lang_code == "mr":
            return (
                "नमस्कार! **सरकारसहायक** मध्ये आपले स्वागत आहे.\n\n"
                "मी तुम्हाला सरकारी योजनांची पात्रता, लाभ, आवश्यक कागदपत्रे आणि अर्जाची माहिती सोप्या भाषेत देतो. "
                "सध्या उपलब्ध असलेल्या प्रमुख योजना:\n"
                "- **PM-KISAN** (शेतकरी), **PM-JAY** (आरोग्य), **PM सूर्य घर** (सोलर)\n"
                "- **PM स्वनिधी** (विक्रेते), **PMJJBY** (विमा), **जन धन** आणि **लाडकी बहीण**\n\n"
                "आज तुम्हाला कोणत्या योजनेबद्दल किंवा समस्येबद्दल माहिती हवी आहे?"
            )
        if lang_code == "hi":
            return (
                "नमस्ते! **सरकारसहायक** में आपका स्वागत है।\n\n"
                "मैं आपको सरकारी योजनाओं की पात्रता, लाभ, ज़रूरी दस्तावेज़ और आवेदन प्रक्रिया सरल भाषा में समझाता हूँ। "
                "अभी उपलब्ध प्रमुख योजनाएँ:\n"
                "- **PM-KISAN** (किसान), **PM-JAY** (स्वास्थ्य), **PM सूर्य घर** (सोलर)\n"
                "- **PM स्वनिधी** (स्ट्रीट वेंडर), **PMJJBY** (बीमा), **जन-धन** और **लाडकी बहीण**\n\n"
                "आज मैं आपकी किस योजना या समस्या में मदद करूँ?"
            )
        return (
            "Hello! Welcome to **SarkarSahayak**.\n\n"
            "I can help you understand government scheme eligibility, benefits, required documents, and next steps "
            "in **English, हिंदी, or मराठी**. Popular topics right now:\n"
            "- **PM-KISAN** (farmers) · **PM-JAY** (health cover)\n"
            "- **PM Surya Ghar** (rooftop solar) · **PM SVANidhi** (street vendor loans)\n"
            "- **PMJDY** (Jan-Dhan) · **PMJJBY** (life insurance) · **Ladki Bahin** (Marathi)\n\n"
            "Tell me about your situation or ask any scheme question to get started!"
        )

    if _THANKS_RE.match(cleaned):
        if lang_code == "mr":
            return "आपले मनःपूर्वक स्वागत आहे! आणखी कोणतीही मदत लागल्यास निःसंकोच विचारा."
        if lang_code == "hi":
            return "आपका स्वागत है! अगर आपको कोई और जानकारी या मदद चाहिए, तो बेझिझक पूछें।"
        return "You're very welcome! I'm always here if you have more questions or need help with another scheme."

    if _BYE_RE.match(cleaned):
        if lang_code == "mr":
            return "काळजी घ्या! कधीही पुन्हा सरकारी योजनांबद्दल माहिती हवी असल्यास मी इथेच आहे. नमस्कार!"
        if lang_code == "hi":
            return "अपना ध्यान रखें! कभी भी सरकारी योजनाओं से जुड़ी मदद चाहिए हो, तो फिर पूछें। नमस्ते!"
        return "Take care! Feel free to come back anytime you need help with government schemes."

    if _HELP_RE.match(cleaned):
        if lang_code == "mr":
            return (
                "मी **सरकारसहायक** आहे — सरकारी योजनांसाठी तुमचा मार्गदर्शक.\n"
                "- तुमची परिस्थिती किंवा प्रश्न टाईप करा किंवा माईकने बोला.\n"
                "- अधिकृत PDF मधील माहिती मी थेट संदर्भासह देतो आणि पुढची पावले सांगतो.\n\n"
                "तुम्ही कोणती योजना शोधत आहात किंवा तुमची काय अडचण आहे?"
            )
        if lang_code == "hi":
            return (
                "मैं **सरकारसहायक** हूँ — सरकारी योजनाओं के लिए आपका सहायक।\n"
                "- अपना सवाल या समस्या लिखें या माइक से बोलें।\n"
                "- आधिकारिक PDF से मिलने वाली जानकारी मैं स्रोत सहित देता हूँ और अगले कदम बताता हूँ।\n\n"
                "बताइए, आप किस योजना या मदद के बारे में जानना चाहते हैं?"
            )
        return (
            "I'm **SarkarSahayak**, your government scheme assistant.\n"
            "- Type or tap the **mic** to describe your situation or ask a question in English, हिंदी, or मराठी.\n"
            "- When an official PDF matches, I share verified facts with exact document & page references.\n"
            "- For anything else, I give clear general guidance and point you to the right official portal or office.\n\n"
            "What can I help you with today?"
        )

    return None


_SCHEME_ALIASES: dict[str, tuple[str, ...]] = {
    "pmay": ("pmay", "awas", "pradhan mantri awas", "housing for all"),
    "pmegp": ("pmegp", "employment generation programme"),
    "mudra": ("mudra", "pmmy"),
    "pmfby": ("pmfby", "fasal bima", "crop insurance"),
    "ppf": ("ppf", "public provident fund"),
    "sukanya": ("sukanya", "ssy"),
    "apy": ("atal pension", "apy"),
    "pmmvy": ("pmmvy", "matru vandana"),
    "pmkvy": ("pmkvy", "kaushal vikas"),
    "vishwakarma": ("vishwakarma",),
    "pm_kisan": ("pm-kisan", "pm kisan", "pmkisan", "kisan samman"),
    "pm_jay": ("pm-jay", "pmjay", "ayushman", "ab-nhpm", "jan arogya"),
    "pm_surya_ghar": ("surya ghar", "muft bijli", "rooftop solar"),
    "pm_svanidhi": ("svanidhi", "street vendor"),
    "pmjdy": ("pmjdy", "jan-dhan", "jan dhan", "जन-धन", "जन धन"),
    "pmjjby": ("pmjjby", "jeevan jyoti"),
    "pmsby": ("pmsby", "suraksha bima"),
    "pmuy": ("pmuy", "ujjwala", "lpg"),
    "ladki_bahin": ("ladki bahin", "लाडकी बहीण"),
    "lek_ladki": ("lek ladki", "लेक लाडकी"),
    "namo_shetkari": ("namo shetkari", "नमो शेतकरी"),
    "sanjay_gandhi": ("sanjay gandhi", "niradhar", "संजय गांधी", "निराधार", "श्रावणबाळ"),
    "mjpjay": ("mjpjay", "mahatma jyotirao phule", "महात्मा जोतीराव फुले", "महात्मा ज्योतिराव फुले"),
}

_CORRECTION_RE = re.compile(
    r"\b(no\s+no|wrong|incorrect|not\s+that|i\s+meant|i\s+asked\s+(about|for)|that'?s\s+not|stop\s+talking\s+about)\b|"
    r"(गलत|नहीं\s+नहीं|वो\s+नहीं|नाही\s+नाही|चुकीचे|ते\s+नाही)",
    flags=re.IGNORECASE,
)

_PRONOUN_FOLLOWUP_RE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|same)\b",
    flags=re.IGNORECASE,
)

_FOLLOWUP_INTENT_RE = re.compile(
    r"\b(benefits?|eligib\w*|documents?|apply|process|subsidy|loan|amount|limit|criteria|features?|details?|who\s+can)\b|"
    r"(लाभ|फायदे|पात्रता|कागदपत्रे|दस्तावेज|अर्ज|आवेदन)",
    flags=re.IGNORECASE,
)


def detect_mentioned_schemes(text: str) -> list[str]:
    """Return canonical scheme keys explicitly mentioned in text."""
    low = (text or "").lower()
    found: list[str] = []
    for key, aliases in _SCHEME_ALIASES.items():
        if any(a in low for a in aliases):
            found.append(key)
    return found


def is_scheme_mismatch(query: str, retrieved: list[dict[str, Any]]) -> bool:
    """Return True if the query names specific scheme(s) absent from all retrieved chunks."""
    wanted = detect_mentioned_schemes(query)
    if not wanted or not retrieved:
        return False
    haystack = " ".join(
        f"{item.get('file', '')} {item.get('text', '')}".lower()
        for item in retrieved
    )
    for key in wanted:
        aliases = _SCHEME_ALIASES[key]
        if any(a in haystack for a in aliases):
            return False
    return True


_DISCOVERY_RE = re.compile(
    r"\b(which\s+(gov\w*\s+)?schemes?|what\s+schemes?|all\s+schemes?|any\s+scheme|suggest\s+(a\s+)?scheme|"
    r"i\s+(want|need)\s+to\s+(build|start|open|buy|get|study|farm)|provide\s+facilit\w*|help\s+(me|my\s+problem))\b|"
    r"(कौन\s*सी\s*योजना|कोणती\s*योजना|कोणत्या\s*योजना)",
    flags=re.IGNORECASE,
)


def is_discovery_query(text: str) -> bool:
    """Return True when the user is asking which scheme(s) can help with a goal or problem."""
    if detect_mentioned_schemes(text):
        return False
    return bool(_DISCOVERY_RE.search(text or ""))
def is_correction(text: str) -> bool:
    """Return True when the user is correcting the assistant's previous wrong reply."""
    return bool(_CORRECTION_RE.search(text or ""))


def build_retrieval_query(
    prompt: str,
    prior_history: list[dict[str, Any]] | None = None,
    *,
    short_word_limit: int = 10,
) -> str:
    """Enrich short or pronoun/topic follow-up questions with the active scheme/topic from prior turns."""
    cleaned = (prompt or "").strip()
    if not prior_history or not cleaned:
        return cleaned

    # If the user explicitly names a scheme (e.g. "no no tell me pmay benefits"), search for that directly!
    if detect_mentioned_schemes(cleaned):
        return cleaned

    words = cleaned.split()
    needs_context = (
        len(words) <= short_word_limit
        or bool(_PRONOUN_FOLLOWUP_RE.search(cleaned))
        or bool(_FOLLOWUP_INTENT_RE.search(cleaned))
    )
    if not needs_context:
        return cleaned

    # Prefer scheme(s) from the most recent assistant reply (sources first, then mentioned scheme names).
    for item in reversed(prior_history):
        if item.get("role") == "assistant":
            source_files = " ".join(str(s.get("file", "")) for s in (item.get("sources") or []))
            source_schemes = detect_mentioned_schemes(source_files)
            asst_schemes = detect_mentioned_schemes(item.get("content") or "")
            ordered_schemes: list[str] = []
            for key in source_schemes + asst_schemes:
                if key not in ordered_schemes:
                    ordered_schemes.append(key)
            if ordered_schemes:
                anchors = " ".join(_SCHEME_ALIASES[k][0].upper() for k in ordered_schemes[:3])
                return f"{anchors} {cleaned}"[:240]
            break

    # Otherwise look back for the most recent substantive user message (skip greetings).
    for item in reversed(prior_history):
        if item.get("role") != "user":
            continue
        prev = (item.get("content") or "").strip()
        if not prev or match_quick_reply(prev) is not None:
            continue
        if prev.lower() == cleaned.lower():
            continue
        return f"{prev} {cleaned}"[:240]
    return cleaned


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


def tokenize_for_bm25(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Unicode-aware tokenizer keeping English words/numbers and full Devanagari words intact."""
    normalized = unicodedata.normalize("NFC", text or "").lower()
    tokens = _BM25_TOKEN_RE.findall(normalized)
    if not remove_stopwords:
        return tokens
    filtered = [t for t in tokens if t not in _BM25_STOPWORDS and len(t) > 1]
    return filtered if filtered else tokens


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


def build_chat_messages(
    system_prompt: str,
    user_prompt: str,
    conversation_history: list[dict[str, str]] | None = None,
    *,
    max_history_messages: int = 2,
    max_history_chars: int = 180,
) -> list[dict[str, str]]:
    """Build Ollama /api/chat messages array including trimmed recent conversation turns."""
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if conversation_history:
        for item in conversation_history[-max_history_messages:]:
            role = item.get("role")
            content = (item.get("content") or "").strip()
            if role not in ("user", "assistant") or not content:
                continue
            if len(content) > max_history_chars:
                content = content[:max_history_chars].rstrip() + "..."
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def build_prompt(
    question: str,
    retrieved: list[dict[str, Any]],
    lang: str,
    *,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    conversational: bool = False,
    has_relevant_docs: bool = True,
    covered_schemes: list[str] | None = None,
    tone: str | None = None,
    is_followup: bool = False,
) -> tuple[str, str]:
    """Construct prompts for either strict evaluation RAG or natural, tone-aware chat mode."""
    lang_name = LANGUAGE_NAMES.get(lang, "English")
    idk_phrase = IDK_MESSAGES.get(lang, IDK_MESSAGES["en"])
    active_tone = tone or detect_tone(question)
    correcting = is_correction(question)

    context_blocks = []
    for item in retrieved:
        text = " ".join(item["text"].split())
        if max_chunk_chars > 0 and len(text) > max_chunk_chars:
            text = text[:max_chunk_chars].rstrip() + "..."
        context_blocks.append(f"[{item['file']}, p. {item['page']}] {text}")
    context_text = "\n\n".join(context_blocks)

    if conversational:
        if lang == "mr":
            lang_instruction = (
                "Reply ONLY in warm, natural, conversational Marathi (Devanagari script). "
                "Do NOT mix Hindi words."
            )
        elif lang == "hi":
            lang_instruction = (
                "Reply ONLY in warm, natural, conversational Hindi (Devanagari script). "
                "Do NOT mix Marathi words."
            )
        else:
            lang_instruction = (
                f"Reply strictly in clear, warm, natural {lang_name} that any citizen can easily follow."
            )

        if correcting:
            tone_rule = (
                "1. The user is correcting a previous misunderstanding: briefly and politely apologize for the mix-up in ONE short line "
                "(e.g., 'Sorry about that mix-up!'), then immediately give the exact answer to what they actually asked."
            )
        elif active_tone == "distress":
            tone_rule = (
                "1. The user is facing hardship: open with 1 sincere, caring sentence of empathy before giving clear help. Never sound robotic."
            )
        elif is_followup:
            tone_rule = (
                "1. Continue the conversation naturally WITHOUT saying 'Hello!' or restarting. Go straight into the answer."
            )
        else:
            tone_rule = (
                "1. Open directly and warmly with the actual answer (do NOT apologize or say 'sorry you are facing challenges' for a normal question)."
            )

        schemes_hint = ""
        if covered_schemes:
            schemes_hint = "Official PDFs available here: " + ", ".join(covered_schemes[:12]) + ".\n"

        discovery = is_discovery_query(question)
        if discovery:
            format_block = (
                "FORMAT (the user is asking which schemes help with their goal/problem):\n"
                "**Matching Government Schemes:**\n"
                "- ONLY list official Indian Central/State schemes that are directly relevant to the user's specific goal/problem (never include unrelated schemes just because they are in the PDF list). Each bullet: **Scheme Name** — 1 short accurate line on the facility/support it provides.\n"
                "**Next steps:**\n"
                "1. Advise the user directly to check their eligibility on myscheme.gov.in or at a local CSC/office (do not say 'Mention').\n"
            )
        else:
            format_block = (
                "FORMAT (use simple, everyday language; skip a section only if it truly does not apply):\n"
                "**Scheme:** 1 short line explaining the scheme.\n"
                "**Key benefits:**\n- Short, clear bullet points.\n"
                "**Process (step by step):**\n1. Simple, clear action steps.\n"
            )

        focus_rule = (
            "7. Stay strictly on the same scheme(s) already discussed in the conversation; do NOT switch to or suggest a different unrelated scheme unless the user explicitly asks for another one.\n"
            if is_followup
            else "7. Only suggest schemes directly related to the user's question; never mention unrelated schemes.\n"
        )

        if has_relevant_docs and context_text:
            system_prompt = (
                "You are SarkarSahayak, a helpful, trustworthy Indian government scheme guide.\n"
                f"{format_block}"
                "RULES:\n"
                f"{tone_rule}\n"
                "2. Keep every point short, simple, and easy to understand (about 120-200 words total).\n"
                "3. Rely strictly on facts in the Official Excerpts for scheme rules, amounts, and documents. Cite the exact header [file, p. page]. Never guess or invent numbers, dates, or citations.\n"
                "4. If a requested detail is missing from the Excerpts, state that clearly instead of guessing.\n"
                "5. End with 1 brief follow-up question (e.g., asking which scheme from the list they want full eligibility & steps for).\n"
                f"6. {lang_instruction}\n"
                f"{focus_rule}"
            )
            user_prompt = (
                f"Official Excerpts:\n{context_text}\n\n"
                f"User question: {question}\n"
                f"Answer accurately and simply in {lang_name} using the format above and cite [file, p. page]:"
            )
        else:
            system_prompt = (
                "You are SarkarSahayak, a helpful, trustworthy Indian government scheme assistant.\n"
                f"{schemes_hint}"
                f"{format_block}"
                "RULES:\n"
                f"{tone_rule}\n"
                "2. Keep every bullet short, accurate, and easy to understand (about 120-200 words total).\n"
                "3. Only list real, established Indian government schemes you are certain about. Never fabricate [file, p. page] citations, unverified Rupee amounts, interest rates, or deadlines.\n"
                "4. Briefly note that this is general guidance (not matched to our uploaded PDFs) and point to myscheme.gov.in or a local CSC/bank/office for exact current rules.\n"
                "5. End with 1 brief follow-up question asking which scheme they want step-by-step details for.\n"
                f"6. {lang_instruction}\n"
                f"{focus_rule}"
            )
            user_prompt = (
                f"User question: {question}\n"
                f"Give an accurate, simple answer in {lang_name} using the format above:"
            )
        return system_prompt, user_prompt

    # Strict mode for CLI / eval.py reproducibility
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
    min_score: float = DEFAULT_MIN_DENSE_SCORE,
    min_rerank_score: float = 0.25,
) -> bool:
    """Return True if the top retrieved chunk falls below the mode's confidence threshold."""
    if mode == "hybrid_rerank" and "rerank_score" in top:
        return top["rerank_score"] < min_rerank_score
    if mode == "dense":
        return top["score"] < min_score
    if mode == "hybrid":
        dense = float(top.get("dense_score", 0.0))
        bm25 = float(top.get("bm25_score", 0.0))
        # Calibrated for bge-m3: generic noise scores ~0.40-0.51; real matches score >=0.56 or combine strong BM25.
        if dense >= min_score:
            return False
        if bm25 >= 6.0 and dense >= 0.48:
            return False
        return True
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
    temperature: float = 0.0,
    conversation_history: list[dict[str, str]] | None = None,
) -> Iterator[str]:
    """Stream tokens from Ollama /api/chat for lower perceived latency."""
    url = f"{ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": True,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "repeat_penalty": DEFAULT_REPEAT_PENALTY,
        },
        "messages": build_chat_messages(
            system_prompt,
            user_prompt,
            conversation_history=conversation_history,
        ),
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
        resp.encoding = "utf-8"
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


def generate_gemini_stream(
    system_prompt: str,
    user_prompt: str,
    *,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 60,
    max_tokens: int = 512,
    temperature: float = 0.0,
    conversation_history: list[dict[str, str]] | None = None,
) -> Iterator[str]:
    """Stream grounded responses from Google Gemini REST API (SSE) with no extra SDK."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
    contents: list[dict[str, Any]] = []
    if conversation_history:
        for item in conversation_history[-4:]:
            role = item.get("role")
            text = (item.get("content") or "").strip()
            if role not in ("user", "assistant") or not text:
                continue
            contents.append(
                {
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": text[:400]}],
                }
            )
    contents.append({"role": "user", "parts": [{"text": user_prompt}]})

    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    models_to_try = [model]
    for fallback_model in ("gemini-flash-lite-latest", "gemini-3-flash-preview"):
        if fallback_model not in models_to_try:
            models_to_try.append(fallback_model)

    resp = None
    last_status = None
    for candidate_model in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{candidate_model}:streamGenerateContent?alt=sse"
        try:
            r = requests.post(url, headers=headers, json=payload, stream=True, timeout=timeout)
        except requests.RequestException as exc:
            raise RuntimeError("Could not reach the Gemini API. Please check your internet connection.") from exc
        if r.status_code == 200:
            resp = r
            break
        last_status = r.status_code
        r.close()
        if last_status not in (404, 429, 503):
            break

    if resp is None:
        raise RuntimeError(
            f"Gemini API returned HTTP {last_status}. Check GEMINI_API_KEY, model '{model}', and quota."
        )

    try:
        resp.encoding = "utf-8"
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            for cand in evt.get("candidates") or []:
                for part in (cand.get("content") or {}).get("parts") or []:
                    if part.get("thought"):
                        continue
                    text = part.get("text")
                    if text:
                        yield text
    finally:
        resp.close()


def generate_anthropic_stream(
    system_prompt: str,
    user_prompt: str,
    *,
    api_key: str,
    model: str = DEFAULT_ANTHROPIC_MODEL,
    timeout: int = 60,
    max_tokens: int = 512,
    temperature: float = 0.0,
    conversation_history: list[dict[str, str]] | None = None,
) -> Iterator[str]:
    """Stream grounded responses from Anthropic Messages REST API (SSE) with no extra SDK."""
    url = "https://api.anthropic.com/v1/messages"
    messages = build_chat_messages(
        system_prompt,
        user_prompt,
        conversation_history=conversation_history,
        max_history_messages=4,
        max_history_chars=400,
    )
    # Anthropic takes system prompt as a top-level field, not inside messages.
    chat_messages = [m for m in messages if m["role"] in ("user", "assistant")]
    payload: dict[str, Any] = {
        "model": model,
        "system": system_prompt,
        "messages": chat_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError("Could not reach the Anthropic API. Please check your internet connection.") from exc

    if resp.status_code != 200:
        status = resp.status_code
        resp.close()
        raise RuntimeError(
            f"Anthropic API returned HTTP {status}. Check ANTHROPIC_API_KEY, model '{model}', and credits."
        )

    try:
        resp.encoding = "utf-8"
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if evt.get("type") == "content_block_delta":
                delta = evt.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    yield delta["text"]
    finally:
        resp.close()


def generate_llm_stream(
    system_prompt: str,
    user_prompt: str,
    *,
    provider: str = "ollama",
    api_key: str = "",
    model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    num_predict: int = DEFAULT_NUM_PREDICT,
    temperature: float = 0.0,
    conversation_history: list[dict[str, str]] | None = None,
) -> Iterator[str]:
    """Dispatch streaming generation to Gemini, Anthropic, or local Ollama."""
    if provider == "gemini" and api_key:
        yield from generate_gemini_stream(
            system_prompt,
            user_prompt,
            api_key=api_key,
            model=model or DEFAULT_GEMINI_MODEL,
            max_tokens=max(num_predict, 700),
            temperature=temperature,
            conversation_history=conversation_history,
        )
        return
    if provider == "anthropic" and api_key:
        yield from generate_anthropic_stream(
            system_prompt,
            user_prompt,
            api_key=api_key,
            model=model or DEFAULT_ANTHROPIC_MODEL,
            max_tokens=max(num_predict, 700),
            temperature=temperature,
            conversation_history=conversation_history,
        )
        return
    yield from generate_ollama_stream(
        system_prompt,
        user_prompt,
        model=model or DEFAULT_LLM_MODEL,
        ollama_url=ollama_url,
        num_predict=num_predict,
        temperature=temperature,
        conversation_history=conversation_history,
    )


def warm_models(
    embed_model: str = DEFAULT_EMBED_MODEL,
    llm_model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    num_ctx: int = DEFAULT_NUM_CTX,
) -> None:
    """Keep Ollama embedding and chat models loaded with matching num_ctx so first queries are fast."""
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
                "options": {"num_ctx": num_ctx},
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
    temperature: float = 0.0,
    conversation_history: list[dict[str, str]] | None = None,
) -> str:
    """Call Ollama /api/chat for grounded or conversational answers."""
    url = f"{ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "repeat_penalty": DEFAULT_REPEAT_PENALTY,
        },
        "messages": build_chat_messages(
            system_prompt,
            user_prompt,
            conversation_history=conversation_history,
        ),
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
