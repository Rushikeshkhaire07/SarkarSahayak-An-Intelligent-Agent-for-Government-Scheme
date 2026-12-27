# SarkarSahayak: An Intelligent Agent for Government Scheme Information Using Retrieval-Augmented Generation

A local-first RAG assistant that answers questions about government schemes in **English**, **Hindi**, and **Marathi** using **only** the PDFs placed in `data/raw/`. Built without LangChain or LlamaIndex so every step is simple, transparent, and easy to inspect.

---

## Features

- **Digital + scanned PDFs:** Uses PyMuPDF for digital text and falls back to **Tesseract OCR** (`eng+hin+mar`) for scanned or low-text pages.
- **Intact tables & metadata:** Detects tables with PyMuPDF, stores each table as one Markdown chunk (with its nearby heading), prevents duplicating table rows in prose chunks, and saves `file`, `page`, `chunk_type`, and `ocr_used` for every chunk.
- **Cross-lingual hybrid search + reranking:**
  1. **Dense search:** `bge-m3` embeddings (via Ollama) + **NumPy** cosine similarity.
  2. **Keyword search:** **rank-bm25** with a Unicode/Devanagari-aware tokenizer (keeps full Hindi/Marathi words and strips danda `।` / `॥`).
  3. **Fusion:** Reciprocal Rank Fusion (RRF).
  4. **Reranking:** **`bge-reranker-v2-m3`** (INT8 ONNX via `onnxruntime` + `tokenizers` — no PyTorch required).
- **Strict grounding:** Answers only from retrieved passages using **Ollama**, cites `[filename, p. page]`, replies in the question's language, and says `"I don't know"` (in English, Hindi, or Marathi) when the documents do not contain the answer.
- **Evaluation suite:** `eval.py` reads `eval/questions.csv` and compares `dense`, `hybrid`, and `hybrid_rerank` side-by-side.
- **Streamlit UI:** Chat interface with retrieval-mode switcher, clear `"I don't know"` state, and expandable source passages showing file, page, scores, chunk type, and OCR flag.

---


## Stack

Python · PyMuPDF · Tesseract OCR · BGE-M3 (Ollama) · NumPy · rank-bm25 · `bge-reranker-v2-m3` (INT8 ONNX) · Ollama · Streamlit

---

## Setup

### 1. Python dependencies
Using the existing virtual environment (`d:\Mistrack\venv`):
```powershell
D:\Mistrack\venv\Scripts\pip.exe install -r d:\Mistrack\gov_schemes_rag\requirements.txt
```

### 2. Tesseract OCR language packs
Tesseract (`v5.4.0`) is expected on `PATH` or at `C:\Program Files\Tesseract-OCR\tesseract.exe`.
Language files (`eng.traineddata`, `hin.traineddata`, `mar.traineddata`) are stored locally inside `tessdata/` so system folders do not need to be modified.

### 3. Ollama models
Make sure Ollama is running (`ollama serve`), with `bge-m3` and a chat model installed:
```powershell
ollama pull bge-m3
ollama pull llama3.2:latest
```
*(You can select any installed Ollama chat model in the Streamlit sidebar or via `--model`.)*

### 4. Reranker model (`bge-reranker-v2-m3` INT8 ONNX)
Stored in `models/bge-reranker-v2-m3-onnx/` (`config.json`, `tokenizer.json`, `onnx/model_int8.onnx`) from `onnx-community/bge-reranker-v2-m3-ONNX`. Using ONNX Runtime avoids requiring PyTorch on Python 3.14.

---

## Usage

### 1. Add PDFs and ingest
Copy your government scheme PDFs into `data/raw/`, then run:
```powershell
cd d:\Mistrack\gov_schemes_rag
D:\Mistrack\venv\Scripts\python.exe ingest.py
```
Useful flags: `--ocr-dpi 300` (sharper scans), `--no-ocr`, `--force-ocr`, `--no-embed`, `--chunk-size 900`, `--overlap 150`.

### 2. Ask questions from the command line
```powershell
D:\Mistrack\venv\Scripts\python.exe rag.py "Your question here"
D:\Mistrack\venv\Scripts\python.exe rag.py --mode hybrid_rerank   # interactive mode
```
Modes: `dense`, `bm25`, `hybrid`, `hybrid_rerank` (default).

### 3. Evaluate and compare pipelines
Create `eval/questions.csv` using `eval/questions.template.csv`:
```csv
id,question,language,answerable,expected_file,expected_page,expected_keywords
```
Then run:
```powershell
# Fast retrieval-only comparison (baseline vs hybrid vs hybrid + reranker)
D:\Mistrack\venv\Scripts\python.exe eval.py --mode compare --retrieval-only

# Full comparison including Ollama answers, citations, abstention, and language match
D:\Mistrack\venv\Scripts\python.exe eval.py --mode compare
```
Reports are saved as JSON and CSV in `eval/results/`.

### 4. Launch the Streamlit app
```powershell
cd d:\Mistrack\gov_schemes_rag
D:\Mistrack\venv\Scripts\streamlit.exe run app.py
```

---

## Verified Smoke Test Results (Synthetic Data Only)

Because `data/raw/` and `eval/questions.csv` have not yet been populated with real government scheme PDFs, all pipeline tests were run on **synthetic non-scheme library-notice test fixtures** stored in scratch space. **No real government scheme metrics exist yet** — run `eval.py --mode compare` after adding your PDFs and `eval/questions.csv` to record real numbers.

Synthetic 6-chunk retrieval comparison (`eval.py --mode compare --top-k 3 --candidate-k 6 --retrieval-only`):

| Mode | Hit@3 | MRR | Notes |
|---|---:|---:|---|
| `dense` (BGE-M3 + NumPy) | `1.000` | `0.917` | Table lookup ranked #2 |
| `hybrid` (Dense + BM25 + RRF) | `1.000` | `0.833` | Table #2; cross-lingual HI→EN #2 |
| `hybrid_rerank` (+ `bge-reranker-v2-m3` ONNX) | `1.000` | `1.000` | All 6 answerable questions #1; unanswerable scored `0.000` |

---

## Known Limitations

- **`llama3.2:latest` (3B) on Hindi/Marathi:** During Phase 1 and Phase 3 smoke tests, `bge-m3` retrieved the right page for Hindi and Marathi questions, but `llama3.2:latest` wrongly replied with `"I don't know"` and occasionally omitted inline `[file, p. page]` citations in English. Using a stronger multilingual Ollama model should improve generation quality.
- **OCR on Devanagari:** `tessdata_fast` handles English cleanly; on synthetic unshaped Devanagari scans, a few vowel marks (*matras*) had errors. For real scanned PDFs, try `--ocr-dpi 300` (or swap in `tessdata_best` `.traineddata` files in `tessdata/` if higher accuracy is needed).


---

## Authentication Setup (Required Sign-In)

SarkarSahayak requires authenticated sign-in via OpenID Connect (`st.login()` / `st.logout()` / `st.user`). Guest access is disabled.

### Enable Real Google / Microsoft Sign-In (`st.login`)
1. Install Streamlit's auth extra:
   ```powershell
   D:\Mistrack\venv\Scripts\pip.exe install "streamlit[auth]"
   ```
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
3. Fill in your OIDC `client_id`, `client_secret`, `server_metadata_url`, `redirect_uri`, and a strong random `cookie_secret`.
4. Never commit `.streamlit/secrets.toml`.

### Admin vs. User Flow
- **Admin (you):** Place official government scheme PDFs in `data/raw/` and run `ingest.py`.
- **Authenticated users:** Sign in and ask questions or describe problems in English, Hindi, or Marathi (typed or spoken offline via Whisper).

### Hosting Note
Ollama runs locally on your machine (`http://127.0.0.1:11434`). To share this publicly on the internet (e.g., Streamlit Community Cloud, Hugging Face Spaces, or a cloud VM), host Ollama on a reachable server or connect to a hosted OpenAI-compatible LLM endpoint.
