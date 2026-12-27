# SarkarSahayak

### An Intelligent Agent for Government Scheme Information

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![RAG](https://img.shields.io/badge/Architecture-RAG-4CAF50)](#architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**SarkarSahayak** is a local-first, multilingual Retrieval-Augmented Generation (RAG) assistant for discovering information from official government scheme documents. It answers in **English, Hindi, and Marathi**, provides page-level source citations, and abstains when the supplied documents do not support an answer.

> The application uses the PDFs placed in `data/raw/` as its knowledge source. It does not claim to provide verified information for documents that have not been added or ingested.

---

## Why SarkarSahayak

Government scheme websites and PDFs can be lengthy, technical, and difficult to navigate. SarkarSahayak turns a document collection into a transparent conversational interface with:

- Document-grounded responses
- Multilingual questions and answers
- Page-level source references
- Offline voice transcription
- Retrieval modes that can be compared
- Explicit “I don't know” behavior
- Local authentication and persistent chat history

## Key Features

### Grounded Retrieval

- Answers only from retrieved passages
- Adds citations such as `[filename.pdf, p. 7]`
- Shows retrieved passages, retrieval scores, chunk type, and OCR status
- Removes unverified citations from generated answers

### Multilingual Support

- English, Hindi, and Marathi
- Unicode-aware BM25 tokenization
- Devanagari-aware text handling
- Language-matched responses

### PDF and OCR Processing

- Digital PDF text extraction with PyMuPDF
- Scanned-page OCR fallback with Tesseract
- English, Hindi, and Marathi OCR language support
- Table detection and preservation as structured Markdown chunks
- Page, file, chunk, OCR, and retrieval metadata

### Hybrid Search and Reranking

1. Dense retrieval using BGE-M3 embeddings
2. Keyword retrieval using BM25
3. Reciprocal Rank Fusion
4. ONNX reranking with BGE-Reranker-v2-M3

The ONNX reranker avoids a PyTorch runtime dependency and is intended for CPU-friendly local use.

### Streamlit Experience

- Retrieval mode and Ollama model selection
- Light and dark themes
- Starter prompts
- Source inspection
- Persistent conversations
- Local account registration or OpenID Connect sign-in
- Offline voice input through faster-whisper

---

## Architecture

```mermaid
flowchart LR
    PDFs[Official Scheme PDFs] --> IN[ingest.py]
    IN --> EX[Text or OCR Extraction]
    EX --> CH[Table-aware Chunking]
    CH --> EMB[BGE-M3 Embeddings]
    EMB --> IDX[Local Vector and Metadata Index]

    Q[English, Hindi, or Marathi Query] --> R{Retrieval Mode}
    R --> D[Dense Search]
    R --> B[BM25 Search]
    R --> H[Hybrid RRF]
    H --> RR[ONNX Reranker]
    D --> RR
    IDX --> R

    RR --> C[Context Passages]
    C --> L[Local Ollama Chat Model]
    L --> A[Grounded Answer with Citations]
    A --> UI[Streamlit Chat Interface]

    MIC[Optional Microphone Input] --> W[Local Whisper STT]
    W --> Q
```

### Technology Stack

| Area | Technology |
|---|---|
| Web interface | Streamlit |
| PDF extraction | PyMuPDF |
| OCR | Tesseract OCR |
| Dense embeddings | BGE-M3 through Ollama |
| Keyword search | rank-bm25 |
| Reranking | BGE-Reranker-v2-M3 with ONNX Runtime |
| Response generation | Ollama-compatible local chat model |
| Voice transcription | faster-whisper |
| Authentication storage | SQLite, scrypt password hashing |
| Evaluation | Python, JSON, CSV |

---

## Repository Structure

```text
.
├── app.py                  # Streamlit interface
├── auth_db.py              # Local users, sessions, and chat storage
├── rag.py                  # Retrieval and answer-generation pipeline
├── ingest.py               # PDF extraction, OCR, chunking, and indexing
├── eval.py                 # Retrieval and response evaluation
├── requirements.txt        # Python dependencies
├── LICENSE
├── data/
│   ├── raw/                # Source government scheme PDFs
│   └── index/              # Generated chunks and embeddings
├── eval/
│   └── questions.template.csv
├── models/                 # Locally downloaded models
├── tessdata/               # Tesseract language data
└── .streamlit/
    └── secrets.toml.example
```

---

## Quick Start

### 1. Prerequisites

- Windows with PowerShell
- Python 3.10 or newer
- [Ollama](https://ollama.com/)
- Tesseract OCR

### 2. Clone the Repository

```powershell
git clone https://github.com/Rushikeshkhaire07/SarkarSahayak-An-Intelligent-Agent-for-Government-Scheme.git
cd SarkarSahayak-An-Intelligent-Agent-for-Government-Scheme
```

### 3. Create a Virtual Environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install and Start Ollama

Install Ollama and start it in a terminal:

```powershell
ollama serve
```

In another terminal, pull the required models:

```powershell
ollama pull bge-m3
ollama pull llama3.2:latest
```

You can select any installed Ollama chat model from the application sidebar.

### 5. Configure Tesseract OCR

Make sure `tesseract.exe` is available on `PATH`, or use the default Windows installation path:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

English, Hindi, and Marathi language data is included in `tessdata/`.

### 6. Add Government Scheme PDFs

Place PDF files in `data/raw/`, for example:

```text
data/raw/pm-kisan-guidelines.pdf
data/raw/pm-jay-guidelines.pdf
data/raw/ladki-bahin-maharashtra.pdf
```

### 7. Build the Index

```powershell
python ingest.py
```

Useful options:

```powershell
python ingest.py --ocr-dpi 300
python ingest.py --no-ocr
python ingest.py --force-ocr
python ingest.py --no-embed
python ingest.py --chunk-size 900 --overlap 150
```

### 8. Launch the Application

```powershell
streamlit run app.py
```

Open the URL printed by Streamlit, typically:

```text
http://localhost:8501
```

---

## Command-Line Usage

Ask a single question:

```powershell
python rag.py "Who is eligible for PM-KISAN?"
```

Start an interactive session:

```powershell
python rag.py --mode hybrid_rerank
```

Available retrieval modes:

| Mode | Description |
|---|---|
| `dense` | BGE-M3 dense vector retrieval |
| `bm25` | Devanagari-aware keyword retrieval |
| `hybrid` | Dense and BM25 retrieval fused with RRF |
| `hybrid_rerank` | Hybrid retrieval followed by ONNX reranking |

---

## Authentication

The app supports:

- Local account registration and sign-in
- Persistent browser sessions
- Google or Microsoft OpenID Connect sign-in
- Local SQLite chat history
- Light and dark themes

> Guest access is not enabled.

### Configure Google or Microsoft Sign-In

The local sign-in flow works without external OIDC configuration. To enable Google or Microsoft sign-in:

1. Install the Streamlit authentication extra:

   ```powershell
   pip install "streamlit[auth]"
   ```

2. Copy the example configuration:

   ```powershell
   Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
   ```

3. Add your provider's `client_id`, `client_secret`, `server_metadata_url`, `redirect_uri`, and a strong `cookie_secret`.
4. Keep `.streamlit/secrets.toml` out of Git.

An example configuration is available at [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example).

---

## Evaluation

Create an evaluation file from the template:

```powershell
Copy-Item eval\questions.template.csv eval\questions.csv
```

Run a retrieval-only comparison:

```powershell
python eval.py --mode compare --retrieval-only
```

Run the complete comparison, including Ollama answers, citations, abstention, and language matching:

```powershell
python eval.py --mode compare
```

Reports are written to `eval/results/` as JSON and CSV.

### Synthetic Smoke Test

An initial retrieval test used synthetic library-notice documents rather than real government scheme PDFs:

| Mode | Hit@3 | MRR |
|---|---:|---:|
| Dense | `1.000` | `0.917` |
| Hybrid | `1.000` | `0.833` |
| Hybrid + reranking | `1.000` | `1.000` |

These numbers are **not a real-world performance benchmark**. They should be replaced by evaluation results from the official PDFs and questions you intend to support.

---

## Privacy and Deployment

SarkarSahayak is designed for local-first use:

- PDFs and generated indexes are stored locally
- Local accounts and chats are stored in SQLite
- Ollama runs on the local machine
- Whisper voice transcription can run locally
- Secrets are excluded through `.gitignore`

For a publicly hosted deployment, Ollama or a hosted OpenAI-compatible endpoint must be reachable from the Streamlit server. Keep API keys and authentication secrets in the hosting platform's secret manager, never in source code or the repository.

---

## Known Limitations

- Response quality depends on the PDF text and the selected Ollama chat model.
- OCR accuracy varies for low-quality scanned Devanagari documents.
- The application retrieves from the current local index; it does not browse the internet.
- Local and remote models may have different citation and language behavior.
- Government policy information may change after a PDF is ingested.

---

## Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a focused feature branch.
3. Make your changes and add or update evaluation cases where relevant.
4. Run the smallest applicable smoke tests.
5. Open a pull request describing the behavior change.

Please do not commit PDFs containing restricted or private information, authentication secrets, local databases, model weights, or generated evaluation results.

---

## License

This project is licensed under the [MIT License](LICENSE).
