# Fine-Tuning SarkarSahayak (QLoRA -> GGUF -> Ollama)

This folder contains the dataset generator, QLoRA training script, and Ollama `Modelfile` to fine-tune a small local multilingual model (such as `Qwen2.5-3B-Instruct`) on your indexed government scheme passages for reliable **English / Hindi / Marathi** answers, `[filename, p. page]` citations, and `"I don't know"` abstention.

## 1. Generate the training dataset (runs locally on CPU)
From `gov_schemes_rag/`:
```powershell
.\.venv\Scripts\python.exe finetune/prepare_dataset.py
```
This creates `finetune/data/train.jsonl` and `finetune/data/val.jsonl` from `data/index/chunks.json`.

## 2. Run QLoRA fine-tuning (requires a CUDA GPU, e.g. free Google Colab T4)
Upload `finetune/train_qlora.py` and `finetune/data/` to Google Colab (with T4 GPU enabled) and run:
```bash
pip install unsloth datasets trl
python train_qlora.py --train-file data/train.jsonl --val-file data/val.jsonl
```
This trains the 4-bit QLoRA adapter and exports a quantized `Q4_K_M` GGUF file in `finetune/outputs/sarkarsahayak-gguf/`.

## 3. Load the fine-tuned model into Ollama
Download the exported `.gguf` file into `finetune/outputs/sarkarsahayak-gguf/`, then run:
```powershell
cd "d:\Goverment Scheme RAG\gov_schemes_rag"
ollama create sarkarsahayak -f finetune/Modelfile
```
Then run SarkarSahayak with the fine-tuned model:
```powershell
$env:OLLAMA_LLM_MODEL = "sarkarsahayak"
.\.venv\Scripts\streamlit.exe run app.py
```
