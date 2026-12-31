"""QLoRA fine-tuning & GGUF export script for SarkarSahayak (run on CUDA GPU / Google Colab T4).

Prerequisites (on GPU machine / Colab):
    pip install unsloth datasets trl

Usage:
    python finetune/train_qlora.py --train-file finetune/data/train.jsonl --val-file finetune/data/val.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a multilingual LLM with QLoRA for SarkarSahayak.")
    parser.add_argument("--base-model", default="unsloth/Qwen2.5-3B-Instruct-bnb-4bit")
    parser.add_argument("--train-file", type=Path, default=Path("finetune/data/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("finetune/data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("finetune/outputs/sarkarsahayak-lora"))
    parser.add_argument("--gguf-dir", type=Path, default=Path("finetune/outputs/sarkarsahayak-gguf"))
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--quantization", default="q4_k_m", help="GGUF quantization method for Ollama.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from datasets import load_dataset
        from trl import SFTConfig, SFTTrainer
        from unsloth import FastLanguageModel
    except ImportError as exc:
        raise SystemExit(
            "Missing GPU fine-tuning dependencies. Run on a CUDA GPU / Google Colab T4 after:\n"
            "  pip install unsloth datasets trl"
        ) from exc

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    data_files = {"train": str(args.train_file)}
    if args.val_file.exists():
        data_files["validation"] = str(args.val_file)
    dataset = load_dataset("json", data_files=data_files)

    def format_chat(batch: dict) -> dict:
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    dataset = dataset.map(format_chat, batched=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        args=SFTConfig(
            output_dir=str(args.output_dir),
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            logging_steps=10,
            save_strategy="epoch",
            fp16=True,
            optim="adamw_8bit",
            seed=42,
        ),
    )

    trainer.train()

    args.gguf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_gguf(
        str(args.gguf_dir),
        tokenizer,
        quantization_method=args.quantization,
    )
    print(f"Exported GGUF model to: {args.gguf_dir}")


if __name__ == "__main__":
    main()
