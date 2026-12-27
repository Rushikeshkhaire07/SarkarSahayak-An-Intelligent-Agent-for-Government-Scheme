"""Phase 4 evaluation script: reads eval/questions.csv and compares dense, BM25, hybrid, and reranker."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

import rag


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS_CSV = PROJECT_DIR / "eval" / "questions.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "eval" / "results"
DEFAULT_INDEX_DIR = PROJECT_DIR / "data" / "index"
COMPARE_MODES = ("dense", "hybrid", "hybrid_rerank")


def ensure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def _pick_col(row: dict[str, str], *names: str) -> str:
    lower_map = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
    for name in names:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return ""


def _parse_bool(value: str, default: bool = True) -> bool:
    s = value.strip().lower()
    if not s:
        return default
    if s in {"true", "yes", "y", "1"}:
        return True
    if s in {"false", "no", "n", "0"}:
        return False
    return default


def _parse_pages(value: str) -> set[int]:
    pages: set[int] = set()
    for part in re.split(r"[;,|\s]+", value.strip()):
        if part.isdigit():
            pages.add(int(part))
    return pages


def _parse_keywords(value: str) -> list[str]:
    if not value.strip():
        return []
    parts = re.split(r"[;|]", value)
    return [p.strip() for p in parts if p.strip()]


def load_questions(csv_path: Path) -> list[dict[str, Any]]:
    """Load evaluation questions from CSV (utf-8-sig handles Excel BOM safely)."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {csv_path}\n"
            "Create eval/questions.csv (see eval/questions.template.csv for the format)."
        )

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file is empty or missing headers: {csv_path}")

        for idx, raw_row in enumerate(reader, start=1):
            question = _pick_col(raw_row, "question", "query")
            if not question or question.startswith("#"):
                continue

            raw_lang = _pick_col(raw_row, "language", "lang").lower()
            if raw_lang in {"english", "en"}:
                lang = "en"
            elif raw_lang in {"hindi", "hi"}:
                lang = "hi"
            elif raw_lang in {"marathi", "mr"}:
                lang = "mr"
            else:
                lang = rag.detect_language(question)

            expected_file = _pick_col(raw_row, "expected_file", "file", "source_file")
            expected_pages = _parse_pages(_pick_col(raw_row, "expected_page", "page", "source_page"))
            raw_ans = _pick_col(raw_row, "answerable", "is_answerable")
            answerable = _parse_bool(raw_ans, default=True)
            keywords = _parse_keywords(_pick_col(raw_row, "expected_keywords", "keywords", "expected_answer"))

            rows.append(
                {
                    "id": _pick_col(raw_row, "id") or f"q{idx}",
                    "question": question,
                    "language": lang,
                    "answerable": answerable,
                    "expected_file": expected_file,
                    "expected_pages": sorted(expected_pages),
                    "expected_keywords": keywords,
                }
            )

    if not rows:
        raise ValueError(f"No valid questions found in {csv_path}.")
    return rows


def _chunk_matches(chunk: dict[str, Any], expected_file: str, expected_pages: list[int]) -> bool:
    if expected_file:
        if chunk["file"].strip().lower() != expected_file.strip().lower():
            return False
    if expected_pages:
        if int(chunk["page"]) not in expected_pages:
            return False
    return bool(expected_file or expected_pages)


def _extract_citations(answer: str) -> list[tuple[str, int]]:
    """Extract inline citations formatted like [filename.pdf, p. 2]."""
    matches = re.findall(r"\[([^,\[\]]+?),\s*p\.?\s*(\d+)\]", answer, flags=re.IGNORECASE)
    return [(fname.strip(), int(page)) for fname, page in matches]


def evaluate_item(
    item: dict[str, Any],
    *,
    embeddings: Any,
    chunks: list[dict[str, Any]],
    bm25_index: Any,
    reranker: Any,
    top_k: int,
    candidate_k: int,
    min_score: float,
    min_rerank_score: float,
    embed_model: str,
    llm_model: str,
    ollama_url: str,
    mode: str,
    retrieval_only: bool,
) -> dict[str, Any]:
    """Run retrieval (and optionally answer generation) for one evaluation item."""
    retrieved = rag.retrieve(
        item["question"],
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

    has_target = item["answerable"] and bool(item["expected_file"] or item["expected_pages"])
    hit_at_k: bool | None = None
    reciprocal_rank: float | None = None
    first_match_rank: int | None = None

    if has_target:
        hit_at_k = False
        reciprocal_rank = 0.0
        for rank, src in enumerate(retrieved, start=1):
            if _chunk_matches(src, item["expected_file"], item["expected_pages"]):
                hit_at_k = True
                reciprocal_rank = 1.0 / rank
                first_match_rank = rank
                break

    record: dict[str, Any] = {
        "id": item["id"],
        "language": item["language"],
        "answerable": item["answerable"],
        "question": item["question"],
        "expected_file": item["expected_file"],
        "expected_pages": item["expected_pages"],
        "top_score": round(float(retrieved[0]["score"]), 4) if retrieved else 0.0,
        "top_source": f"{retrieved[0]['file']}, p. {retrieved[0]['page']}" if retrieved else "",
        "hit_at_k": hit_at_k,
        "first_match_rank": first_match_rank,
        "mrr": round(reciprocal_rank, 4) if reciprocal_rank is not None else None,
        "retrieved": [
            {
                "file": s["file"],
                "page": s["page"],
                "score": round(float(s["score"]), 4),
                "chunk_type": s.get("chunk_type", "text"),
                "ocr_used": bool(s.get("ocr_used", False)),
            }
            for s in retrieved
        ],
    }

    if retrieval_only:
        return record

    result = rag.answer_question(
        item["question"],
        embeddings,
        chunks,
        mode=mode,
        top_k=top_k,
        candidate_k=candidate_k,
        min_score=min_score,
        min_rerank_score=min_rerank_score,
        bm25_index=bm25_index,
        reranker=reranker,
        embed_model=embed_model,
        llm_model=llm_model,
        ollama_url=ollama_url,
        retrieved=retrieved,
    )
    answer = result["answer"]
    abstained = bool(result["abstained"])
    citations = _extract_citations(answer)
    retrieved_pairs = {(s["file"].strip().lower(), int(s["page"])) for s in retrieved}

    has_citation = len(citations) > 0
    citation_valid = (
        all((f.lower(), p) in retrieved_pairs for f, p in citations)
        if has_citation
        else None
    )

    reply_lang = rag.detect_language(answer)
    lang_match = (reply_lang == item["language"]) if answer.strip() else False

    keyword_hit: float | None = None
    if item["expected_keywords"] and item["answerable"]:
        if abstained:
            keyword_hit = 0.0
        else:
            ans_lower = answer.lower()
            found = sum(1 for kw in item["expected_keywords"] if kw.lower() in ans_lower)
            keyword_hit = round(found / len(item["expected_keywords"]), 4)

    record.update(
        {
            "answer": answer,
            "abstained": abstained,
            "abstain_reason": result.get("abstain_reason"),
            "abstain_correct": (abstained == (not item["answerable"])),
            "reply_language": reply_lang,
            "language_match": lang_match,
            "citations": [f"[{f}, p. {p}]" for f, p in citations],
            "has_citation": has_citation if not abstained else None,
            "citation_valid": citation_valid if not abstained else None,
            "keyword_hit_rate": keyword_hit,
        }
    )
    return record


def _avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize_records(records: list[dict[str, Any]], retrieval_only: bool) -> dict[str, Any]:
    """Compute overall metrics for a slice of evaluation records."""
    hits = [1.0 if r["hit_at_k"] else 0.0 for r in records if r["hit_at_k"] is not None]
    mrrs = [float(r["mrr"]) for r in records if r["mrr"] is not None]

    summary: dict[str, Any] = {
        "total_questions": len(records),
        "retrieval_evaluated": len(hits),
        "hit_at_k": _avg(hits),
        "mrr": _avg(mrrs),
    }

    if retrieval_only:
        return summary

    unans = [r for r in records if not r["answerable"]]
    ans = [r for r in records if r["answerable"]]
    non_abstained_ans = [r for r in ans if not r.get("abstained")]
    cited = [r for r in non_abstained_ans if r.get("has_citation")]
    kw_vals = [float(r["keyword_hit_rate"]) for r in ans if r.get("keyword_hit_rate") is not None]

    summary.update(
        {
            "answerable_count": len(ans),
            "unanswerable_count": len(unans),
            "false_abstention_rate": _avg([1.0 if r["abstained"] else 0.0 for r in ans]),
            "unanswerable_abstain_accuracy": _avg([1.0 if r["abstained"] else 0.0 for r in unans]),
            "citation_rate": _avg([1.0 if r["has_citation"] else 0.0 for r in non_abstained_ans]),
            "citation_valid_rate": _avg([1.0 if r["citation_valid"] else 0.0 for r in cited]),
            "language_match_rate": _avg([1.0 if r["language_match"] else 0.0 for r in records]),
            "keyword_hit_rate": _avg(kw_vals),
        }
    )
    return summary


def _fmt_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def print_summary(report: dict[str, Any]) -> None:
    meta = report["meta"]
    print(
        f"\n=== Evaluation Summary | mode={meta['mode']} | top_k={meta['top_k']} "
        f"| retrieval_only={meta['retrieval_only']} ==="
    )
    ov = report["overall"]
    print(
        f"Overall ({ov['total_questions']} Qs, {ov['retrieval_evaluated']} w/ target): "
        f"Hit@{meta['top_k']}={_fmt_metric(ov['hit_at_k'])} | MRR={_fmt_metric(ov['mrr'])}"
    )
    if not meta["retrieval_only"]:
        print(
            f"  Answers: false_abstain={_fmt_metric(ov['false_abstention_rate'])} | "
            f"unans_abstain_acc={_fmt_metric(ov['unanswerable_abstain_accuracy'])} | "
            f"cite_rate={_fmt_metric(ov['citation_rate'])} | "
            f"cite_valid={_fmt_metric(ov['citation_valid_rate'])} | "
            f"lang_match={_fmt_metric(ov['language_match_rate'])} | "
            f"kw_hit={_fmt_metric(ov['keyword_hit_rate'])}"
        )

    print("\nBy language:")
    for lang, stats in sorted(report["by_language"].items()):
        line = (
            f"  {lang} ({stats['total_questions']} Qs): "
            f"Hit@{meta['top_k']}={_fmt_metric(stats['hit_at_k'])} | MRR={_fmt_metric(stats['mrr'])}"
        )
        if not meta["retrieval_only"]:
            line += (
                f" | false_abstain={_fmt_metric(stats['false_abstention_rate'])}"
                f" | unans_acc={_fmt_metric(stats['unanswerable_abstain_accuracy'])}"
                f" | lang_match={_fmt_metric(stats['language_match_rate'])}"
            )
        print(line)


def save_report(report: dict[str, Any], output_dir: Path, mode: str, retrieval_only: bool) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{mode}_retrieval" if retrieval_only else mode
    json_path = output_dir / f"results_{suffix}.json"
    csv_path = output_dir / f"results_{suffix}.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    fieldnames = [
        "id",
        "language",
        "answerable",
        "question",
        "expected_file",
        "expected_pages",
        "top_score",
        "top_source",
        "hit_at_k",
        "first_match_rank",
        "mrr",
    ]
    if not retrieval_only:
        fieldnames.extend(
            [
                "abstained",
                "abstain_correct",
                "language_match",
                "has_citation",
                "citation_valid",
                "keyword_hit_rate",
                "citations",
                "answer",
            ]
        )

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in report["items"]:
            row = {k: r.get(k, "") for k in fieldnames}
            if isinstance(row.get("expected_pages"), list):
                row["expected_pages"] = ";".join(str(p) for p in row["expected_pages"])
            if isinstance(row.get("citations"), list):
                row["citations"] = "; ".join(row["citations"])
            writer.writerow(row)

    return json_path, csv_path


def run_single_mode(
    mode: str,
    items: list[dict[str, Any]],
    *,
    embeddings: Any,
    chunks: list[dict[str, Any]],
    bm25_index: Any,
    reranker: Any,
    embed_model: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    print(
        f"\nEvaluating {len(items)} question(s) "
        f"(mode={mode}, top_k={args.top_k}, retrieval_only={args.retrieval_only})..."
    )

    records: list[dict[str, Any]] = []
    for item in items:
        rec = evaluate_item(
            item,
            embeddings=embeddings,
            chunks=chunks,
            bm25_index=bm25_index,
            reranker=reranker,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            min_score=args.min_score,
            min_rerank_score=args.min_rerank_score,
            embed_model=embed_model,
            llm_model=args.model,
            ollama_url=args.ollama_url,
            mode=mode,
            retrieval_only=args.retrieval_only,
        )
        records.append(rec)
        status = "HIT" if rec["hit_at_k"] else ("MISS" if rec["hit_at_k"] is False else "UNANS")
        rank_info = f"r={rec['first_match_rank']}" if rec["first_match_rank"] else "r=-"
        print(
            f"  [{rec['id']}] {rec['language']} | {status} ({rank_info}) | "
            f"top_score={rec['top_score']:.3f} | {rec['question'][:50]}"
        )

    by_lang: dict[str, Any] = {}
    for lang in sorted({r["language"] for r in records}):
        subset = [r for r in records if r["language"] == lang]
        by_lang[lang] = summarize_records(subset, retrieval_only=args.retrieval_only)

    report = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "questions_csv": str(args.questions),
            "index_dir": str(args.index_dir),
            "mode": mode,
            "top_k": args.top_k,
            "candidate_k": args.candidate_k,
            "min_score": args.min_score,
            "min_rerank_score": args.min_rerank_score,
            "embed_model": embed_model,
            "llm_model": None if args.retrieval_only else args.model,
            "retrieval_only": args.retrieval_only,
        },
        "overall": summarize_records(records, retrieval_only=args.retrieval_only),
        "by_language": by_lang,
        "items": records,
    }

    json_path, csv_path = save_report(report, args.output_dir, mode, args.retrieval_only)
    print_summary(report)
    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")
    return report


def print_and_save_comparison(reports: list[dict[str, Any]], output_dir: Path, retrieval_only: bool, top_k: int) -> None:
    print(f"\n=== Side-by-Side Comparison (top_k={top_k}, retrieval_only={retrieval_only}) ===")
    headers = ["Mode", f"Hit@{top_k}", "MRR"]
    if not retrieval_only:
        headers.extend(["FalseAbstain", "UnansAcc", "CiteRate", "LangMatch", "KwHit"])
    print(" | ".join(f"{h:<13}" for h in headers))
    print("-" * (16 * len(headers)))

    rows: list[dict[str, Any]] = []
    for rep in reports:
        m = rep["meta"]["mode"]
        ov = rep["overall"]
        vals = [m, _fmt_metric(ov["hit_at_k"]), _fmt_metric(ov["mrr"])]
        row: dict[str, Any] = {"mode": m, "hit_at_k": ov["hit_at_k"], "mrr": ov["mrr"]}
        if not retrieval_only:
            vals.extend(
                [
                    _fmt_metric(ov["false_abstention_rate"]),
                    _fmt_metric(ov["unanswerable_abstain_accuracy"]),
                    _fmt_metric(ov["citation_rate"]),
                    _fmt_metric(ov["language_match_rate"]),
                    _fmt_metric(ov["keyword_hit_rate"]),
                ]
            )
            row.update(
                {
                    "false_abstention_rate": ov["false_abstention_rate"],
                    "unanswerable_abstain_accuracy": ov["unanswerable_abstain_accuracy"],
                    "citation_rate": ov["citation_rate"],
                    "language_match_rate": ov["language_match_rate"],
                    "keyword_hit_rate": ov["keyword_hit_rate"],
                }
            )
        rows.append(row)
        print(" | ".join(f"{v:<13}" for v in vals))

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "comparison_retrieval" if retrieval_only else "comparison"
    json_path = output_dir / f"{suffix}.json"
    csv_path = output_dir / f"{suffix}.csv"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved comparison JSON: {json_path}")
    print(f"Saved comparison CSV:  {csv_path}")


def main() -> None:
    ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Evaluate and compare RAG retrieval modes using eval/questions.csv.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_CSV)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mode", type=str, default="dense", choices=[*rag.VALID_MODES, "compare"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--min-score", type=float, default=0.30)
    parser.add_argument("--min-rerank-score", type=float, default=0.10)
    parser.add_argument("--reranker-dir", type=Path, default=rag.DEFAULT_RERANKER_DIR)
    parser.add_argument("--embed-model", type=str, default=None)
    parser.add_argument("--model", type=str, default=rag.DEFAULT_LLM_MODEL)
    parser.add_argument("--ollama-url", type=str, default=rag.DEFAULT_OLLAMA_URL)
    parser.add_argument("--retrieval-only", action="store_true", help="Score retrieval only (skip LLM answers).")
    args = parser.parse_args()

    items = load_questions(args.questions)
    embeddings, chunks, meta = rag.load_index(args.index_dir)
    embed_model = args.embed_model or meta.get("embed_model", rag.DEFAULT_EMBED_MODEL)

    modes_to_run = list(COMPARE_MODES) if args.mode == "compare" else [args.mode]
    needs_bm25 = any(m in ("bm25", "hybrid", "hybrid_rerank") for m in modes_to_run)
    needs_reranker = "hybrid_rerank" in modes_to_run

    bm25_index = rag.build_bm25_index(chunks) if needs_bm25 else None
    reranker = rag.BGERerankerONNX(model_dir=args.reranker_dir) if needs_reranker else None

    reports = [
        run_single_mode(
            mode,
            items,
            embeddings=embeddings,
            chunks=chunks,
            bm25_index=bm25_index,
            reranker=reranker,
            embed_model=embed_model,
            args=args,
        )
        for mode in modes_to_run
    ]

    if len(reports) > 1:
        print_and_save_comparison(reports, args.output_dir, args.retrieval_only, args.top_k)


if __name__ == "__main__":
    main()
