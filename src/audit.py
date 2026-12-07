import csv
import statistics
from pathlib import Path

from utils import write_json


def match_lengths(records, tokenizer, max_length):
    pairs = {}
    for record in records:
        identity = record["identity"]
        key = (identity["qid"], identity["sample"])
        pairs.setdefault(key, {})[identity["method"]] = record
    for pair in pairs.values():
        budget = min(max_length, pair["hyde"]["encoder_tokens"], pair["expansion"]["encoder_tokens"])
        for record in pair.values():
            ids = tokenizer.encode(record["text"], truncation=True, max_length=budget)
            record["matched_ids"] = ids
            record["retrieval_tokens"] = len(ids)
            record["retrieval_text"] = tokenizer.decode(ids, skip_special_tokens=True)


def audit_generations(records, output):
    output = Path(output)
    summary = {}
    for method in sorted({r["identity"]["method"] for r in records}):
        rows = [r for r in records if r["identity"]["method"] == method]
        lengths = [r["encoder_tokens"] for r in rows]
        summary[method] = {
            "samples": len(rows),
            "mean_words": statistics.mean(len(r["text"].split()) for r in rows),
            "mean_encoder_tokens": statistics.mean(lengths),
            "min_encoder_tokens": min(lengths),
            "max_encoder_tokens": max(lengths),
            "generation_caps": sum(r["hit_token_limit"] for r in rows),
            "encoder_truncations": sum(r["encoder_truncated"] for r in rows),
        }
        if "retrieval_tokens" in rows[0]:
            summary[method]["mean_retrieval_tokens"] = statistics.mean(r["retrieval_tokens"] for r in rows)
    if {"hyde", "expansion"} <= summary.keys():
        summary["hyde_to_expansion_length_ratio"] = (
            summary["hyde"]["mean_encoder_tokens"] / summary["expansion"]["mean_encoder_tokens"])
    write_json(output / "generation_audit.json", summary)
    review_path = output / "generation_review.csv"

    if not review_path.exists():
        fields = ["query_id", "method", "sample", "query", "text", "encoder_tokens",
                  "hit_token_limit", "encoder_truncated", "on_topic", "contains_answer", "notes"]
        if records and "retrieval_tokens" in records[0]:
            fields.extend(["retrieval_tokens", "retrieval_text"])
        with review_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for record in records:
                writer.writerow({"query_id": record["identity"]["qid"],
                                 "method": record["identity"]["method"],
                                 "sample": record["identity"]["sample"],
                                 **{k: record[k] for k in fields if k in record}})
    return summary
