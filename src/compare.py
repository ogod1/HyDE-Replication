import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit import match_lengths
from data import load_dataset
from evaluate import METRICS, evaluate, paired_bootstrap
from retrieve import Encoder, corpus_embeddings, query_embeddings, search
from utils import fingerprint, write_json


def load_pair(paths, seed, reference):
    groups = []
    prompts = []
    expected = {(q, m, s) for q in reference["query_ids"] for m in reference["methods"]
                for s in range(reference["generation"]["samples"])}
    for path in paths:
        run = path / f"seed-{seed}"
        manifest = json.loads((run / "manifest.json").read_text())
        identity = manifest["comparison_identity"]
        if manifest["status"] != "complete" or manifest["generation"]["seed"] != seed:
            raise ValueError(f"Missing or incomplete seed {seed} in {path}")
        for key in reference:
            if key != "generation" and identity[key] != reference[key]:
                raise ValueError(f"Runs differ on {key}")
        for key in ("samples", "temperature", "top_p", "target_words", "max_new_tokens"):
            if identity["generation"][key] != reference["generation"][key]:
                raise ValueError(f"Generation settings differ on {key}")
        records = [json.loads(line) for line in (run / "generations.jsonl").read_text().splitlines()]
        identities = [r["identity"] for r in records]
        inputs = {(i["qid"], i["method"], i["sample"]): i["prompt"] for i in identities}
        if len(records) != len(expected) or inputs.keys() != expected:
            raise ValueError(f"Missing or duplicate generations in {run}")
        groups.append(records)
        prompts.append(inputs)

    if prompts[0] != prompts[1]:
        raise ValueError("Prompts differ")
    return groups


def main():
    parser = argparse.ArgumentParser(description="Compare generators at a shared token budget.")
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.first, args.second]
    summaries = [json.loads((p / "summary.json").read_text()) for p in paths]
    seeds = summaries[0]["generation_seeds"]
    if seeds != summaries[1]["generation_seeds"]:
        raise ValueError("Generation seeds differ")
    config = json.loads((paths[0] / "protocol.json").read_text())["config"]["run"]
    manifest = json.loads((paths[0] / f"seed-{seeds[0]}" / "manifest.json").read_text())
    ref = manifest["comparison_identity"]
    corpus, queries, qrels = load_dataset(Path(config["data_dir"]) / ref["dataset"], ref["split"])
    if fingerprint([corpus, queries, qrels]) != ref["data_hash"]:
        raise ValueError("Expected the full evaluation split used for both runs")

    torch.set_num_threads(config["threads"])
    encoder = Encoder({**ref["encoder"], "offline": True})
    documents, _ = corpus_embeddings(corpus, encoder, Path(config["cache_dir"]) / "embeddings")
    scores = {method: [[], []] for method in ref["methods"]}
    lengths = []
    for seed in seeds:
        groups = load_pair(paths, seed, ref)
        match_lengths(groups[0] + groups[1], encoder.tokenizer, ref["encoder"]["max_length"])
        lengths.extend(r["retrieval_tokens"] for r in groups[0])
        for method, pair in scores.items():
            for records, runs in zip(groups, pair):
                vectors = query_embeddings(queries, method, records, encoder, ref["include_query"])
                results = search(corpus, documents, queries, vectors, ref["top_k"])
                runs.append(evaluate(qrels, results)["per_query"])

    summary = {"first": str(args.first), "second": str(args.second), "seeds": seeds,
               "query_count": len(queries), "mean_tokens": float(np.mean(lengths)),
               "second_minus_first": {}}
    for method, pair in scores.items():
        averages = [
            {q: {m: float(np.mean([run[q][m] for run in runs])) for m in METRICS} for q in queries}
            for runs in pair
        ]
        comparisons = {}
        for metric in METRICS:
            result = paired_bootstrap(averages[1], averages[0], metric)
            result["means"] = [float(np.mean([a[q][metric] for q in queries])) for a in averages]
            comparisons[metric] = result
        summary["second_minus_first"][method] = comparisons
    write_json(args.output, summary)


if __name__ == "__main__":
    main()
