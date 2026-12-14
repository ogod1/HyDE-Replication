import argparse
import json
from pathlib import Path

import numpy as np
import pytrec_eval

from utils import write_json

METRICS = ("ndcg@10", "recall@100")


def evaluate(qrels, results):
    if set(qrels) != set(results):
        raise ValueError("Run must contain every evaluated query, including empty rankings")
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100"})
    measured = evaluator.evaluate({q: hits for q, hits in results.items() if hits})
    per_query = {}
    for qid in qrels:
        scores = measured.get(qid, {})
        per_query[qid] = {
            "ndcg@10": scores.get("ndcg_cut_10", 0.0),
            "recall@100": scores.get("recall_100", 0.0),
        }
    means = {}
    for metric in METRICS:
        scores = [result[metric] for result in per_query.values()]
        means[metric] = float(np.mean(scores))
    return {"query_count": len(qrels), "mean": means, "per_query": per_query}


def paired_bootstrap(first, second, metric="ndcg@10", samples=10000, seed=0):
    if set(first) != set(second) or not first:
        raise ValueError("Paired comparisons require identical nonempty query sets")
    delta = np.array([first[q][metric] - second[q][metric] for q in sorted(first)])
    rng = np.random.default_rng(seed)
    # Resample paired query differences to estimate uncertainty in their mean.
    means = np.empty(samples)
    for sample in range(samples):
        resampled = rng.choice(delta, size=len(delta), replace=True)
        means[sample] = resampled.mean()
    return {"metric": metric, "difference": float(delta.mean()),
            "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
            "bootstrap_samples": samples, "bootstrap_seed": seed}


def summarize(paths, baseline=None):
    if not paths:
        raise ValueError("At least one generation run is required")
    runs = [json.loads((Path(p) / "metrics.json").read_text()) for p in paths]
    manifests = [json.loads((Path(p) / "manifest.json").read_text()) for p in paths]
    if any(m.get("status") != "complete" for m in manifests):
        raise ValueError("All runs must be complete")
    reference = manifests[0]["comparison_identity"]
    if any(m["comparison_identity"] != reference for m in manifests):
        raise ValueError("Run settings or evaluated data differ; only generation seed may differ")
    seeds = [m["generation"]["seed"] for m in manifests]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated seeds are not independent generation runs")
    for run in runs:
        if set(run) != set(runs[0]):
            raise ValueError("Run methods differ")
        for result in run.values():
            if set(result["per_query"]) != set(reference["query_ids"]):
                raise ValueError("Metrics do not match the evaluated queries")
    summary = {"generation_seeds": seeds, "query_count": len(reference["query_ids"]),
               "methods": {}}
    for method in runs[0]:
        summary["methods"][method] = {}
        for metric in METRICS:
            values = [r[method]["mean"][metric] for r in runs]
            summary["methods"][method][metric] = {
                "mean": float(np.mean(values)),
                "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "seed_values": values,
            }
    if "hyde" in runs[0] and "expansion" in runs[0]:
        averaged = {}
        for method in runs[0]:
            averaged[method] = {
                qid: {metric: float(np.mean([run[method]["per_query"][qid][metric] for run in runs]))
                      for metric in METRICS}
                for qid in reference["query_ids"]
            }

        def compare(first, second):
            results = {}
            for metric in METRICS:
                comparison = paired_bootstrap(averaged[first], averaged[second], metric=metric)
                differences = [r[first]["mean"][metric] - r[second]["mean"][metric] for r in runs]
                comparison.update(seed_differences=differences,
                                  seed_sd=float(np.std(differences, ddof=1)) if len(runs) > 1 else None)
                results[metric] = comparison
            return results

        summary["paired_comparisons"] = compare("hyde", "expansion")
        if "neutral" in runs[0]:
            summary["hyde_minus_neutral"] = compare("hyde", "neutral")
            summary["neutral_minus_expansion"] = compare("neutral", "expansion")
        summary["ci_scope"] = "Query bootstrap after averaging generation seeds; not a joint seed/query CI."
    if baseline is not None:
        baseline = Path(baseline)
        manifest = json.loads((baseline / "manifest.json").read_text())
        def retrieval_identity(identity):
            return {k: v for k, v in identity.items() if k not in ("generation", "methods")}
        if manifest.get("status") != "complete" or retrieval_identity(
                manifest["comparison_identity"]) != retrieval_identity(reference):
            raise ValueError("Baseline retrieval settings or evaluated data differ")
        metrics = json.loads((baseline / "metrics.json").read_text())
        if set(metrics) != {"query"} or set(metrics["query"]["per_query"]) != set(reference["query_ids"]):
            raise ValueError("Baseline must contain query-only scores for the same queries")
        summary["methods"]["query"] = {
            metric: {"mean": value, "seed_sd": None, "runs": 1}
            for metric, value in metrics["query"]["mean"].items()}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.runs, baseline=args.baseline))
