import argparse
import gc
import importlib.metadata
import importlib.util
import json
import platform
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from audit import audit_generations, match_lengths
from data import download_dataset, load_dataset
from evaluate import evaluate, paired_bootstrap, summarize
from generate import Generator, generate_queries
from retrieve import Encoder, corpus_embeddings, query_embeddings, search
from utils import fingerprint, load_config, model_path, write_json

SOURCE = Path(__file__).resolve().parent


def run_pipeline(args):
    started = time.perf_counter()
    if args.offline:
        dataset_path = args.data_dir / args.dataset
    else:
        dataset_path = download_dataset(args.dataset, args.data_dir)
    corpus, queries, qrels = load_dataset(dataset_path, args.split, args.limit, args.query_seed)
    print(f"{args.dataset}: {len(corpus)} documents, {len(queries)} evaluated queries", flush=True)

    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"Device: {device}", flush=True)

    packages = ("torch", "transformers", "numpy", "pytrec-eval-terrier")
    versions = {name: importlib.metadata.version(name) for name in packages}
    code_hash = fingerprint({p.name: p.read_text() for p in sorted(SOURCE.glob("*.py"))})
    encoder_hash = fingerprint([(SOURCE / name).read_text() for name in ("utils.py", "retrieve.py")])
    generator_files = ["utils.py", "generate.py"]
    if args.backend == "mlx":
        generator_files.append("mlx_generator.py")
    generator_hash = fingerprint([(SOURCE / name).read_text() for name in generator_files])
    shared = {"device": device, "offline": args.offline, "versions": versions}

    encoder_settings = {**shared, "code_hash": encoder_hash, "model": args.encoder,
                        "revision": args.encoder_revision,
                        "batch_size": args.batch_size, "max_length": args.max_length,
                        "pooling": "masked_mean", "normalize": False, "dtype": "float32"}

    # Qwen FP16 sampling can produce nonfinite probabilities on MPS.
    generation_dtype = {"cpu": "float32", "mps": "bfloat16", "cuda": "float16"}[device]
    generation = {**shared, "code_hash": generator_hash, "model": args.generator, "seed": args.seed,
                  "revision": None, "samples": args.samples, "temperature": args.temperature,
                  "top_p": args.top_p, "target_words": args.target_words,
                  "max_new_tokens": args.max_new_tokens,
                  "dtype": generation_dtype}

    factory = Generator
    if any(method != "query" for method in args.methods):
        generation["revision"] = args.generator_revision
        if args.backend == "mlx":
            # Keep MLX optional for CPU and CUDA runs.
            from mlx_generator import MlxGenerator

            factory = MlxGenerator
            mlx_versions = {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm")}
            generation.update(backend="mlx", device="mlx", dtype="checkpoint",
                              versions={**versions, **mlx_versions})

    identity = {"dataset": args.dataset, "split": args.split, "methods": args.methods,
                "generation_only": args.generation_only, "match_lengths": args.match_lengths,
                "data_hash": fingerprint([corpus, queries, qrels]), "query_ids": list(queries),
                "corpus_count": len(corpus), "query_seed": args.query_seed,
                "include_query": args.include_query, "top_k": args.top_k,
                "encoder": {k: v for k, v in encoder_settings.items() if k != "offline"},
                "generation": {k: v for k, v in generation.items() if k not in ("seed", "offline")}}

    run_id = fingerprint([identity, args.seed])
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text())["run_id"] != run_id:
        raise ValueError("Output directory belongs to different settings. Choose a new --output.")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=SOURCE, capture_output=True, text=True).stdout.strip()
    manifest = {"run_id": run_id, "status": "running", "comparison_identity": identity,
                "generation": generation, "encoder": encoder_settings,
                "git_commit": commit, "code_hash": code_hash, "python": platform.python_version(),
                "platform": platform.platform(), "threads": args.threads,
                "dataset_source": json.loads((dataset_path / "source.json").read_text())
                    if (dataset_path / "source.json").exists() else "local BEIR files",
                "notes": "Qwen substitution and one-sample default; not an exact paper reproduction."}
    write_json(manifest_path, manifest)
    generation_start = time.perf_counter()
    records = generate_queries(queries, args.dataset, args.methods, generation,
                               args.cache_dir / "generation", factory)
    generation_seconds = time.perf_counter() - generation_start
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()

    if records:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path(encoder_settings), revision=encoder_settings["revision"], local_files_only=args.offline)
        for record in records:
            record["query"] = queries[record["identity"]["qid"]]
            length = len(tokenizer.encode(record["text"], add_special_tokens=True))
            record["encoder_tokens"] = length
            record["encoder_truncated"] = length > args.max_length
        if args.match_lengths:
            match_lengths(records, tokenizer, args.max_length)
    with (args.output / "generations.jsonl").open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if records:
        audit_generations(records, args.output)
    if args.generation_only:
        manifest.update(status="complete", generation_seconds=generation_seconds,
                        elapsed_seconds=time.perf_counter() - started)
        write_json(manifest_path, manifest)
        print(f"Saved generation pilot to {args.output}", flush=True)
        return

    encoder = Encoder(encoder_settings)
    documents, cache_key = corpus_embeddings(corpus, encoder, args.cache_dir / "embeddings")
    all_metrics = {}
    for method in args.methods:
        vectors = query_embeddings(queries, method, records, encoder, args.include_query)
        results = search(corpus, documents, queries, vectors, args.top_k)
        write_json(args.output / f"{method}.rankings.json", results)
        all_metrics[method] = evaluate(qrels, results)
        print(f"{method}: {all_metrics[method]['mean']}", flush=True)
    write_json(args.output / "metrics.json", all_metrics)
    if "hyde" in all_metrics and "expansion" in all_metrics:
        comparison = paired_bootstrap(all_metrics["hyde"]["per_query"],
                                      all_metrics["expansion"]["per_query"])
        write_json(args.output / "comparison.json", comparison)
    manifest.update(status="complete", embedding_cache_key=cache_key,
                    generation_seconds=generation_seconds, elapsed_seconds=time.perf_counter() - started)
    write_json(manifest_path, manifest)
    print(f"Saved run to {args.output}", flush=True)


def make_options(config, stage, output, seed=0, device="auto", offline=False):
    training = stage in ("pilot", "smoke")
    settings = config["run"].copy()
    settings["data_dir"] = Path(settings["data_dir"])
    settings["cache_dir"] = Path(settings["cache_dir"])
    methods = ["expansion", "neutral", "hyde"] if settings["include_neutral"] else ["expansion", "hyde"]
    settings.update(
        output=Path(output),
        split="train" if training else "test",
        methods=["query"] if stage == "baseline" else methods,
        limit=config["pilot_queries"] if training else None,
        generation_only=stage == "pilot",
        seed=seed,
        device=device,
        offline=offline,
    )
    return SimpleNamespace(**settings)


def save_protocol(config, output):
    names = ("generate.py", "mlx_generator.py", "retrieve.py", "data.py", "run.py",
             "evaluate.py", "utils.py", "audit.py")
    source_hashes = {name: fingerprint((SOURCE / name).read_text()) for name in names}
    protocol = {"config": config, "source_hashes": source_hashes}
    path = output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Experiment settings or code changed. Use a new output directory.")
    write_json(path, protocol)


def main():
    parser = argparse.ArgumentParser(description="Run the retrieval baseline and comparison.")
    parser.add_argument("stage", choices=("download", "pilot", "baseline", "test", "smoke"))
    parser.add_argument("--config", type=Path, default=Path("configs/scifact.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage == "download":
        if args.offline:
            parser.error("download cannot be used with --offline")
        download_dataset(config["run"]["dataset"], Path(config["run"]["data_dir"]))
        return
    if args.output is None:
        parser.error("--output is required for this stage")
    if config["run"]["backend"] == "mlx" and args.stage != "baseline":
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            parser.error("Use configs/scifact.yaml on this machine. The MLX config targets Apple Silicon.")
        if importlib.util.find_spec("mlx_lm") is None:
            parser.error("Install MLX with python -m pip install mlx-lm==0.29.1 mlx==0.32.4")
    save_protocol(config, args.output)

    runtime = {"device": args.device, "offline": args.offline}

    if args.stage == "pilot":
        pilot = make_options(config, "pilot", args.output / "pilot", config["seeds"][0], **runtime)
        run_pipeline(pilot)
        print(f"Review {args.output / 'pilot/generation_review.csv'} before test evaluation.")
        return
    baseline = args.output / "query"
    stage = "smoke" if args.stage == "smoke" else "baseline"
    baseline_options = make_options(config, stage, baseline, **runtime)
    baseline_options.methods = ["query"]

    run_pipeline(baseline_options)
    if args.stage == "baseline":
        return
    paths = []
    for seed in config["seeds"]:
        destination = args.output / f"seed-{seed}"
        run_options = make_options(config, args.stage, destination, seed, **runtime)
        run_pipeline(run_options)
        paths.append(destination)
    write_json(args.output / "summary.json", summarize(paths, baseline=baseline))


if __name__ == "__main__":
    main()
