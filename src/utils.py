import hashlib
import json
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)

def model_path(settings):
    if settings["offline"]:
        return snapshot_download(settings["model"], revision=settings["revision"], local_files_only=True)
    return settings["model"]


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or set(config) != {"run", "seeds", "pilot_queries"}:
        raise ValueError("Config requires run, seeds, and pilot_queries")
    settings = config["run"]
    required = {"dataset", "encoder", "encoder_revision", "generator", "generator_revision",
                "query_seed", "samples", "temperature", "top_p", "target_words", "max_new_tokens",
                "max_length", "batch_size", "top_k", "include_query", "data_dir", "cache_dir", "threads"}
    if isinstance(settings, dict):
        settings.setdefault("match_lengths", False)
        settings.setdefault("include_neutral", False)
        settings.setdefault("backend", "torch")
    required.update(("match_lengths", "include_neutral", "backend"))
    if not isinstance(settings, dict) or set(settings) != required:
        raise ValueError(f"run must contain exactly: {', '.join(sorted(required))}")
    if type(settings["match_lengths"]) is not bool:
        raise ValueError("match_lengths must be boolean")
    if type(settings["include_neutral"]) is not bool:
        raise ValueError("include_neutral must be boolean")
    if settings["backend"] not in ("torch", "mlx"):
        raise ValueError("backend must be torch or mlx")
    seeds = config["seeds"]
    if not isinstance(seeds, list) or len(seeds) < 3 or any(type(s) is not int for s in seeds):
        raise ValueError("Use at least three integer generation seeds")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Generation seeds must be distinct")
    for key in ("samples", "target_words", "max_new_tokens", "max_length", "batch_size", "threads"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["pilot_queries"]) is not int or config["pilot_queries"] < 1:
        raise ValueError("pilot_queries must be a positive integer")
    if type(settings["top_k"]) is not int or settings["top_k"] < 100:
        raise ValueError("top_k must be at least 100 for Recall@100")
    if settings["temperature"] <= 0 or not 0 < settings["top_p"] <= 1:
        raise ValueError("temperature must be positive and top_p must be in (0, 1]")
    if settings["dataset"] not in ("scifact", "fiqa"):
        raise ValueError("dataset must be scifact or fiqa")
    if type(settings["include_query"]) is not bool or type(settings["query_seed"]) is not int:
        raise ValueError("include_query must be boolean and query_seed must be an integer")
    for key in ("encoder_revision", "generator_revision"):
        revision = settings[key]
        if not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError(f"Pin {key} to a full model commit")
    return config
