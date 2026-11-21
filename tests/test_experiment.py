import json
import yaml
from pathlib import Path

import pytest

from utils import load_config, write_json
from evaluate import summarize
from run import make_options, save_protocol


def configuration():
    return load_config(Path(__file__).resolve().parents[1] / "configs/scifact.yaml")

def test_stages(tmp_path):
    config = configuration()
    pilot = make_options(config, "pilot", tmp_path)
    test = make_options(config, "test", tmp_path, seed=2)
    baseline = make_options(config, "baseline", tmp_path)
    smoke = make_options(config, "smoke", tmp_path)
    assert pilot.split == "train" and pilot.generation_only
    assert pilot.limit == config["pilot_queries"]
    assert test.split == "test" and test.limit is None and not test.generation_only
    assert baseline.methods == ["query"]
    assert test.methods == ["expansion", "hyde"] and test.seed == 2
    assert smoke.split == "train" and smoke.limit == config["pilot_queries"]
    assert not smoke.generation_only

def test_protocol(tmp_path):
    config = configuration()
    save_protocol(config, tmp_path)
    save_protocol(config, tmp_path)
    config["run"]["target_words"] += 1
    with pytest.raises(ValueError, match="changed"):
        save_protocol(config, tmp_path)
    path = tmp_path / "config.yaml"
    for key, value, message in (("generator_revision", "main", "Pin"),
                                ("top_k", 10, "top_k"),
                                ("unknown_option", True, "exactly")):
        invalid = configuration()
        invalid["run"][key] = value
        path.write_text(yaml.safe_dump(invalid))
        with pytest.raises(ValueError, match=message):
            load_config(path)

def test_summary(tmp_path):
    paths = [tmp_path / str(seed) for seed in range(3)]
    identity = {"query_ids": ["a", "b"], "split": "test", "encoder": {"model": "same"},
                "methods": ["expansion", "hyde"], "generation": {"model": "generator"}}
    for seed, path in enumerate(paths):
        metrics = {}
        for method, score in (("expansion", .25), ("hyde", .5)):
            values = {"ndcg@10": score + (.125 * seed if method == "hyde" else 0), "recall@100": 1.}
            metrics[method] = {"mean": values, "per_query": {q: values for q in ("a", "b")}}
        write_json(path / "metrics.json", metrics)
        write_json(path / "manifest.json", {"status": "complete", "comparison_identity": identity,
                                            "generation": {"seed": seed}})
    baseline = tmp_path / "query"
    values = {"ndcg@10": .2, "recall@100": .5}
    write_json(baseline / "metrics.json", {"query": {"mean": values, "per_query": {q: values for q in ("a", "b")}}})
    manifest = {"status": "complete", "comparison_identity": {**identity, "methods": ["query"], "generation": {}}}
    write_json(baseline / "manifest.json", manifest)
    summary = summarize(paths, baseline)
    assert summary["methods"]["query"]["ndcg@10"]["mean"] == .2
    assert summary["methods"]["query"]["ndcg@10"]["seed_sd"] is None
    assert summary["paired_comparisons"]["recall@100"]["ci95"] == [0., 0.]
    assert summary["paired_comparisons"]["ndcg@10"]["seed_differences"] == [.25, .375, .5]
    assert summary["methods"]["hyde"]["ndcg@10"]["mean"] == .625
    assert summary["methods"]["hyde"]["ndcg@10"]["seed_sd"] == .125
    assert summary["paired_comparisons"]["ndcg@10"]["ci95"] == [.375, .375]
    manifest["comparison_identity"]["split"] = "train"
    write_json(baseline / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Baseline"):
        summarize(paths, baseline)
    manifest = json.loads((paths[0] / "manifest.json").read_text())
    manifest["status"] = "running"
    write_json(paths[0] / "manifest.json", manifest)
    with pytest.raises(ValueError, match="complete"):
        summarize(paths)
    manifest["status"] = "complete"
    manifest["generation"]["seed"] = 1
    write_json(paths[0] / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Repeated seeds"):
        summarize(paths)
    manifest["comparison_identity"]["split"] = "train"
    write_json(paths[0] / "manifest.json", manifest)
    with pytest.raises(ValueError, match="settings"):
        summarize(paths)
