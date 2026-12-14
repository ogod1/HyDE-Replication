import json
from pathlib import Path

import pytest
import yaml

from compare import load_pair
from evaluate import summarize
from run import make_options, save_protocol
from utils import load_config, write_json


def configuration(name="scifact"):
    return load_config(Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml")


def test_stages(tmp_path):
    config = configuration()
    pilot = make_options(config, "pilot", tmp_path)
    test = make_options(config, "test", tmp_path, seed=2)
    baseline = make_options(config, "baseline", tmp_path)
    smoke = make_options(configuration("smoke"), "smoke", tmp_path)
    assert pilot.split == "train" and pilot.generation_only
    assert pilot.limit == config["pilot_queries"]
    assert test.split == "test" and test.limit is None and not test.generation_only
    assert baseline.methods == ["query"]
    assert test.methods == ["expansion", "neutral", "hyde"] and test.seed == 2
    config["run"]["include_neutral"] = False
    assert make_options(config, "test", tmp_path).methods == ["expansion", "hyde"]
    assert smoke.split == "train" and smoke.limit == 3
    assert smoke.methods == test.methods and smoke.match_lengths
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
                                ("backend", "other", "backend"),
                                ("include_neutral", "yes", "include_neutral"),
                                ("unknown_option", True, "exactly")):
        invalid = configuration()
        invalid["run"][key] = value
        path.write_text(yaml.safe_dump(invalid))
        with pytest.raises(ValueError, match=message):
            load_config(path)


def test_summary(tmp_path):
    paths = [tmp_path / str(seed) for seed in range(3)]
    identity = {"query_ids": ["a", "b"], "split": "test", "encoder": {"model": "same"},
                "methods": ["expansion", "neutral", "hyde"], "generation": {"model": "generator"}}
    for seed, path in enumerate(paths):
        metrics = {}
        for method, score in (("expansion", .25), ("neutral", .375), ("hyde", .5)):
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
    assert summary["hyde_minus_neutral"]["ndcg@10"]["ci95"] == [.25, .25]
    assert summary["neutral_minus_expansion"]["ndcg@10"]["difference"] == .125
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


def test_generators(tmp_path):
    paths = [tmp_path / "first", tmp_path / "second"]
    settings = {"samples": 1, "temperature": .7, "top_p": .9, "target_words": 100, "max_new_tokens": 384}
    ref = {"query_ids": ["q"], "methods": ["neutral"], "generation": settings}
    row = {"identity": {"qid": "q", "method": "neutral", "sample": 0, "prompt": "same"}}
    for path in paths:
        run = path / "seed-0"
        write_json(run / "manifest.json", {"status": "complete", "generation": {"seed": 0},
                                           "comparison_identity": ref})
        (run / "generations.jsonl").write_text(json.dumps(row))
    assert load_pair(paths, 0, ref) == [[row], [row]]
    row["identity"]["prompt"] = "changed"
    (paths[1] / "seed-0/generations.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Prompts"):
        load_pair(paths, 0, ref)
