import json
import math
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from transformers import BertTokenizerFast

from audit import match_lengths
from data import load_dataset
from evaluate import evaluate
from generate import generate_queries
from retrieve import corpus_embeddings, mean_pool, query_embeddings, search


def test_pooling():
    hidden = torch.tensor([[[2., 4.], [4., 8.], [100., 100.]]])
    pooled = mean_pool(hidden, torch.tensor([[1, 1, 0]]))
    torch.testing.assert_close(pooled, torch.tensor([[3., 6.]]))

def test_search():
    corpus = {"q": "self", "large": "large norm", "aligned": "aligned"}
    docs = np.array([[100, 0], [2, 10], [1, 0]], dtype="float32")
    results = search(corpus, docs, {"q": "query"}, np.array([[1, 0]], dtype="float32"), 100)
    assert list(results["q"]) == ["large", "aligned"]
    assert results["q"]["large"] == 2

def test_averaging():
    encoder = SimpleNamespace(encode=lambda texts: np.array([{"q": [2., 0.], "h": [0., 4.]}[t]
                                                             for t in texts]))
    for method in ("hyde", "neutral", "expansion"):
        records = [{"identity": {"method": method, "qid": "1"}, "text": "h"}]
        np.testing.assert_allclose(query_embeddings({"1": "q"}, method, records, encoder), [[1, 2]])
        np.testing.assert_allclose(query_embeddings({"1": "q"}, method, records, encoder, False), [[0, 4]])
    np.testing.assert_allclose(query_embeddings({"1": "q"}, "query", [], encoder), [[2, 0]])

def test_matched_inputs(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\nd\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    records = []
    for sample, expansion, hyde in [(0, "a", "a b c"), (1, "a b c d", "b c d")]:
        for method, text in [("expansion", expansion), ("hyde", hyde)]:
            records.append({"identity": {"qid": "1", "sample": sample, "method": method},
                            "text": text, "encoder_tokens": len(tokenizer.encode(text))})
    match_lengths(records, tokenizer, max_length=4)
    assert [r["retrieval_tokens"] for r in records] == [3, 3, 4, 4]
    assert [r["retrieval_text"] for r in records] == ["a", "a", "a b", "b c"]
    records.append({"identity": {"qid": "1", "sample": 1, "method": "neutral"},
                    "text": "a", "encoder_tokens": 3})
    match_lengths(records, tokenizer, max_length=4)
    assert [r["retrieval_tokens"] for r in records] == [3, 3, 3, 3, 3]
    batches = []
    def encode(inputs):
        batches.append(inputs)
        return np.ones((len(inputs), 2))
    query_embeddings({"1": "raw query"}, "hyde", records, SimpleNamespace(encode=encode))
    assert batches == [["raw query", tokenizer.encode("a"), tokenizer.encode("b")]]

def test_metrics():
    qrels = {"q1": {"a": 2, "b": 1}, "q2": {"c": 1}}
    result = evaluate(qrels, {"q1": {"b": 2., "a": 1.}, "q2": {}})
    expected = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert result["per_query"]["q1"]["ndcg@10"] == pytest.approx(expected)
    assert result["mean"]["recall@100"] == 0.5
    assert result["query_count"] == 2
    with pytest.raises(ValueError):
        evaluate(qrels, {"q1": {"a": 1.}})

def test_generation_cache(tmp_path):
    calls = []
    def factory(settings):
        def generate(prompt, seed):
            calls.append((prompt, seed))
            return {"text": "generated", "generator_tokens": 1, "hit_token_limit": False}
        return generate
    settings = {"seed": 3, "samples": 1, "target_words": 100, "offline": False}
    first = generate_queries({"1": "claim"}, "scifact", ["hyde"], settings, tmp_path, factory)
    second = generate_queries({"1": "claim"}, "scifact", ["hyde"],
                              {**settings, "offline": True}, tmp_path, factory)
    assert first == second and len(calls) == 1
    for change in ({"seed": 4}, {"target_words": 80}):
        generate_queries({"1": "claim"}, "scifact", ["hyde"], {**settings, **change}, tmp_path, factory)
    generate_queries({"1": "changed claim"}, "scifact", ["hyde"], settings, tmp_path, factory)
    assert len(calls) == 4
    assert len({seed for _, seed in calls[:2]}) == 2

def test_embedding_cache(tmp_path):
    calls = []
    def encode(texts):
        calls.append(texts)
        return np.array([[len(t), 1.] for t in texts], dtype="float32")
    encoder = SimpleNamespace(settings={"model": "test", "offline": False}, encode=encode)
    corpus = {"a": "first", "b": "second"}
    first, key = corpus_embeddings(corpus, encoder, tmp_path)
    second, repeated_key = corpus_embeddings(corpus, encoder, tmp_path)
    np.testing.assert_equal(first, second)
    assert key == repeated_key and len(calls) == 1
    _, changed_key = corpus_embeddings({"a": "changed", "b": "second"}, encoder, tmp_path)
    _, reordered_key = corpus_embeddings(dict(reversed(list(corpus.items()))), encoder, tmp_path)
    assert len({key, changed_key, reordered_key}) == 3

def test_query_limit(tmp_path):
    (tmp_path / "corpus.jsonl").write_text(''.join(json.dumps({"_id": str(i), "title": "Title", "text": "text"}) + '\n' for i in range(5)))
    (tmp_path / "queries.jsonl").write_text(''.join(json.dumps({"_id": f"q{i}", "text": "claim"}) + '\n' for i in range(3)))
    (tmp_path / "qrels").mkdir()
    (tmp_path / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\nq0\t0\t1\nq1\t1\t1\nq2\t2\t1\n")
    corpus, queries, qrels = load_dataset(tmp_path, limit=1)
    assert len(corpus) == 5 and len(queries) == len(qrels) == 1
    assert corpus["0"] == "Title text"
    assert load_dataset(tmp_path, limit=1)[1] == queries
