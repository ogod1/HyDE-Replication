from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from utils import model_path, fingerprint


def mean_pool(hidden, attention_mask):
    hidden = hidden.masked_fill(~attention_mask[..., None].bool(), 0.0)
    token_sum = hidden.sum(dim=1)
    token_count = attention_mask.sum(dim=1)[:, None]
    return token_sum / token_count


class Encoder:
    def __init__(self, settings):
        self.settings = settings
        source = model_path(settings)
        self.tokenizer = AutoTokenizer.from_pretrained(
            source, revision=settings["revision"], local_files_only=settings["offline"])
        self.model = AutoModel.from_pretrained(
            source, revision=settings["revision"], local_files_only=settings["offline"],
            add_pooling_layer=False, attn_implementation="eager",
        ).to(settings["device"]).eval()

    @torch.inference_mode()
    def encode(self, texts):
        vectors = []
        size = self.settings["batch_size"]
        for start in range(0, len(texts), size):
            batch = texts[start:start + size]
            if any(isinstance(item, list) for item in batch):
                # Matched generations already contain the exact token IDs, including special tokens.
                ids = [item if isinstance(item, list) else self.tokenizer.encode(
                    item, truncation=True, max_length=self.settings["max_length"]) for item in batch]
                inputs = self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
            else:
                inputs = self.tokenizer(batch, padding=True, truncation=True,
                                        max_length=self.settings["max_length"], return_tensors="pt")
            inputs = inputs.to(self.settings["device"])
            hidden = self.model(**inputs).last_hidden_state
            pooled = mean_pool(hidden, inputs["attention_mask"])
            vectors.append(pooled.cpu().numpy())
            if len(texts) > size:
                print(f"Encoded {min(start + size, len(texts))}/{len(texts)}", flush=True)
        # Contriever's reference encoder uses unnormalized mean pooling
        return np.ascontiguousarray(np.concatenate(vectors), dtype=np.float32)


def corpus_embeddings(corpus, encoder, cache_dir):
    identity = {k: v for k, v in encoder.settings.items() if k != "offline"}
    key = fingerprint({"encoder": identity, "documents": list(corpus.items())})
    path = Path(cache_dir) / f"{key}.npz"
    ids = list(corpus)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["ids"].tolist() != ids:
                raise ValueError("Embedding cache IDs do not match corpus")
            embeddings = saved["embeddings"]
        print(f"Reused corpus embeddings: {len(ids)} documents", flush=True)
    else:
        embeddings = encoder.encode(list(corpus.values()))
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as f:
            np.savez(f, ids=np.array(ids), embeddings=embeddings)
        temporary.replace(path)
    if embeddings.ndim != 2 or len(embeddings) != len(ids) or not np.isfinite(embeddings).all():
        raise ValueError("Invalid corpus embeddings")
    return embeddings, key


def query_embeddings(queries, method, records, encoder, include_query=True):
    if method == "query":
        return encoder.encode(list(queries.values()))
    grouped = {qid: [] for qid in queries}
    for record in records:
        if record["identity"]["method"] == method:
            grouped[record["identity"]["qid"]].append(record.get("matched_ids", record["text"]))
    texts, counts = [], []
    for qid, query in queries.items():
        if not grouped[qid]:
            raise ValueError(f"Missing {method} generation for {qid}")
        group = ([query] if include_query else []) + grouped[qid]
        texts.extend(group)
        counts.append(len(group))
    vectors = encoder.encode(texts)
    boundaries = np.cumsum(counts)[:-1]
    groups = np.split(vectors, boundaries)
    query_vectors = [group.mean(axis=0) for group in groups]
    return np.stack(query_vectors)


def search(corpus, documents, queries, vectors, top_k=100):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    ids = list(corpus)
    results = {}
    if len(queries) != len(vectors) or len(ids) != len(documents):
        raise ValueError("Embedding rows must match query and document IDs")
    query_ids = list(queries)
    for start in range(0, len(vectors), 32):
        scores = vectors[start:start + 32] @ documents.T
        for qid, row in zip(query_ids[start:start + 32], scores, strict=True):
            positions = np.argsort(-row, kind="stable")[:min(top_k + 1, len(ids))]
            hits = [(ids[i], float(row[i])) for i in positions if ids[i] != qid] # BEIR
            results[qid] = dict(hits[:top_k])
    return results
