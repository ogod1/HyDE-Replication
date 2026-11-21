import csv
import json
import random
import shutil
import tempfile
from pathlib import Path

import pyarrow.parquet as parquet
from huggingface_hub import HfApi, hf_hub_download

from utils import write_json

DATASETS = ("scifact", "fiqa")


def download_dataset(name, root):
    if name not in DATASETS:
        raise ValueError(f"Unsupported dataset: {name}")
    root = Path(root)
    target = root / name
    if all((target / f).is_file() for f in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv", "source.json")):
        return target
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        print(f"Downloading {name}", flush=True)
        temporary = Path(temporary)
        source = {}
        for repo in (f"BeIR/{name}", f"BeIR/{name}-qrels"):
            info = HfApi().dataset_info(repo)
            source[repo] = info.sha
            if repo.endswith("-qrels"):
                files = [p.rfilename for p in info.siblings if p.rfilename.endswith(".tsv")]
                (temporary / "qrels").mkdir()
                for file in files:
                    local = hf_hub_download(repo, file, repo_type="dataset", revision=info.sha)
                    shutil.copyfile(local, temporary / "qrels" / Path(file).name)
            else:
                for part in ("corpus", "queries"):
                    file = f"{part}/{part}-00000-of-00001.parquet"
                    local = hf_hub_download(repo, file, repo_type="dataset", revision=info.sha)
                    with (temporary / f"{part}.jsonl").open("w") as f:
                        for row in parquet.read_table(local).to_pylist():
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(temporary / "source.json", source)
        shutil.copytree(temporary, target, dirs_exist_ok=True)
    return target


def read_jsonl(path):
    records = {}
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            identifier = str(row["_id"])
            if identifier in records:
                raise ValueError(f"Duplicate ID {identifier} in {path}")
            records[identifier] = row
    return records


def load_dataset(path, split="test", limit=None, query_seed=0):
    path = Path(path)
    documents = read_jsonl(path / "corpus.jsonl")
    corpus = {key: (row.get("title", "") + " " + row["text"]).strip()
              for key, row in sorted(documents.items())}
    queries = read_jsonl(path / "queries.jsonl")
    qrels = {}
    with (path / "qrels" / f"{split}.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid, did = row["query-id"], row["corpus-id"]
            if qid not in queries or did not in corpus:
                raise ValueError(f"Relevance judgment references missing ID: {qid}, {did}")
            qrels.setdefault(qid, {})[did] = int(row["score"])
    if not corpus or not qrels:
        raise ValueError("Dataset must contain documents and judged queries")
    ids = sorted(qrels)
    if limit is not None:
        if limit < 1:
            raise ValueError("Query limit must be positive")
        ids = sorted(random.Random(query_seed).sample(ids, min(limit, len(ids))))
    # A query limit never reduces the retrieval corpus.
    return corpus, {qid: queries[qid]["text"] for qid in ids}, {qid: qrels[qid] for qid in ids}
