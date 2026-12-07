# HyDE Replication

This project investigates whether HyDE's retrieval gains come from hypothetical answer content or simply from query expansion. We use the same SciFact corpus and retriever as in the paper. Expansion and HyDE average the original query embedding with the generated-text embedding. We compare raw queries, query expansion, and hypothetical passages with Contriever.


## Setup

Python 3.11+. Run from the repository root. Use native arm64 Python on Apple Silicon.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python src/run.py download
```

## Configuration

- `configs/scifact.yaml`: pinned Contriever and Qwen2.5-7B-Instruct revisions, 10 pilot queries, and three generation seeds.
- `configs/smoke.yaml`: Qwen2.5-0.5B-Instruct and three training queries for local checks.

With `match_lengths: true`, each pair uses the shorter generated text's token count, which we capped at the encoder limit. The original query keeps its standard encoder limit. The review CSV has both the full generation and the decoded retrieval input. `match_lengths: false` does the original comparison and uses a separate output directory.

Edit hyperparameters in YAML. Retrieval uses unnormalized mean pooling and exact inner product. The generator and sampling settings differ from the original paper.

## Run

Query baseline and local smoke check:

```bash
python src/run.py baseline --output runs/baseline
python src/run.py smoke --config configs/smoke.yaml --output runs/smoke-check
```

Run the generation pilot on CUDA:

```bash
python src/run.py pilot --output runs/scifact --device cuda
```

Review `pilot/generation_audit.json` and `pilot/generation_review.csv` for answer leakage, topic preservation, length differences, and truncation. Tune prompts on training queries only, then evaluate:

```bash
python src/run.py test --output runs/scifact --device cuda
```

The test stage evaluates all 300 test queries against 5,183 documents.
`summary.json` reports nDCG@10, Recall@100, seed variation, and paired query-bootstrap intervals after averaging seeds; the intervals exclude seed uncertainty.

Add `--offline` to use cached models and data. Use a new output directory after changing code or settings. Data, caches, and run outputs are excluded from Git.

## Figures

![SciFact nDCG@10 and Recall@100 for raw queries, Expansion, and HyDE at matched and original text lengths](figures/scifact-length-comparison.png)

On 300 SciFact test queries, HyDE scored higher than Expansion on nDCG@10 at both matched and original text lengths. Both methods improved Recall@100 over the raw query. The whiskers show one standard deviation across three generation seeds.

Plot the raw-query baseline separately:

```bash
python src/plot_results.py runs/baseline/query
```

## TODO

- Run on jetstream2 – [https://github.com/Saipraneet/jetstream2-guide](https://github.com/Saipraneet/jetstream2-guide).
- Document SciFact results and length matching for main report.
- Retrieval optimizations – FAISS to start.

## References

[Paper](https://aclanthology.org/2023.acl-long.99.pdf)
[HyDE reference implementation](https://github.com/texttron/hyde)
[Contriever](https://github.com/facebookresearch/contriever)
[BEIR](https://github.com/beir-cellar/beir)
