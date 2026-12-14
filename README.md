# HyDE Replication

This project investigates whether HyDE's retrieval gains come from hypothetical answer content or simply from query expansion. We use the same SciFact corpus and retriever as in the paper. All three generated methods average the original query embedding with the generated-text embedding. We compare raw queries, query expansion, neutral study descriptions, and hypothetical passages with Contriever.

## Setup

Use Python 3.11 or newer (I tested on 3.12). Run commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python src/run.py download
```

## Configuration

- `configs/scifact.yaml`: pinned Contriever and Qwen2.5-7B-Instruct revisions with 10 pilot queries and three generation seeds.
- `configs/scifact-mlx.yaml`: Qwen3-4B-Instruct 4-bit.
- `configs/smoke.yaml`: Qwen2.5-0.5B-Instruct and three training queries for local checks.

With `include_neutral: true`, the model also describes a study without reporting findings. If you want to reproduce the original Expansion and HyDE comparison, set it to `false`.

With `match_lengths: true`, generated texts for each query and sample share the shortest token count, and we cap it at the encoder limit. The original query keeps its standard encoder limit. The review CSV has both the full generation and the decoded retrieval input. You can use a separate output directory for `match_lengths: false`.

Hyperparameters can be edited in the YAML file. For retrieval, it uses unnormalized mean pooling and exact inner product. The generator and sampling settings differ from the original paper since InstructGPT is no longer available, so we used Qwen in its place. Our controlled experiments use one generated passage per query and three independent generation seeds.

## Run

The pipeline detects which device you have automatically and downloads the appropriate model from the YAML file.

- **NVIDIA GPU** — Use a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/). It should say `Device: cuda` at startup.
- **Apple Silicon** — native arm64 Python for MPS. Only the optional Qwen3 comparison below uses MLX.
- **CPU** — Start with the smoke test. The full 7B run is slow and memory-intensive, so it might not be feasible on your computer.

```bash
python src/run.py baseline --output runs/baseline
python src/run.py smoke --config configs/smoke.yaml --output runs/smoke-check
```

Run the generation pilot.

```bash
python src/run.py pilot --output runs/scifact
```

Review `generation_audit.json` and `generation_review.csv` in `runs/scifact/pilot/` for answer leakage, topic preservation, length differences, and truncation. Tune prompts on training queries only, then evaluate on the test split.

```bash
python src/run.py test --output runs/scifact
```

The test stage evaluates all 300 test queries against 5,183 documents.
`summary.json` reports nDCG@10, Recall@100, seed variation, and paired query-bootstrap intervals after averaging seeds. The intervals exclude seed uncertainty.

Add `--offline` to use cached models and data. Use a new output directory after changing code or settings. Data, caches, and run outputs are excluded from Git.

### Additional Qwen3 comparison on Apple Silicon

Run the same experiment with MLX. After both test runs, compare the generators at a shared token count.

```bash
python -m pip install mlx-lm==0.29.1 mlx==0.32.4
python src/run.py pilot --config configs/scifact-mlx.yaml --output runs/scifact-mlx
python src/run.py test --config configs/scifact-mlx.yaml --output runs/scifact-mlx
python src/compare.py runs/scifact runs/scifact-mlx --output runs/shared.json
python src/plot_comparison.py runs/shared.json
```

## Figures

![SciFact nDCG@10 and Recall@100 for raw queries, Expansion, and HyDE at matched and original text lengths](figures/scifact-length-comparison.png)

On 300 SciFact test queries, HyDE scored higher than Expansion on nDCG@10 at both matched and original text lengths. Both methods improved Recall@100 over the raw query. The whiskers show one standard deviation across the three generation seeds.

If you want to plot the raw-query baseline separately:

```bash
python src/plot_results.py runs/baseline/query
```

### Neutral passages and generator comparison

![Paired nDCG@10 differences within and across generators](figures/scifact-neutral-comparison.png)

From this, the neutral passages scored higher than Expansion on nDCG@10 with both generators. The 95% intervals include zero for HyDE versus Neutral and for each comparison between generators at a shared length.

## References

[Paper](https://aclanthology.org/2023.acl-long.99.pdf)
[HyDE reference implementation](https://github.com/texttron/hyde)
[Contriever](https://github.com/facebookresearch/contriever)
[BEIR](https://github.com/beir-cellar/beir)
