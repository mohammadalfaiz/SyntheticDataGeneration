# Synthetic Data Generation

Synthetic linear structural causal model datasets and the code used to generate,
validate, and explore them. This repository includes 72 datasets and eight shared
ground-truth DAG adjacency matrices. Generated analysis results are excluded.

## Dataset configurations

| Setting | Values |
|---|---|
| Graph structure | ER1, ER4, SF1, SF4 |
| Nodes | 25, 50 |
| Samples | 500, 1000, 2000 |
| Noise | Gaussian, Laplace, Uniform |
| Seed | 0 |

ER graphs use expected edges per node of 1 or 4. SF graphs use preferential
attachment with 1 or 4 attachments, then orient edges as a DAG. Edge weights
are sampled in the range 0.5 to 2.0.

Files are stored under `datasets/`:

- `data_ER1_25_500_gaussian.npy`: a sample-by-node NumPy array.
- `dag_ER1_25.npy`: a binary adjacency matrix; `dag[i, j] = 1` means i → j.

All sample sizes and noise distributions for a graph structure/node count use
the same weighted DAG. The graph RNG starts at seed 0 and advances in generator
loop order. Noise streams use seed components identifying graph, size, and noise.
Each 500- or 1000-row dataset is an exact prefix of its 2000-row dataset.
Internal standardization occurs during generation using the 2000-row values;
smaller prefixes are not standardized again. Gaussian and Uniform data use the
iSCM sampler; Laplace uses equivalent node-by-node generation with unit-variance
noise. Only binary DAG matrices are saved; weights can be reconstructed using
the seeded generator, as checked by `validate_data.py`.

## Setup and use

Use Python 3.10 or newer. Run commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B validate_data.py
```

`validate_data.py` reads the supplied files without changing them. It checks all
72 shapes, finite values, DAG properties, graph edge counts, exact nested
prefixes, standardization, and agreement with the seeded weighted mechanisms.

To create exploratory figures and summary tables locally:

```bash
python3 -B analyze_data.py
```

Outputs go to the ignored `results/` directory and are not committed here.

`generate_data.py` is included for reproducibility. Running it from the root
writes the dataset files and replaces matching existing files:

```bash
python3 -B generate_data.py
```

Legacy datasets, analysis outputs, Python caches, and local installation metadata
are intentionally excluded. No datasets were regenerated during this upload.

## Bundled dependency

`iscm/` contains the source and tests of
[iSCM](https://github.com/werkaaa/iscm), based on upstream commit
`8b1f7da47e413329f35cedee2ba5be916aa5c6bd`, copied from the local project.
Its original MIT license and README are retained in `iscm/LICENSE` and
`iscm/README.md`. Nested Git history, notebook outputs, and installation caches
are excluded. The root requirements install this local package and the
additional analysis dependencies.
