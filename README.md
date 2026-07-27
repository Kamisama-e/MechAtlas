# MechAtlas

MechAtlas discovers directed, lag-specific causal edges in multivariate time
series. It evaluates every `(source, target, lag)` candidate twice: once with
native features and once with a fixed graph-blind response atlas. An edge is
returned only when both matched views support it.

## Method contract

- MechAtlas directly owns the complete candidate universe and final graph.
- The response atlas changes candidate-local features only; it cannot propose
  or restore an edge.
- Benchmark identity, truth graphs, baseline predictions, and edge metadata
  are forbidden inputs to discovery.
- The output is a set of explicit `(source, target, lag)` tuples with replay
  digests and split metadata.

## Project structure

```text
src/mechatlas/
|-- method.py       # native/atlas agreement rule
|-- atlas.py        # response-atlas construction and serialization
|-- sparse.py       # sparse-group candidate evidence
|-- screening.py    # stability, global screening, confirmation
|-- shield.py       # contemporaneous shield and lag anchor
|-- encoder.py      # optional frozen-encoder adapter
|-- programs.py     # closed mechanism-program grammar
|-- twins.py        # graph-blind mechanism-twin utilities
`-- base.py, features.py, splits.py, statistics.py, types.py
```

There are no versioned packages or legacy public aliases. The public API is
`mechatlas.MechAtlas`.

## Installation

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Install `.[encoder]` only when using the optional PyTorch encoder adapter. The
external encoder implementation and checkpoint are not distributed here.

## Usage

```python
from pathlib import Path

import numpy as np

from mechatlas import MechAtlas, ResponseAtlas, default_config

data = np.load("series.npy")              # shape: [time, variables]
atlas = ResponseAtlas.load(Path("atlas.npz"))
model = MechAtlas(default_config(max_lag=2), atlas)
result = model.discover(data)

print(sorted(result.bh_predicted_edges))
```

A command-line example that reads `.npy` data and a serialized atlas is in
`examples/quickstart.py`.

## Reproducibility boundary

This repository is code-only. It contains no dataset, truth graph, checkpoint,
paper table, raw prediction, prompt, remote launcher, or private path. Obtain
external assets under their upstream licenses and identify them by SHA-256.
See `docs/reproducibility.md` for the minimal run record.

## Checks

```bash
pytest -q
ruff check .
powershell -ExecutionPolicy Bypass -File tools/audit_release.ps1
```

The implementation is released under the MIT License. Citation metadata is in
`CITATION.cff`.
