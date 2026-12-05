# Reproducibility record

For each run, retain these items outside the public repository:

1. code revision and Python dependency lock
2. input-data SHA-256, source URL, and license
3. serialized response-atlas SHA-256 and encoder SHA-256
4. unified discovery configuration and random seeds
5. output SHA-256, candidate count, split boundaries, and metric definition

MechAtlas discovery consumes only the observed time series and a fixed response
atlas under one unified configuration across all datasets. Truth graphs and
baseline outputs are evaluation-only data and must not enter model construction
or inference.
