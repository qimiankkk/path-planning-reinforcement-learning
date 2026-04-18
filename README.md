# Walking Tour RL

Given a user-selected subset of landmarks, the model learns a permutation (visit order) that minimizes total walking distance over the real street network of the selected city.

This repository is being built around a modular V1 architecture:

- deterministic geospatial preprocessing and shortest paths,
- routing environment, rewards, and debugging baselines,
- pointer-style Transformer/GRU policy for learned ordering,
- FastAPI and Streamlit entrypoints for route optimization.

## Current Build Slice

Implemented so far:

- project scaffold, configs, optional dependency groups, and cache directories,
- landmark catalogs for Manhattan, London, Beijing, and Paris,
- graph loading hooks for OSMnx-backed city graphs,
- landmark projection, snapping, distance matrices, path caches, and route geometry stitching,
- `RoutingInstance`, `RoutingEnv`, reward logic, nearest-neighbor, random, and brute-force baselines,
- Transformer/GRU encoders, pointer decoder, masked sampling, and greedy decoding,
- REINFORCE Lightning module scaffold,
- Pydantic API schemas, FastAPI app factory, and Streamlit UI scaffold,
- unit tests for the deterministic routing core and policy shapes.

## Setup

Core development dependencies:

```bash
python -m pip install -e .
```

Optional groups:

```bash
python -m pip install -e '.[geo,api,ui,train,dev]'
```

The core tests only require the base dependencies:

```bash
python -m pytest
```

## Data And Caches

Landmark catalogs live under `data/landmarks/`.

OSMnx city graph downloads are cached under `data/city_graphs/`. Training instances and per-route artifacts should be cached under `data/training_instances/` and `data/caches/`.

## Useful Commands

Download or load a city graph:

```bash
python scripts/download_city_graphs.py manhattan
```

Count bundled landmark catalogs:

```bash
python scripts/build_landmark_catalogs.py
```

Run the API after installing the API extra:

```bash
python -m uvicorn src.api.app:app --reload
```

Run the UI after installing the UI extra:

```bash
python -m streamlit run src/ui/streamlit_app.py
```
