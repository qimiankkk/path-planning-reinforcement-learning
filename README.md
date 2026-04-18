# Walking Tour RL

Walking Tour RL is a reinforcement-learning project for planning short city walking tours. Given a city, a user-selected set of landmarks, and a fixed starting landmark, the system builds a route that visits each selected landmark once while minimizing total walking distance.

The central idea is to keep the street-network geometry deterministic and let the model learn only the landmark visit order. OpenStreetMap data provides the real walking graph and shortest-path distances. A pointer-style policy then chooses the next landmark from the remaining unvisited stops.

The current codebase is a compact research and demo implementation. It includes geospatial preprocessing, routing instances, a routing environment, baseline solvers, Transformer and GRU policy encoders, a pointer decoder, REINFORCE training logic, and a Streamlit demo app.

## Problem Setup

The app models a walking tour as an open-route ordering problem:

- The user chooses one city from `manhattan`, `london`, `beijing`, or `paris`.
- The user selects 2 to 20 landmarks from the city catalog.
- One selected landmark is fixed as the start.
- The route must visit every selected landmark exactly once.
- The route does not return to the start.
- The objective is to minimize total walking distance.

For a selected set of `N` landmarks, the geospatial layer snaps each landmark to the nearest walkable graph node and computes a deterministic shortest-path matrix:

```text
D[i, j] = shortest walking distance from landmark i to landmark j
```

The routing objective for a route `pi = [pi_0, pi_1, ..., pi_{N-1}]` with fixed start `pi_0 = start_idx` is:

```text
minimize sum_t D[pi_t, pi_{t+1}]
```

The route geometry shown on the map is stitched from shortest paths in the street graph rather than drawn as a straight line.

## RL Formulation

The learning problem is a deterministic episodic environment over one routing instance.

**State**

At step `t`, the state contains:

- the current landmark index,
- a boolean visited mask over all landmarks,
- the partial route,
- static instance data: projected coordinates and the distance matrix.

**Action**

An action is the next unvisited landmark index. Visited landmarks are masked out before sampling or greedy selection.

**Transition**

Choosing action `j` appends `j` to the route, marks it visited, updates the current index, and increments the step count.

**Reward**

Each step receives negative walking distance:

```text
r_t = -D[current, action]
```

The full episode reward is therefore the negative total route length:

```text
R = -sum_t D[route_t, route_{t+1}]
```

**Termination**

The episode ends when every selected landmark has been visited. With a fixed start, each episode has `N - 1` actions.

## Policy Model

The route policy is a pointer-style neural network implemented in `src/models/`.

The policy consumes batched landmark coordinates with shape `(B, N, 2)` and a distance matrix with shape `(B, N, N)`.

1. `CoordinateEmbedding` maps each 2D projected coordinate into `d_model`.
2. An encoder contextualizes the landmark embeddings:
   - `TransformerRouteEncoder` is the default encoder.
   - `GRURouteEncoder` is available as a comparison model and assumes a stable canonical landmark order.
3. `PointerDecoder` scores candidate next landmarks using:
   - a global route-instance embedding,
   - the embedding of the current landmark,
   - candidate landmark keys,
   - an optional standardized negative distance feature from the current landmark.
4. The decoder masks visited nodes and returns a `torch.distributions.Categorical`.
5. `RoutingPolicy.sample_tour(...)` samples or greedily decodes a full valid permutation.

Weight initialization is explicit in `src/models/weight_init.py`: linear layers use Xavier uniform, GRU recurrent weights use orthogonal initialization, and biases are zeroed.

## Training Objective

The training scaffold uses REINFORCE in `src/models/lightning_module.py`.

For each batch, the policy samples one or more tours per instance. It records log-probabilities, entropies, route lengths, and rewards. Rewards are normalized into advantages:

```text
adv = (reward - mean(reward)) / (std(reward) + 1e-8)
```

The loss is:

```text
loss = -(adv * log_prob_sum).mean() - entropy_coef * entropy.mean()
```

The module logs loss, mean reward, mean route length, entropy, and advantage standard deviation. `src/train.py` currently contains lightweight evaluation helpers for comparing a policy against nearest-neighbor routing.

## Deterministic Baselines

Baselines live in `src/routing/baselines.py` and are useful for debugging, evaluation, and fallback behavior.

- `random_route`: random valid permutation with a fixed start.
- `nearest_neighbor`: repeatedly chooses the closest unvisited landmark under `D[current, :]`.
- `brute_force_optimum`: exact open-tour solver for tiny instances, limited by default to `N <= 9`.

The Streamlit app currently uses a deterministic nearest-neighbor response over an offline straight-line demo instance. The graph-backed nearest-neighbor path is implemented in `optimize_request_nearest_neighbor(...)` and uses OSMnx graph caches when available.

## Tech Stack

Core dependencies:

- Python 3.11+
- NumPy
- pandas
- NetworkX
- PyTorch
- Pydantic
- PyYAML

Optional dependency groups:

- `geo`: OSMnx, GeoPandas, Shapely, pyproj, Folium
- `ui`: Streamlit, streamlit-folium
- `train`: Lightning
- `dev`: pytest

Install the core package:

```bash
python -m pip install -e .
```

Install everything used by the full demo and training stack:

```bash
python -m pip install -e '.[geo,ui,train,dev]'
```

## Codebase Architecture

```text
.
├── configs/
│   ├── app.yaml
│   ├── cities.yaml
│   ├── logging.yaml
│   ├── train_gru.yaml
│   └── train_transformer.yaml
├── data/
│   ├── caches/
│   ├── city_graphs/
│   ├── landmarks/
│   └── training_instances/
├── scripts/
│   ├── build_landmark_catalogs.py
│   ├── download_city_graphs.py
│   └── generate_training_instances.py
├── src/
│   ├── app.py
│   ├── settings.py
│   ├── train.py
│   ├── geo/
│   ├── models/
│   └── routing/
└── tests/
```

### `src/geo`

The geospatial layer is responsible for city graph loading, landmark catalogs, coordinate projection, nearest-node snapping, shortest-path matrices, path caches, and Folium rendering.

Key modules:

- `city_loader.py`: loads cached OSMnx GraphML files or downloads and projects a walk graph.
- `landmark_catalog.py`: reads bundled CSV landmark catalogs.
- `projection.py`: projects landmark longitude/latitude into the graph CRS.
- `snapping.py`: snaps projected landmark coordinates to nearest graph nodes.
- `distance_matrix.py`: computes Dijkstra shortest-path distances and route polylines.
- `rendering.py`: renders a route with Folium.

### `src/routing`

The routing layer defines the optimization problem independent of UI and model training.

Key modules:

- `schemas.py`: dataclasses for `Landmark`, `RoutingInstance`, and `RoutingState`.
- `instance.py`: builds and caches graph-backed routing instances.
- `env.py`: deterministic episodic environment for route construction.
- `baselines.py`: route length, random, nearest-neighbor, and brute-force solvers.
- `decode.py`: greedy and sampled policy inference helpers.

### `src/models`

The model layer implements the pointer policy.

Key modules:

- `common.py`: coordinate embedding and node-gather helpers.
- `transformer_encoder.py`: Transformer encoder with `batch_first=True`.
- `gru_encoder.py`: GRU encoder for canonicalized landmark sequences.
- `pointer_decoder.py`: masked pointer distribution over next landmarks.
- `routing_policy.py`: end-to-end encode/decode and tour sampling.
- `lightning_module.py`: REINFORCE training module.
- `weight_init.py`: initialization helpers.

### `src/app.py`

`src/app.py` contains the Streamlit app and its small request/response layer:

- Pydantic schemas for route requests and responses.
- city and landmark selection helpers.
- precomputed-instance response construction.
- straight-line offline demo instance generation.
- graph-backed nearest-neighbor optimization helper.
- Streamlit UI entrypoint.

## Data And Caching

City metadata is configured in `configs/cities.yaml`.

Landmark catalogs are CSV files in `data/landmarks/` with:

```text
landmark_id, city, name, lat, lon, category, description
```

OSMnx graph downloads are cached as GraphML files in `data/city_graphs/`.

Per-instance route artifacts are cached in `data/caches/` using a hash of city, landmark ids, and start index. Generated training instances can be stored in `data/training_instances/`.

## Usage

Run tests:

```bash
python -m pytest
```

List bundled landmark counts:

```bash
python scripts/build_landmark_catalogs.py
```

Download or load a city graph:

```bash
python scripts/download_city_graphs.py manhattan
```

Generate cached training instances:

```bash
python scripts/generate_training_instances.py --city manhattan --count 100 --n-landmarks 5
```

Run the Streamlit app:

```bash
python -m streamlit run src/app.py
```

## Current Status

Implemented:

- typed routing data structures,
- deterministic routing environment,
- core geospatial preprocessing functions,
- OSMnx graph loading and caching hooks,
- city landmark catalogs,
- nearest-neighbor, random, and brute-force baselines,
- Transformer and GRU policy encoders,
- pointer decoder with visited-node masking,
- greedy and stochastic tour decoding,
- REINFORCE Lightning training module,
- Streamlit UI scaffold,
- tests for geospatial utilities, environment behavior, baselines, decoding, model shapes, and app response formatting.

Still to wire for a full end-to-end RL product:

- checkpoint loading in the Streamlit route flow,
- graph-backed route optimization as the default UI path,
- production training dataset and dataloader,
- evaluation scripts that load checkpoints and cached instances,
- richer landmark catalogs,
- route-quality comparisons in the UI beyond nearest-neighbor metrics.

## Design Notes

The project deliberately separates learned ordering from deterministic geometry. The policy does not learn a street network and does not estimate walking paths. It only chooses the order in which landmarks should be visited. All real costs come from the shortest-path matrix, and all rendered geometries come from graph paths.

This separation keeps the learning problem small and testable while preserving realistic route distances for the product experience.
