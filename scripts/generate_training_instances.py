from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.geo.city_loader import load_city_graph
from src.routing.instance import sample_instance
from src.utils.io import ensure_dir, write_pickle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default="manhattan")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--n-landmarks", type=int, default=5)
    parser.add_argument("--out-dir", default="data/training_instances")
    args = parser.parse_args()
    graph = load_city_graph(args.city)
    out_dir = ensure_dir(args.out_dir)
    for i in range(args.count):
        instance = sample_instance(args.city, args.n_landmarks, graph, seed=i)
        write_pickle(out_dir / f"{args.city}_{args.n_landmarks}_{i:05d}.pkl", instance)


if __name__ == "__main__":
    main()
