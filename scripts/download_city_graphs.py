from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import logging

from src.geo.city_loader import load_city_graph


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("city", choices=["manhattan", "london", "beijing", "paris"])
    args = parser.parse_args()
    graph = load_city_graph(args.city)
    print(f"Loaded {args.city}: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")


if __name__ == "__main__":
    main()
