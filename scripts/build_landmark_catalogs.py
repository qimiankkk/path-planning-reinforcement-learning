from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.geo.landmark_catalog import load_landmarks


def main() -> None:
    for city in ["manhattan", "london", "beijing", "paris"]:
        print(f"{city}: {len(load_landmarks(city))} landmarks")


if __name__ == "__main__":
    main()
