from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    raise SystemExit("Training entrypoint scaffolded. Install `.[train]` and wire a dataloader/checkpoint config.")


if __name__ == "__main__":
    main()
