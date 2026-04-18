from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    raise SystemExit(
        "Run the Streamlit app with: "
        f"{sys.executable} -m streamlit run src/ui/streamlit_app.py"
    )


if __name__ == "__main__":
    main()
