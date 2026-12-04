#!/usr/bin/env python3
"""CLI entrypoint for the tt-text-judge skill (standard library only, Python 3.9+)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_text_judge.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
