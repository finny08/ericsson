"""Bulk-import your own writing from my_essays.txt (pieces separated by ---).

my_essays.txt is gitignored, so personal writing stays on your machine.

    python3 import_essays.py [--label human] [--source my-essay]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from corpus import add_sample

ESSAYS = Path(__file__).parent / "my_essays.txt"
PLACEHOLDER = "replacing this placeholder"


def pieces(raw: str) -> list[str]:
    out = []
    for block in raw.split("\n---"):
        lines = [ln for ln in block.splitlines() if not ln.lstrip().startswith("#")]
        text = "\n".join(lines).strip().strip("-").strip()
        if text and PLACEHOLDER not in text:
            out.append(text)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", default="human", choices=["human", "ai"])
    p.add_argument("--source", default="my-essay")
    args = p.parse_args()

    if not ESSAYS.exists():
        print(f"error: {ESSAYS} not found", file=sys.stderr)
        return 1
    found = pieces(ESSAYS.read_text(encoding="utf-8"))
    if not found:
        print("No essays found — did you replace the placeholder text?", file=sys.stderr)
        return 1

    added = 0
    for i, text in enumerate(found, 1):
        try:
            s = add_sample(text, args.label, args.source)
            print(f"  [{i}] added {s['id']} ({s['n_words']} words)")
            added += 1
        except ValueError as e:
            print(f"  [{i}] skipped: {e}")
    print(f"done: {added}/{len(found)} imported. Check totals with: python3 corpus.py stats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
