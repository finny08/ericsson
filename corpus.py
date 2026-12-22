"""Corpus manager for Ericsson. Samples stored as JSON-lines in data/corpus.jsonl.

Usage:
    python corpus.py add --label human --source "essay" [--file path | --text "..."]
    python corpus.py import-dir data/raw/human --label human --source gutenberg
    python corpus.py stats
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).parent / "data" / "corpus.jsonl"
MIN_WORDS = 40  # shorter samples carry too little signal to train on


def _hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode()).hexdigest()[:16]


def load_corpus(path: Path = DATA) -> list[dict]:
    if not path.exists():
        return []
    samples = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            samples.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{i} is not valid JSON: {e}") from e
    return samples


def add_sample(text: str, label: str, source: str, path: Path = DATA) -> dict:
    if label not in ("human", "ai"):
        raise ValueError(f"label must be 'human' or 'ai', got {label!r}")
    text = text.strip()
    if len(text.split()) < MIN_WORDS:
        raise ValueError(f"sample too short (<{MIN_WORDS} words)")
    h = _hash(text)
    if any(s["id"] == h for s in load_corpus(path)):
        raise ValueError("duplicate sample (same text already in corpus)")
    sample = {
        "id": h,
        "label": label,
        "source": source,
        "added_at": datetime.now(timezone.utc).isoformat(),
        "n_words": len(text.split()),
        "text": text,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    return sample


def chunk_text(text: str, target_words: int = 250) -> list[str]:
    """Split a long document into paragraph-aligned chunks of ~target_words."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current, count = [], [], 0
    for p in paras:
        current.append(p)
        count += len(p.split())
        if count >= target_words:
            chunks.append("\n\n".join(current))
            current, count = [], 0
    if count >= MIN_WORDS:
        chunks.append("\n\n".join(current))
    return chunks


def import_dir(directory: str, label: str, source: str, path: Path = DATA) -> tuple[int, int]:
    added = skipped = 0
    for file in sorted(Path(directory).glob("*.txt")):
        for chunk in chunk_text(file.read_text(encoding="utf-8", errors="replace")):
            try:
                add_sample(chunk, label, f"{source}:{file.name}", path)
                added += 1
            except ValueError:
                skipped += 1
    return added, skipped


def stats(path: Path = DATA) -> dict:
    samples = load_corpus(path)
    out: dict = {"total": len(samples)}
    for label in ("human", "ai"):
        subset = [s for s in samples if s["label"] == label]
        out[label] = {
            "count": len(subset),
            "avg_words": round(sum(s["n_words"] for s in subset) / len(subset), 1)
            if subset else 0,
            "sources": sorted({s["source"].split(":")[0] for s in subset}),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="corpus", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("add")
    pa.add_argument("--label", required=True, choices=["human", "ai"])
    pa.add_argument("--source", required=True)
    g = pa.add_mutually_exclusive_group(required=True)
    g.add_argument("--file")
    g.add_argument("--text")

    pi = sub.add_parser("import-dir")
    pi.add_argument("directory")
    pi.add_argument("--label", required=True, choices=["human", "ai"])
    pi.add_argument("--source", required=True)

    sub.add_parser("stats")

    args = p.parse_args(argv)
    try:
        if args.cmd == "add":
            text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
            s = add_sample(text, args.label, args.source)
            print(f"added {s['id']} ({s['n_words']} words, {s['label']})")
        elif args.cmd == "import-dir":
            added, skipped = import_dir(args.directory, args.label, args.source)
            print(f"imported {added}, skipped {skipped} (short/duplicate)")
        elif args.cmd == "stats":
            print(json.dumps(stats(), indent=2))
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
