"""Download public-domain human writing from Project Gutenberg and import it.
Needs network access:

    python get_human_data.py
"""
from pathlib import Path
from urllib.request import urlopen

from corpus import import_dir

# Varied styles/eras/genres — extend freely. (id, name)
# Genre spread matters: novels alone teach the model "human = 19th-century fiction".
BOOKS = [
    # fiction
    (1342, "austen_pride"), (11, "carroll_alice"), (2701, "melville_moby"),
    (84, "shelley_frankenstein"), (76, "twain_huck"), (98, "dickens_two_cities"),
    (174, "wilde_dorian"), (1661, "doyle_sherlock"),
    # short stories
    (2776, "ohenry_four_million"), (1289, "chekhov_stories"),
    # essays / nonfiction / memoir
    (205, "thoreau_walden"), (2944, "emerson_essays"),
    (23, "douglass_narrative"), (1404, "federalist_papers"),
    # humor / journalism
    (3176, "twain_innocents"),
]
RAW = Path(__file__).parent / "data" / "raw" / "human"


def strip_gutenberg_boilerplate(text: str) -> str:
    for marker in ("*** START OF", "***START OF"):
        if marker in text:
            text = text.split(marker, 1)[1].split("\n", 1)[1]
    for marker in ("*** END OF", "***END OF"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for book_id, name in BOOKS:
        out = RAW / f"{name}.txt"
        if out.exists():
            print(f"skip {name} (already downloaded)")
            continue
        print(f"fetching {name}...")
        text = None
        for url in (
            f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
            f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        ):
            try:
                text = urlopen(url).read().decode("utf-8", errors="replace")
                text = text.replace("\r\n", "\n").replace("\r", "\n")
                break
            except OSError:
                continue
        if text is None:
            print(f"  couldn't fetch {name} (id {book_id}) — skipping")
            continue
        # keep ~8k words per book so no single author dominates the corpus,
        # preserving paragraph breaks (corpus.chunk_text splits on them)
        paras, count = [], 0
        for p in strip_gutenberg_boilerplate(text).split("\n\n"):
            p = " ".join(p.split())
            if not p:
                continue
            paras.append(p)
            count += len(p.split())
            if count >= 8000:
                break
        out.write_text("\n\n".join(paras), encoding="utf-8")
    added, skipped = import_dir(RAW, "human", "gutenberg")
    print(f"imported {added} human samples ({skipped} skipped)")
    print("IMPORTANT: also add YOUR OWN writing — modern human text matters most:")
    print('  python corpus.py add --label human --source my-essay --file essay.txt')
