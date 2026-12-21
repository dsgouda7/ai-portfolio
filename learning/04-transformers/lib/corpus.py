"""Provide a cached public-domain book and original, repeated-pattern teaching stories.

The Project Gutenberg boilerplate stripping follows the approach used by the archived context-optimizer
demo (archived/projects/context-optimizer/demo/prepare_extended_corpus.py): cut at the START/END markers,
and carry on without cutting if a marker is missing.
"""

import re
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"  # git ignores data/
CORPUS_FILE = DATA_DIR / "corpus.txt"
ALICE_URL = "https://www.gutenberg.org/cache/epub/11/pg11.txt"  # Alice's Adventures in Wonderland

_START = re.compile(r"\*{3}\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*{3}", re.IGNORECASE)
_END = re.compile(r"\*{3}\s*END OF (THE|THIS) PROJECT GUTENBERG.*?\*{3}", re.IGNORECASE)
_HEADERS = {"User-Agent": "ai-portfolio-learning/1.0 (corpus downloader)"}


def strip_gutenberg(raw):
    """Keep only the book: drop the licence text and squeeze every run of whitespace into one space."""
    start = _START.search(raw)
    if start:
        raw = raw[start.end():]
    end = _END.search(raw)
    if end:
        raw = raw[:end.start()]
    return " ".join(raw.replace("[Illustration]", "").split())


def download_text(url, path):
    """Fetch a Gutenberg book, strip it, and save it to `path`."""
    try:
        import truststore  # trust the operating system's certificates, which also works behind company proxies
        truststore.inject_into_ssl()
    except ImportError:
        pass
    request = urllib.request.Request(url, headers=_HEADERS)
    raw = urllib.request.urlopen(request, timeout=60).read().decode("utf-8-sig", errors="replace")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(strip_gutenberg(raw), encoding="utf-8")


def ensure_corpus(url=ALICE_URL, path=CORPUS_FILE):
    """Return the corpus file, downloading it first if it is not there yet."""
    path = Path(path)
    if not path.exists():  # only the first run needs the internet
        download_text(url, path)
    return path


def make_animal_stories():
    """Build original, deliberately repetitive stories for the small-model writing demo."""
    stories = []
    for animal in ["cat", "dog", "fox", "rabbit", "bear"]:
        for place in ["mat", "bed", "rug", "grass"]:
            for colour in ["red", "blue", "green", "yellow"]:
                for toy in ["ball", "toy", "box", "stick"]:
                    stories.append(
                        f"The {animal} sat on the {place}. "
                        f"It saw a {colour} {toy} near the door. "
                        f"The {animal} went to the {toy} and played with it. "
                        f"Then the {animal} went back to the {place} and fell asleep."
                    )
    return stories
