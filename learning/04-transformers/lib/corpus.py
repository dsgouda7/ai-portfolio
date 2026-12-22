"""Provide a cached public-domain book and short Wikipedia place articles for the notebooks.

The Project Gutenberg boilerplate stripping follows the approach used by the archived context-optimizer
demo (archived/projects/context-optimizer/demo/prepare_extended_corpus.py): cut at the START/END markers,
and carry on without cutting if a marker is missing.
"""

import json
import re
import time
import urllib.error
import urllib.parse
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


PLACES_FILE = DATA_DIR / "wikipedia_places.json"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
# Short opening paragraphs of place articles: real Wikipedia text with a shared sentence pattern.
PLACE_CATEGORIES = [
    "Unincorporated communities in Ohio", "Unincorporated communities in Pennsylvania",
    "Unincorporated communities in Indiana", "Unincorporated communities in Missouri",
    "Unincorporated communities in Kentucky", "Census-designated places in Texas",
    "Census-designated places in California", "Census-designated places in Florida",
]


def _wikipedia(**params):
    """Call the Wikipedia API, waiting and retrying politely if it asks us to slow down."""
    query = urllib.parse.urlencode({"format": "json", "formatversion": 2, **params})
    request = urllib.request.Request(f"{WIKIPEDIA_API}?{query}", headers=_HEADERS)
    for attempt in range(8):
        try:
            return json.load(urllib.request.urlopen(request, timeout=30))
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("Wikipedia asked us to slow down too many times; try again in a minute.")


def download_wikipedia_places(path, categories=PLACE_CATEGORIES, per_category=120):
    """Save the opening paragraph of up to `per_category` articles from each category as JSON."""
    try:
        import truststore  # same operating-system certificates as the book download
        truststore.inject_into_ssl()
    except ImportError:
        pass
    titles = []
    for category in categories:
        members = _wikipedia(action="query", list="categorymembers", cmtitle=f"Category:{category}",
                             cmtype="page", cmlimit=per_category)["query"]["categorymembers"]
        titles += [member["title"] for member in members if member["title"] not in titles]
        time.sleep(0.5)
    articles = []
    for start in range(0, len(titles), 20):  # the API returns up to 20 intros per call
        pages = _wikipedia(action="query", prop="extracts", exintro=1, explaintext=1, exlimit=20,
                           titles="|".join(titles[start:start + 20]))["query"]["pages"]
        for page in pages:
            text = " ".join(page.get("extract", "").split())
            if len(text) > 60:  # skip empty or one-word stubs
                articles.append({"title": page["title"], "text": text})
        time.sleep(0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(articles, ensure_ascii=False, indent=0), encoding="utf-8")


def ensure_wikipedia_places(path=PLACES_FILE):
    """Return the opening paragraphs, downloading them first if needed.

    Wikipedia text is available under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
    The saved copy stays in the git-ignored data/ folder and is not redistributed with this repository.
    """
    path = Path(path)
    if not path.exists():  # only the first run needs the internet
        download_wikipedia_places(path)
    return [article["text"] for article in json.loads(path.read_text(encoding="utf-8"))]
