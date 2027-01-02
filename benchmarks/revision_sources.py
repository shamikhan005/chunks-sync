"""Load a pinned corpus of Wikipedia and GitHub revisions, verifying each snapshot."""

import csv
import hashlib
import itertools
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "revisions/sources.csv"
DATA = HERE / "data/revisions"
AGENT = "chunks-sync-benchmark/1.0 (https://github.com/shamikhan005/chunks-sync)"


def histories(manifest=MANIFEST):
    grouped = defaultdict(list)
    with manifest.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            kind = row["source"]
            pattern = {"wikipedia": r"[0-9]+", "github": r"[0-9a-f]{40}"}.get(kind)
            if not pattern or not re.fullmatch(pattern, row["revision"]):
                raise ValueError(f"Invalid source or revision: {row}")
            if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
                raise ValueError("Invalid SHA-256 digest")
            grouped[kind, row["document"]].append(row)
    if not grouped:
        raise ValueError("Empty revision manifest")
    for key, rows in grouped.items():
        if any(a["utc"] > b["utc"] for a, b in itertools.pairwise(rows)):
            raise ValueError(f"Out-of-order revisions for {key}")
        if len(rows) < 2 or len({r["revision"] for r in rows}) != len(rows):
            raise ValueError(f"Expected multiple distinct revisions for {key}")
    return grouped


def _get(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=60) as response:
                return response.read()
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or (
                isinstance(exc, HTTPError) and exc.code not in {429, 500, 502, 503, 504}
            ):
                raise
            time.sleep(5 * (attempt + 1))


def _verified(row, content):
    if hashlib.sha256(content).hexdigest() != row["sha256"]:
        raise ValueError(f"Checksum mismatch for {row['document']} at {row['revision']}")
    return content


def _wiki(rows):
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "prop": "revisions",
        "revids": "|".join(r["revision"] for r in rows),
        "rvprop": "ids|content",
        "rvslots": "main",
    }
    response = json.loads(_get("https://en.wikipedia.org/w/api.php?" + urlencode(params)))
    if "error" in response:
        raise ValueError(response["error"])
    return {
        str(rev["revid"]): rev["slots"]["main"]["content"].encode("utf-8")
        for page in response["query"]["pages"]
        for rev in page["revisions"]
    }


def load_history(rows, directory=DATA, *, download=False):
    """Require exact bytes. Missing or corrupt versions must never shorten a replay."""
    if download:
        directory.mkdir(parents=True, exist_ok=True)
    wiki = None
    snapshots = []
    for row in rows:
        path = directory / row["sha256"]
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing snapshot {path}. Run with --download first.")
            rev = row["revision"]
            if row["source"] == "github":
                owner, repo, filename = row["document"].split("/", 2)
                content = _get(
                    f"https://raw.githubusercontent.com/{quote(owner)}/{quote(repo)}/{rev}/{quote(filename)}"
                )
            else:
                if wiki is None:
                    wiki = _wiki(rows)
                    time.sleep(1)
                content = wiki[rev]
            path.write_bytes(_verified(row, content))
        snapshots.append(_verified(row, path.read_bytes()).decode("utf-8"))
    return snapshots
