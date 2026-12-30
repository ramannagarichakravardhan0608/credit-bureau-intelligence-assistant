"""Build atomic, per-bureau NumPy indexes from reviewed summaries and opt-in updates."""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from config import BUREAUS, DATA, MODEL, ROOT, enabled_bureaus, manifest, validate_url
from embeddings import embed
from scraper import Collector, MAX_BYTES, clean, parse_document, safe_text


@dataclass(frozen=True)
class Passage:
    source: str
    bureau: str
    url: str
    title: str
    retrieved: str
    heading: str
    text: str
    origin: str

    def valid(self, records):
        entry = records.get(self.source)
        if not entry or self.bureau != entry["bureau"] or self.url != entry["url"]:
            return False
        validate_url(self.url, self.bureau)
        return all(safe_text(t) for t in (self.title, self.heading, self.text))


def chunks(blocks, limit=95, overlap=18):
    """Keep FAQ headings with their answers. Overlap long paragraphs by sentence."""
    heading = "Credit information"
    for raw in blocks:
        block = clean(raw)
        if not safe_text(block):
            continue
        if len(block) < 180 and (
            block.endswith("?") or (len(block) < 60 and block[-1] not in ".!")
        ):
            heading = block
            continue
        question, marker, rest = block.partition("? ")
        if marker and len(question) < 155:
            heading, block = question + "?", rest
        window = []
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", block):
            words = sentence.split()
            if len(window) + len(words) > limit and window:
                yield heading, " ".join(window)
                # Repeat the final sentence if it fits, otherwise use a word overlap.
                tail = re.split(r"(?<=[.!?])\s+", " ".join(window))[-1].split()
                window = tail if len(tail) <= overlap else window[-overlap:]
                if len(window) + len(words) > limit and len(words) <= limit:
                    window = []
            window.extend(words)
            while len(window) > limit:
                yield heading, " ".join(window[:limit])
                window = window[limit - overlap :]
        if len(window) >= 4:
            yield heading, " ".join(window)


def updated(entry, title, blocks, retrieved, origin):
    pairs = list(dict.fromkeys(chunks(blocks)))
    if not pairs or len(pairs) > 1500 or not safe_text(title):
        raise ValueError("No usable text or excessive content. Review manually.")
    return {
        "url": entry["url"],
        "title": title,
        "retrieved": retrieved,
        "origin": origin,
        "blocks": pairs,
    }


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        write(handle)
    temp.replace(path)


def build(bureau, *, updates=None, data=DATA):
    # Index every reviewed page. SOURCE_SCOPE is applied on load, so changing it needs no rebuild.
    records = manifest("domains")
    base = json.loads((ROOT / "snapshot.json").read_text(encoding="utf-8"))
    seen, rows = set(), []
    for key, entry in records.items():
        if entry["bureau"] != bureau:
            continue
        saved = data / "updates" / (key + ".json")
        doc = (updates or {}).get(key)
        if not doc:
            doc = json.loads(saved.read_text()) if saved.exists() else base.get(key)
        if not doc or doc["url"] != entry["url"]:
            continue
        date.fromisoformat(doc["retrieved"])
        for heading, text in doc.get("blocks") or doc["passages"].items():
            row = Passage(
                key,
                bureau,
                doc["url"],
                doc.get("title", entry["title"]),
                doc["retrieved"],
                clean(heading),
                clean(text),
                doc.get("origin", "summary"),
            )
            fingerprint = re.sub(r"\W+", "", row.text.casefold())
            if fingerprint not in seen and row.valid(records):
                rows.append(row)
                seen.add(fingerprint)
    if not rows:
        raise ValueError(f"No approved passages available for {bureau}")
    matrix = embed([r.heading + " " + r.text for r in rows])
    metadata = json.dumps([asdict(r) for r in rows], ensure_ascii=False)
    for key, doc in (updates or {}).items():
        if records[key]["bureau"] == bureau:
            atomic(data / "updates" / (key + ".json"), lambda f: f.write(json.dumps(doc).encode()))
    atomic(
        data / (bureau + ".npz"),
        lambda f: np.savez_compressed(f, model=MODEL, rows=metadata, vectors=matrix),
    )
    print(f"{bureau}: {len(rows)} passages from {len({r.source for r in rows})} sources")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bureau", choices=BUREAUS)
    parser.add_argument("--source", help="One enabled ID in sources.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="Try permitted public downloads")
    mode.add_argument("--manual", type=Path, help="Permitted PDF, HTML or TXT for --source")
    parser.add_argument(
        "--retrieved", type=date.fromisoformat, help="Manual retrieval date YYYY-MM-DD"
    )
    args = parser.parse_args()
    records, active = manifest(), enabled_bureaus()
    if args.source:
        entry = records.get(args.source)
        if not entry or (args.bureau and args.bureau != entry["bureau"]):
            hint = " (outside SOURCE_SCOPE=pdf)" if args.source in manifest("domains") else ""
            parser.error("Unknown, disabled or mismatched source" + hint)
        args.bureau = entry["bureau"]
    if args.bureau and args.bureau not in active:
        parser.error("Bureau disabled")
    today = datetime.now(timezone.utc).date()
    updates = {}
    if args.manual:
        if not args.source or not args.retrieved or args.retrieved > today:
            parser.error("Set --source and a valid non-future --retrieved date")
        if args.manual.stat().st_size > MAX_BYTES:
            parser.error("Manual file too large")
        title, blocks = parse_document(
            args.manual.read_bytes(), args.manual.suffix[1:].lower(), entry["title"]
        )
        updates[args.source] = updated(entry, title, blocks, str(args.retrieved), "manual")
    if args.fetch:
        crawler = Collector()
        for key, entry in records.items():
            if (
                entry["bureau"] not in active
                or (args.source and args.source != key)
                or (args.bureau and args.bureau != entry["bureau"])
            ):
                continue
            try:
                final, title, blocks = crawler.fetch(entry)
                if final != entry["url"]:
                    raise ValueError("Review changed URL before adding it to the manifest")
                updates[key] = updated(entry, title, blocks, str(today), "public download")
                print(key, "download accepted")
            except Exception as exc:
                # One blocked page must not erase the prior snapshot or stop the job.
                reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                print(f"{key}: skipped ({reason[:100]})")
    for bureau in ([args.bureau] if args.bureau else active):
        build(bureau, updates=updates)


if __name__ == "__main__":
    main()
