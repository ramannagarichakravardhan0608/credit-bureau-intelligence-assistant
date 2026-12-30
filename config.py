"""Configuration, manifest and the shared URL trust boundary."""

import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
KEY_PATTERN = r"(?:\bAIza[\w-]{20,}|\bAQ\.[\w.-]{20,}|\bhf_\w+)"
MISSING = "I couldn't verify this information from the four approved credit bureau websites."
UNRELATED = "You entered an unrelated question."
# The exact links printed in the assessment PDF. SOURCE_SCOPE=pdf answers from these only.
PDF_URLS = frozenset(
    {
        "https://www.cibil.com/contact-us-faq",
        "https://www.experian.in/consumer/faq",
        "https://www.equifax.co.in/help/",
        "https://cir.crifhighmark.com/Inquiry/B2C/disputeMain.action",
        "https://www.crifhighmark.com/media/6698/dispute-workflow-chart.pdf",
        "https://www.crifhighmark.com/blog/rebuild-credit-score",
    }
)
BUREAUS = {
    "cibil": "TransUnion CIBIL",
    "experian": "Experian India",
    "equifax": "Equifax India",
    "crif": "CRIF High Mark",
}
HOSTS = {
    "cibil": {"www.cibil.com", "cibil.com"},
    "experian": {"www.experian.in", "experian.in"},
    "equifax": {"www.equifax.co.in", "equifax.co.in"},
    "crif": {"www.crifhighmark.com", "crifhighmark.com", "cir.crifhighmark.com"},
}


def settings():
    # Keep the provider token out of the embedding download and crawler.
    keys = {
        "GEMINI_MODEL",
        "HF_LOCAL_FALLBACK",
        "DISABLED_BUREAUS",
        "SOURCE_SCOPE",
        "INPUT_USD_PER_MILLION",
        "OUTPUT_USD_PER_MILLION",
        "INR_PER_USD",
    }
    local = dotenv_values(ROOT / ".env", interpolate=False)
    result = {key: (os.environ.get(key, local.get(key)) or "").strip() for key in keys}
    # A process override, even when empty, can force offline operation during tests.
    key = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY"))
    if key is None:
        key = local.get("GEMINI_API_KEY") or local.get("GOOGLE_API_KEY") or ""
    key = key.strip()
    result["GEMINI_API_KEY"] = "" if key.startswith("hf_") else key
    model = result["GEMINI_MODEL"] or DEFAULT_GEMINI_MODEL
    if not re.fullmatch(r"gemini-[A-Za-z0-9.-]{1,80}", model):
        raise ValueError("Set GEMINI_MODEL to a Gemini model ID in .env.")
    result["GEMINI_MODEL"] = model
    result["HF_LOCAL_FALLBACK"] = result["HF_LOCAL_FALLBACK"] or "1"
    return result


def source_scope():
    """domains: every reviewed page on the four sites. pdf: only the URLs printed in the brief."""
    scope = settings()["SOURCE_SCOPE"].lower() or "domains"
    if scope not in ("pdf", "domains"):
        raise ValueError("SOURCE_SCOPE must be pdf or domains")
    return scope


def enabled_bureaus():
    disabled = {s.strip().lower() for s in settings()["DISABLED_BUREAUS"].split(",")} - {""}
    if disabled - BUREAUS.keys():
        raise ValueError("Unknown DISABLED_BUREAUS entry")
    return tuple(b for b in BUREAUS if b not in disabled)


def phrasings():
    """Other ways people ask what a passage answers: {source: {heading: [question]}}.

    Retrieval aids only. They are never shown, cited or sent to a model as evidence."""
    return json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))


def validate_url(url, bureau):
    """Only public, simple paths. No loose suffix checks, ports, credentials or sessions."""
    if not isinstance(url, str) or not re.fullmatch(
        r"https://[a-z0-9.-]+(?:/[a-zA-Z0-9_./~-]*)?", url
    ):
        raise ValueError("Unsafe source URL")
    parts = urlsplit(url)
    if (
        parts.netloc not in HOSTS.get(bureau, ())
        or "//" in parts.path
        or set(parts.path.split("/")) & {".", ".."}
        or re.search(r"/(login|logout|signin|account|admin|api)(?:[./]|$)", parts.path, re.I)
    ):
        raise ValueError("Source outside approved public scope")
    return url


def manifest(scope=None):
    """Enabled sources in scope. Retrieval and citation checks both go through this filter."""
    scope = scope or source_scope()
    records = {}
    for item in json.loads((ROOT / "sources.json").read_text(encoding="utf-8")):
        key = item["id"]
        if not re.fullmatch(r"[a-z0-9_-]+", key) or key in records:
            raise ValueError("Invalid or duplicate source identifier")
        validate_url(item["url"], item["bureau"])
        if item.get("enabled", True) and (scope == "domains" or item["url"] in PDF_URLS):
            records[key] = item
    return records
