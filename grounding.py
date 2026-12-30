"""Checks for generated answers. A citation is always resolved from the retrieved group."""

import re

from embeddings import embed
from guardrails import NAMES, names
from retriever import uncovered
from scraper import clean, safe_text

# Compare the surrounding limits as well as values. "Above 700" differs from "from 700".
FIGURE = re.compile(
    r"(?:(?:above|below|over|under|within|after|before|up to|at least|more than|"
    r"less than|exceeds|from|to)\s+)?(?:₹|\$)?\d+(?:[.,]\d+)*"
    r"(?:\s*%|\s+(?:days?|months?|years?|points?))?", re.I
)
NEGATIVE = re.compile(
    r"\b(?:not|no|never|cannot|without|neither|unavailable|impossible|prohibited|"
    r"exclude[ds]?|excluding|\w+n['’]t)\b", re.I
)
CONDITION = re.compile(
    r"\b(?:consent|authori[sz]ation|permission|approval|required|only if|unless|"
    r"subject to|depending on|must|mandatory|unavailable)\b", re.I
)
UNSAFE = re.compile(
    r"[@<>{}\[\]]|\b\w+\.[a-z]{2,}\b|(?:your|my) (?:\w+ ){0,3}score (?:is|of) \d|"
    r"\b(?:call|contact|message|email) (?:us|me)\b",
    re.I,
)
QUALIFIERS = re.compile(
    r"\b(?:always|never|only|must|guarantee[ds]?|immediately|instantly|automatically|"
    r"daily|weekly|monthly|annually|free|mandatory|approved|rejected|will|should|"
    r"higher|lower|increase[ds]?|decrease[ds]?|reduce[ds]?|improve[ds]?|hurt[s]?|"
    r"harm[s]?|raise[ds]?|drop[s]?|positive|negative|penalty|salary|income|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million)\b", re.I
)
LEVEL = re.compile(r"\b(?:high|medium|low|small|large|major|minor)\s+impact\b", re.I)
SPLIT = re.compile(r"(?<=[.!?])\s+")


def canonical(sentence):
    return sentence.lower().replace("’", "'").replace(", and ", " and ").rstrip(".")


def is_excerpt(text, passage):
    """A model quotation must be a contiguous set of complete source sentences."""
    quote = [canonical(s) for s in SPLIT.split(text)]
    lines = [canonical(s) for s in SPLIT.split(passage.text)]
    return any(lines[i:i + len(quote)] == quote for i in range(len(lines)))


def supported(text, passage):
    """Screen for unsafe content, changed figures and unsupported sentences."""
    if text == passage.text:
        return True
    if not (12 <= len(text) <= 650 and safe_text(text)):
        return False
    if set(names(text)) - {passage.bureau}:
        return False
    source = passage.text.lower()
    original = SPLIT.split(source)
    sentences = SPLIT.split(text)
    if len(sentences) > 2 or re.match(r"^(?:yes|no)\b", text, re.I):
        return False
    # A summary that omits a consent clause or reverses availability can still
    # have high cosine similarity. Require the original wording for such clauses.
    answer_lines = {canonical(s) for s in sentences}
    if any(
        (CONDITION.search(s) or NEGATIVE.search(s)) and canonical(s) not in answer_lines
        for s in original
    ):
        return False
    # A sentence copied from the validated passage may contain an official email address.
    quoted = {canonical(s) for s in original}
    rewritten = [s for s in sentences if canonical(s) not in quoted]
    if not rewritten:
        return is_excerpt(text, passage)
    if any(UNSAFE.search(s) or LEVEL.search(s) or CONDITION.search(s) for s in rewritten):
        return False
    if re.search(r"\b(can|could|may|might|possible)\b", source) and not re.search(
        r"\b(can|could|may|might|possible)\b", text, re.I
    ):
        return False
    for pattern in (FIGURE, QUALIFIERS):
        if set(pattern.findall(text.lower())) - set(pattern.findall(source)):
            return False
    if bool(NEGATIVE.search(text)) != bool(NEGATIVE.search(source)):
        return False
    if uncovered(NAMES.sub("", text), source) - {
        "show", "list", "track", "summarise", "summarize", "summary", "include",
        "contain", "document", "person", "describe", "known", "called", "including",
        "individual", "detailed",
    }:
        return False
    # Check each sentence separately so an unrelated addition cannot hide in a good answer.
    vectors = embed([*rewritten, passage.text, *original])
    matches = vectors[:len(rewritten)] @ vectors[len(rewritten):].T
    return bool((matches.max(axis=1) >= 0.65).all())


def check_summary(value, pool):
    """Only accept a precise reference into this bureau's validated evidence."""
    if not isinstance(value, dict) or set(value) != {"source_id", "text"}:
        return None
    index, text = value["source_id"], value["text"]
    if type(index) is not int or not 1 <= index <= len(pool) or not isinstance(text, str):
        return None
    passage = pool[index - 1]
    text = clean(text)
    if supported(text, passage):
        return text, passage
    return None
