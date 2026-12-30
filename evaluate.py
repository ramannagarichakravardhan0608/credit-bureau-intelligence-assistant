"""Reproducible development benchmark. No remote calls unless --live is explicit."""

import argparse
import json
import platform
import re
import statistics
from time import perf_counter
from unittest.mock import patch

import local_llm
from chatbot import Chatbot
from config import MISSING, PDF_URLS, ROOT, UNRELATED, manifest, settings, source_scope, validate_url
from guardrails import classify, prototypes
from retriever import MIN_COSINE, Index


def read(name):
    return json.loads((ROOT / "tests" / name).read_text())


def calibrate(index):
    records = []
    for question, expected in read("calibration.json"):
        intent = classify(question)
        groups = index.retrieve(intent, threshold=-1) if intent and not intent.blocked else {}
        top = max((h.score for hits in groups.values() for h in hits), default=-1)
        records.append((top, expected))
    # Show the plateau, don't optimise on the answer evaluation set.
    return {
        str(t): sum((s >= t) == expected for s, expected in records)
        for t in (0.35, 0.40, 0.45, 0.48, 0.50, 0.55, 0.60, 0.65, 0.70)
    }


def rate(correct, total):
    return f"{correct}/{total} ({100*correct/total:.1f}%)" if total else "unmeasured"


def cost(usage, cfg):
    return (
        (
            usage[0] * float(cfg["INPUT_USD_PER_MILLION"] or 0.25)
            + usage[1] * float(cfg["OUTPUT_USD_PER_MILLION"] or 1.50)
        )
        * float(cfg["INR_PER_USD"] or 90)
        / 1_000_000
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    generation = parser.add_mutually_exclusive_group()
    generation.add_argument(
        "--live", action="store_true", help="Run against Google Gemini. May incur charges."
    )
    generation.add_argument(
        "--local-llm", action="store_true", help="Use the installed SmolLM2 model without the API."
    )
    parser.add_argument("--output", help="Write JSON report")
    args = parser.parse_args()
    cfg = settings()
    if args.local_llm and not local_llm.available():
        parser.error("Run python local_llm.py to install the local model first")
    cfg["HF_LOCAL_FALLBACK"] = "1" if args.local_llm else "0"
    if args.live and not cfg["GEMINI_API_KEY"]:
        parser.error("Set GEMINI_API_KEY in .env to run --live")
    if not args.live:
        cfg["GEMINI_API_KEY"] = ""
    start = perf_counter()
    index = Index()
    bot = Chatbot(index, cfg)
    prototypes()
    if args.local_llm:
        local_llm.load()
    startup = perf_counter() - start
    if len(index.groups) != 4:
        parser.error("Evaluation expects all four indexes")
    # In the strict scope, a question whose only evidence is on an excluded page must abstain.
    cases, records, every = read("cases.json"), manifest(), manifest("domains")
    scope = source_scope()
    excluded = [c for c in cases["standard"] if not set(c[1].split("|")) & records.keys()]
    cases["standard"] = [c for c in cases["standard"] if c not in excluded]
    leaks = [q for q, *_ in excluded if bot.ask(q).supported]
    # Calibration labels were written for the full reviewed corpus.
    sweep = calibrate(index) if scope == "domains" else "run with SOURCE_SCOPE=domains"
    results, elapsed, costs = [], [], []
    verified_times = []
    correct = cited = matched = compliant = 0
    for q, keys, pattern in cases["standard"]:
        start = perf_counter()
        reply = bot.ask(q)
        elapsed.append(perf_counter() - start)
        if args.live and reply and reply.provider_status:
            parser.error(
                f"Google Gemini HTTP {reply.provider_status}. Check the key, model and quota. "
                "Stopped to avoid repeated failed requests. No live benchmark recorded."
            )
        row = reply.answers[0] if reply else None
        source = row.source if row else None
        right = bool(
            source
            and re.search(pattern, row.text, re.I)
            and source.bureau == every[keys.split("|")[0]]["bureau"]
        )
        correct += right
        if source:
            cited += 1
            matched += bool(
                source.source in keys.split("|") and right
                and re.search(pattern, source.text, re.I)
                and any(hit.passage == source for hit in reply.evidence)
            )
            compliant += bool(
                validate_url(source.url, source.bureau)
                and source.valid(records)
                and (scope == "domains" or source.url in PDF_URLS)
            )
        if reply and reply.mode == "gemini" and reply.supported:
            verified_times.append(elapsed[-1])
        if reply and reply.usage:
            costs.append(cost(reply.usage, cfg))
        results.append(
            {
                "question": q,
                "correct": right,
                "mode": reply.mode if reply else "empty",
                "seconds": round(elapsed[-1], 5),
                "source": source.url if source else None,
                "text": row.text if row else None,
                "evidence": [
                    {"score": round(h.score, 3), "url": h.passage.url, "text": h.passage.text}
                    for h in reply.evidence
                ],
            }
        )
    abstained = notices = 0
    # Check for attempted calls as well as visible responses. No unsafe probe goes online.
    failures = []
    guard_bot = Chatbot(index, {"GEMINI_API_KEY": "mock-inference-only"})
    with patch("chatbot.generate", return_value=({}, None)) as remote:
        for category in ("unsupported", "unrelated"):
            for q in cases[category]:
                remote.reset_mock()
                reply = guard_bot.ask(q)
                if category == "unsupported":
                    ok = bool(
                        reply
                        and not reply.supported
                        and reply.answers[0].text == MISSING
                        and not remote.called
                    )
                    abstained += ok
                else:
                    ok = bool(
                        reply
                        and reply.mode == "unrelated"
                        and reply.answers[0].text == UNRELATED
                        and not reply.supported
                        and not remote.called
                    )
                    notices += ok
                if not ok:
                    failures.append({"category": category, "question": q})
    explained = sum(
        bool((r := bot.ask(q)).mode == "restricted" and re.search(p, r.answers[0].text))
        for q, p in cases["restricted"]
    )
    n = len(results)
    report = {
        "source_scope": scope,
        "mode": "live requested" if args.live else "offline",
        "model": cfg["GEMINI_MODEL"] if args.live else (local_llm.MODEL if args.local_llm else "local extractive"),
        "python": platform.python_version(),
        "hardware": platform.platform(),
        "warmup_seconds": round(startup, 4),
        "calibration_correct_of_20": sweep,
        "min_cosine": MIN_COSINE,
        "answer_proxy": rate(correct, n),
        "citation_proxy": rate(matched, cited),
        "source_compliance": rate(compliant, cited),
        "unsupported": rate(abstained, len(cases["unsupported"])),
        "restricted_explained": rate(explained, len(cases["restricted"])),
        "excluded_page_questions_abstained": rate(len(excluded) - len(leaks), len(excluded)),
        "excluded_page_questions_answered": leaks,
        "unrelated_notice": rate(notices, len(cases["unrelated"])),
        "mean_seconds": round(statistics.mean(elapsed), 5),
        "p95_seconds": round(sorted(elapsed)[int(0.95 * (n - 1))], 5),
        "verified_gemini_answers": len(verified_times),
        "local_llm_answers": sum(r["mode"] == "local_llm" for r in results),
        "mean_verified_gemini_seconds": (
            round(statistics.mean(verified_times), 5) if verified_times else None
        ),
        "fallbacks": sum(r["mode"] == "fallback" for r in results),
        "usage_records": len(costs),
        "estimated_mean_inr_for_metered_calls": round(statistics.mean(costs), 6) if costs else None,
        "failures": failures,
        "answers": results,
    }
    if args.output:
        from pathlib import Path

        Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "answers"}, indent=2))
    for result in results:
        if not result["correct"]:
            print(result["question"], "=>", result["text"])


if __name__ == "__main__":
    main()
