"""SOURCE_SCOPE=pdf: only URLs printed in the assessment PDF can be evidence or citations."""

import json
import re

import pytest

from chatbot import Chatbot
from config import BUREAUS, MISSING, PDF_URLS, ROOT, manifest, phrasings, source_scope
from ingestion import build
from retriever import Index


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    directory = tmp_path_factory.mktemp("scope")
    for bureau in BUREAUS:
        build(bureau, data=directory)
    return directory


@pytest.fixture
def bot(data, monkeypatch):
    monkeypatch.setenv("SOURCE_SCOPE", "pdf")
    return Chatbot(Index(data, active=tuple(BUREAUS)), {"GEMINI_API_KEY": ""})


def test_scope_setting(monkeypatch):
    # Set but empty overrides .env, so this checks the built-in default.
    monkeypatch.setenv("SOURCE_SCOPE", "")
    assert source_scope() == "domains"
    assert len(manifest()) > len(PDF_URLS)
    monkeypatch.setenv("SOURCE_SCOPE", "pdf")
    assert {r["url"] for r in manifest().values()} <= PDF_URLS
    monkeypatch.setenv("SOURCE_SCOPE", "everything")
    with pytest.raises(ValueError):
        source_scope()


def test_index_and_every_citation_stay_on_pdf_urls(bot):
    urls = {r.url for rows, _ in bot.index.groups.values() for r in rows}
    assert urls and urls <= PDF_URLS
    cases = json.loads((ROOT / "tests/cases.json").read_text())
    for question, *_ in cases["standard"]:
        reply = bot.ask(question)
        assert all(a.source.url in PDF_URLS for a in reply.answers if a.source), question


def test_wider_index_is_refused_after_switching_to_pdf(data, monkeypatch):
    monkeypatch.setenv("SOURCE_SCOPE", "domains")
    wide = Index(data, active=tuple(BUREAUS))
    monkeypatch.setenv("SOURCE_SCOPE", "pdf")
    reply = Chatbot(wide, {"GEMINI_API_KEY": ""}).ask("What is a CIBIL credit report?")
    assert not reply.supported and reply.answers[0].text == MISSING


def test_partial_comparison_marks_missing_bureaus(bot):
    reply = bot.ask("Compare how the four bureaus publicly describe a credit report.")
    assert [a.bureau for a in reply.answers] == list(BUREAUS)
    assert [a.bureau for a in reply.answers if a.source] == ["experian", "equifax"]
    follow = bot.ask("What about Experian?", reply.intent)
    assert follow.answers[0].source.source == "experian-faq"


@pytest.mark.parametrize(
    "question",
    [
        "What is a CIBIL credit report?",
        "What is a CIBIL score?",
        "What is a CRIF credit score?",
        "What information is in a CRIF High Mark credit report?",
        "What is credit history according to CRIF?",
        "How long does Experian take to resolve a dispute?",
    ],
)
def test_mentioning_a_term_is_not_answering_it(bot, question):
    """These answers live on pages outside the PDF, so a nearby passage must not stand in."""
    assert not bot.ask(question).supported


def test_restriction_is_explained_alongside_a_supported_answer(bot):
    reply = bot.ask("How do I dispute an error with Equifax and also use reddit?")
    assert reply.supported and reply.answers[0].source.bureau == "equifax"
    assert "outside sources" in reply.intent.notice


@pytest.mark.parametrize(
    "question,source,phrase",
    [
        ("How do I contact CRIF?", "crif-disputemain", "customerservice"),
        ("Does Equifax decide loan approval?", "equifax-help", "lender makes"),
        ("Does Equifax let me lock my credit file?", "equifax-help", "unavailable"),
        ("Can CRIF delete my records without lender approval?", "crif-disputemain", "authorisation"),
        ("What documents are needed for a CRIF dispute?", "crif-disputemain", "supporting document"),
        ("Can Experian change my records?", "experian-faq", "written consent"),
        ("How do I change my address with Experian?", "experian-faq", "your bank"),
        ("Who can see my Equifax report?", "equifax-help", "consent"),
        ("I paid my EMI but my report is not updated", "equifax-help", "batches"),
        ("What compensation do I get if my dispute is delayed?", "equifax-help", "100 per day"),
    ],
)
def test_facts_on_the_pdf_pages_are_found(bot, question, source, phrase):
    answer = bot.ask(question).answers[0]
    assert answer.source and answer.source.source == source, answer.text
    assert phrase in answer.text


def test_phrasings_belong_to_real_passages():
    snapshot = json.loads((ROOT / "snapshot.json").read_text())
    for source, headings in phrasings().items():
        assert set(headings) <= set(snapshot[source]["passages"]), source


def test_reworded_questions_find_the_right_passage(bot):
    """Development set. Guards against losing paraphrases, not a measure of unseen accuracy."""
    unseen = json.loads((ROOT / "tests/unseen.json").read_text())
    right = 0
    for question, bureau, pattern in unseen["answerable"]:
        row = bot.ask(question).answers[0]
        right += bool(row.source and row.source.bureau == bureau and re.search(pattern, row.text, re.I))
    assert right >= 0.9 * len(unseen["answerable"])
    for question in unseen["unanswerable"]:
        assert not bot.ask(question).supported, question


def test_every_printed_faq_reaches_its_own_passage(bot):
    """Questions exactly as printed on the Experian and Equifax pages linked in the brief."""
    snapshot = json.loads((ROOT / "snapshot.json").read_text())
    for question, source, heading in json.loads((ROOT / "tests/faq.json").read_text()):
        bureau = source.split("-")[0]
        row = bot.ask(question, selected=(bureau,)).answers[0]
        assert row.source and row.text == snapshot[source]["passages"][heading], (question, row.text)


def test_pdf_pages_win_near_ties_in_the_default_scope(data, monkeypatch):
    monkeypatch.setenv("SOURCE_SCOPE", "domains")
    wide = Chatbot(Index(data, active=tuple(BUREAUS)), {"GEMINI_API_KEY": ""})
    first = wide.ask("How do I raise a CRIF dispute?")
    equifax = wide.ask("What about Equifax?", first.intent).answers[0]
    assert equifax.source.source == "equifax-help" and "dispute resolution form" in equifax.text
    printed = json.loads((ROOT / "tests/faq.json").read_text())
    for question, source, _ in printed:
        row = wide.ask(question, selected=(source.split("-")[0],)).answers[0]
        assert row.source, question
