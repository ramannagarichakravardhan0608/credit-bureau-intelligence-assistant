"""Exact cosine search over a small, in-memory corpus with explicit evidence gates.

Each passage is matched twice: against its heading plus text, and question to question against
its FAQ heading. The second signal finds paraphrases that share few words with the answer."""

import json
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from config import DATA, MODEL, PDF_URLS, enabled_bureaus, manifest, phrasings
from embeddings import embed
from guardrails import anchor
from ingestion import Passage

MIN_COSINE = 0.48
SAME_QUESTION = 0.90  # near-identical wording, so the topic checks add nothing
QUESTION_WEIGHT = 2.0  # ranking: how much a matching question outweighs matching text
BRIEF_BONUS = 0.10  # ranking only: pages linked in the assessment PDF win near ties
STRONG_QUESTION = 0.75  # same question reworded; skips the unfamiliar-word check
MIN_WORD_COSINE = 0.70  # "deny" may match "reject"; "gym" must not match anything
# A high cosine for "credit score" alone cannot support a specific condition.
# The first pattern detects the requested facet, the second requires it in the evidence.
FACETS = [
    # A definition needs a passage that says what the report holds, not one that mentions reports.
    (
        r"what is a credit report|credit reports? (?:contain|include)|"
        r"what (?:information )?is in (?:the |my |a |an )?credit report",
        r"includ|covers|contains|tracks|consists|records repay",
    ),
    (r"\b(?:updat(?:e|ed|es|ing)|refresh|frequency)\b", r"updat|reporting|refresh|recent|batch"),
    (
        r"\b(?:disput\w*|correct\w*|inaccura\w*|mistake\w*|errors?|wrong|not mine|fix)\b",
        r"disput|correct|inaccura|error|discrepanc|chang",
    ),
    (
        r"how long|how many days|time ?(?:line|frame)|deadline|turnaround|resolution time|how much time",
        r"\b(?:days?|weeks?|years?|months?|hours?)\b",
    ),
    (r"(?:what|which) e-?mail|e-?mail (?:id|address) (?:for|of)", r"@"),
    # "Respond in 5 days" is not a resolution time.
    (
        r"(?:how long|how many days|time|deadline|turnaround).{0,60}(?:resol|disput|complain|fix|correct)|"
        r"(?:resolution|dispute) time",
        r"resol",
    ),
    (r"escalat|ombudsman|nodal", r"escalat|ombudsman|nodal"),
    (r"complain|grievance", r"complain|grievance|nodal"),
    (r"\bfree\b|price|cost|\bfees?\b|charge", r"free|charge|fee|cost"),
    (r"how often|frequency|how many times", r"year|month|annual|week|often|frequen|times|days"),
    (
        r"\bfactors?|calculat|determin|influences",
        r"factor|bases? |calculat|influenc|determin",
    ),
    (
        r"improv|boost|rebuild|increase|raise (?:my |a )?(?:credit )?score|build (?:a )?credit",
        r"improv|boost|rebuild|timely|paying on time|regular repay|low credit utili|build",
    ),
    (r"\brange|maximum|minimum|highest|lowest|how high", r"range|\b300\b|maximum|minimum"),
    (r"\bgood (?:credit )?score", r"good|excellent"),
    (r"enquir|inquir|(?:hard|soft) pull", r"enquir|inquir|(?:hard|soft) pull"),
    (r"\b(?:utili[sz]ation|ratio|limit)\b", r"utili[sz]ation|limit"),
    (r"miss(?:ed|ing)|\blate\b|delayed|overdue|emi\b|\bemis\b", r"miss|late |overdue|emi\b|delay"),
    (r"why.*(?:differ|vary|same)|different.*(?:bureaus|scores)", r"differ|vary|variation"),
    (
        r"\b(?:my )?own (?:credit )?(?:score|report)|checking.*(?:hurt|affect|lower|harm)",
        r"own|self",
    ),
    (
        r"\b(?:permission|consent|authori[sz]\w*)\b|without.*approval|lender approval",
        r"confirm|authori|approval|permission|consent",
    ),
    (
        r"\b(?:simulat\w+|guarantor|co.sign\w*|bankruptcy|bankruptcies|bnpl|buy now|"
        r"freeze|lock|soft|hard|duplicate|closed|closing|savings|investments?|fixed deposits?|"
        r"offline|status|automati\w*|contact|support|default|alerts?|"
        r"eligibility|compensation|penalty|dpd|formula|weight\w*|algorithm|exact|guarantee\w*|"
        r"overnight|instantly|points?|percentage|percent|\d+)\b",
        None,
    ),
]
FACETS = [(re.compile(q, re.I), re.compile(a, re.I) if a else None) for q, a in FACETS]


# "What is X?" must land on a passage whose own question defines X, not one that mentions it.
TERM = r"(credit (?:report|score|history))s?"
DEFINITION = re.compile(
    r"^(?:what (?:is|are)(?: in)?|what information is in|what does|explain|define|describe)\s+"
    r"(?:a |an |the |my )?" + TERM + r"(?: contain| include| and what does it contain)?$",
    re.I,
)


def defines(term, heading):
    return bool(re.search(r"what (?:is|does)(?: in)? (?:a |an |your )?" + term, heading, re.I))


EMI = re.compile(r"\b(?:EMIs?|instal+ments?)\b", re.I)


def spell(text):
    """Spelling shared by incoming and known questions."""
    return re.sub(r"recogniz", "recognis", EMI.sub("loan payments", text), flags=re.I)


def normalize(topic):
    text = re.sub(
        r"\b(?:hard|soft) pull", lambda m: m[0].split()[0] + " credit enquiry", topic, flags=re.I
    )
    text = spell(text)
    text = re.sub(r"^(?:what does|what do)\s+say about ", "", text, flags=re.I)
    text = re.sub(r"\s+according to$", "", text, flags=re.I)
    text = re.sub(
        r"^what does the credit bureau say (.+?) is$", r"what is \1", text, flags=re.I
    )
    text = re.sub(r"loan payments payments", "loan payments", text, flags=re.I)
    text = re.sub(r"\braise (my |a )?(credit )?score", "improve my credit score", text, flags=re.I)
    text = re.sub(
        r"\b(?:give me|tell me|suggest) (?:some )?(?:tips|ways) to ", "how can I ", text, flags=re.I
    )
    text = re.sub(
        r"\b(?:what is the role of|what does) a credit bureau(?: do)?$",
        "what is a credit bureau",
        text,
        flags=re.I,
    )
    text = re.sub(r"\bin india$", "", text, flags=re.I).strip()
    text = re.sub(
        r"^how (?:do )?(?:the )?(?:bureaus )?handle (?:credit )?disputes$",
        "how do I raise a dispute about my credit report",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\b(?:grievance|complaint) process", "credit complaint escalation", text, flags=re.I
    )
    text = re.sub(
        r"(?:i see )?\b(?:a|an|the) (?:loan|account|card)(?: that)? (?:is not mine|isn't mine|"
        r"i (?:never|did not|didn't|do not|don't) (?:took|take|opened|open|recogni[sz]e))\b",
        "how do I dispute an account that is not mine",
        text,
        flags=re.I,
    )
    text = re.sub(r"fix a wrong entry|correct a mistake", "correct an error", text, flags=re.I)
    text = re.sub(r"(?<!score )\bsimulator\b", "credit score simulator", text, flags=re.I)
    text = re.sub(r"\bcost me (?:a|the|my) loan", "stop me getting a loan", text, flags=re.I)
    text = re.sub(r"\btime limit\b", "deadline", text, flags=re.I)
    text = re.sub(
        r"\b(?:register|lodge|log|open|initiate) (a |my )?(credit )?dispute", r"raise \1\2dispute", text, flags=re.I
    )
    if re.search(r"\b(?:unknown|unfamiliar|unrecogni[sz]ed) (?:loan|account|card)", text, re.I):
        return "How do I dispute an account that is not mine?"
    text = re.sub(r"\bdownload\b", "get", text, flags=re.I)
    text = re.sub(r"\b(?:delete|remove|amend|modify|alter|edit)\b", "change", text, flags=re.I)
    text = re.sub(
        r"\b(change my (?:home )?(?:address|name|e-?mail(?: address)?|date of birth))$",
        r"\1 on my credit report",
        text,
        flags=re.I,
    )
    text = re.sub(r"\bwhat is the best way to\b", "how do I", text, flags=re.I)
    if re.fullmatch(r"(?:what is|explain|define) (?:the )?credit utili[sz]ation", text, re.I):
        return "What is a credit utilisation ratio?"
    if re.fullmatch(r"credit disputes?(?: bureaus)?", text, re.I):
        return "How do I raise a dispute to correct a credit report error?"
    if re.search(r"how.*complain\b", text, re.I):
        text = re.sub(r"complain to about", "file a credit complaint about", text, flags=re.I)
    if re.search(r"contact.*support|support.*contact", text, re.I):
        return "How can I contact consumer support?"
    if re.search(r"(?:file|lodge|make|raise) (?:a )?(?:complaint|grievance)", text, re.I):
        text += " credit complaint or grievance"
    return text


# "Does X affect my score?" reads alike for every X, so X itself must always be covered.
CAUSE = re.compile(
    r"\b(?:affect|change|improve|increase|raise|help|influence|impact|hurt|harm|lower|reduce|build|"
    r"boost|drop|rise)s?\b.*\b(?:score|rating|history)\b|\b(?:impact|effect|influence) of\b",
    re.I,
)


# Novel qualifications must be visible in the passage. This stops a familiar
# question ending from hiding a new subject, e.g. "Does rent affect my score?".
COMMON = set(
    """shown some its their his her what why will does do can could should i my someone me myself own you your we us did has have
how when which where who is are be being there would much many often long take takes time day days the
a an and or if of for in by as on at from to with between vary across all four about that this it out
each same different difference differ say says public publicly define explain tell please show describe
get getting need know find access obtain through check checking download see look request apply
raise file reporting correct dispute report reports credit score scores bureau bureaus information
cir history record records details include includes contain contains affect affects affecting impact
impacts influence influences factors factor calculating calculated calculate determine determines based
range ranges considered good low lower reduce bad hurt harm drop improve improving boost increase
build building maintain rebuild rating creditworthiness high paying pay loan loans missed missing payments
payment late repayments repayment card cards lender bank account accounts limit first identify entry usually
regular available changes change new default benefit mean meaning flag incorrect error errors fix wrong
escalation complaint complain complaints grievance process resolution resolve resolved escalate start steps submit make
support contact consumer free annual year full show work works india indian type types
hard soft pull enquiries enquiry inquiries inquiry utilisation utilization ratio use using comparison
time length window number action authorised authorization consent without approval permission institution
disputes multiple not listed appear affects still another use cause affect help helps negatively positive negative
manage do i no having good better more understand read way ways tips explain advice someone s t don
improving updated update updating recently reported month recent paying tell give according provided see
needed required require already because but paid applies let happens
data file soon asked asking copy several spend treat important mistake corrections
yesterday somebody final yes things clear clearing""".split()
)


# Everyday verbs, adverbs and adjectives. They shape a question but never introduce a new subject,
# so an uncovered noun such as "gym" or "visa" is still what makes a passage unsuitable.
PLAIN = set(
    """able accept accepted add advise after again agree agreed ahead allow allowed already always answer
answered anybody anyone anything apart around away bank banks base become before begin being best block boss
bother call came carry cause certain clear come complete concern confirm consider correctly currently
deal delay delayed difficult done easily easy editing else end enough ensure even ever every
exactly expect explain fail failed far fast few final find finish fixed follow forward frequently friend full further
general given giving gone got guide handle happen happened happening hear hold idea ignore ignored ignores immediately
important instead issue issues keep kind kinds know known later learn least leave left let level like likely
little long look looking lose lost main makes making matter maybe meant might mine month months move must
name near necessary never next normal nothing notice number occur off often okay old once only onto option options order ought
overall own part people person place please point possible prevent problem properly provide provides put quick quickly
ready really reason receive received recommend recommended refuse refused regularly related reject rejected remain reply replied
respond responded responds rest result return review right safe same seem seen send sent separate set several share shared show
showing shown shows side similar simple since situation small somehow someone something sometimes soon sort special
start started state stay stays stop straight sure suggest suggests taken talk tell tells thing think thought
together told took top total true try trying turn turned twice unable understand unless until useful usual very view
viewed wait want wants warn watch week weeks went whether whole whom whose wish within wonder work working worried worry
worse worst worth write writing written wrongly year years yes yet""".split()
)


def stem(word):
    """Plural folding only, so "documents" can match "document"."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def qualifiers(topic):
    words = re.findall(r"[a-z]+", topic.lower())
    generic = COMMON | PLAIN | ENGLISH_STOP_WORDS
    return {stem(w) for w in words if len(w) > 2 and w not in generic and stem(w) not in generic}


@lru_cache(maxsize=4096)
def word_vector(word):
    return embed([word])[0]


@lru_cache(maxsize=4096)
def passage_words(context):
    words = sorted(
        {stem(w) for w in re.findall(r"[a-z]+", context) if len(w) > 2} - ENGLISH_STOP_WORDS
    )
    return frozenset(words), embed(words)


def uncovered(topic, context):
    """Question words that the passage neither contains nor paraphrases."""
    asked = qualifiers(topic)
    if not asked:
        return set()
    words, vectors = passage_words(context)
    return {
        w
        for w in asked
        if w not in words and float((vectors @ word_vector(w)).max()) < MIN_WORD_COSINE
    }


def supported(topic, row, similarity=0.0, asked=()):
    """Does this passage answer the topic? similarity: to its closest known question."""
    evidence = row.text.lower().replace("%", " percent")
    context = " ".join((row.heading, *asked, evidence)).lower()
    definition = DEFINITION.search(topic.strip(" ?"))
    if definition and not defines(definition[1], row.heading):
        return False
    numbers = set(re.findall(r"\d+", topic))
    if similarity >= SAME_QUESTION and numbers <= set(re.findall(r"\d+", context)):
        return True
    if re.search(r"\bcredit reports?\b", topic, re.I) and not re.search(
        r"report|disput|grievance|complain|error|enquir", context
    ):
        return False
    if "offline" in evidence and "offline" not in topic.lower():
        return False
    if re.search(r"(?:how|where).*(?:get|check|obtain|access).*(?:report|score)", topic, re.I):
        if not re.search(r"access|free|through|portal|website|download", evidence):
            return False
    if re.search(
        r"how.*(?:raise|correct|fix|file|dispute|challenge)", topic, re.I
    ) and not re.search(r"long|days|often|much|cost|free", topic, re.I):
        if not re.search(
            r"portal|raise|form|use |submit|visit|online|through|contact|support|service|nodal|approach",
            evidence,
        ):
            return False
    for trigger, required in FACETS:
        matches = trigger.findall(topic)
        if matches and required and not required.search(evidence):
            return False
        if matches and required is None and any(m.lower() not in context for m in matches):
            return False
    if re.search(r"\b(?:score|scores|report|reports|history)\b", topic, re.I):
        if not re.search(r"score|report|history|credit|repayment|disput|complaint", context):
            return False
    if similarity >= STRONG_QUESTION and not CAUSE.search(topic):
        return True
    return not uncovered(topic, context)


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float
    rank: float = 0.0


class Index:
    def __init__(self, data=DATA, active=None):
        self.active = enabled_bureaus() if active is None else tuple(active)
        records = manifest()
        self.groups = {}
        for bureau in self.active:
            path = data / (bureau + ".npz")
            if not path.exists():
                continue
            with np.load(path, allow_pickle=False) as file:
                if str(file["model"]) != MODEL:
                    raise ValueError("Embedding model changed. Rebuild the index.")
                rows = [Passage(**r) for r in json.loads(str(file["rows"]))]
                vectors = file["vectors"]
                if vectors.shape != (len(rows), 384) or not np.isfinite(vectors).all():
                    raise ValueError("Invalid vector index")
                keep = [i for i, r in enumerate(rows) if r.bureau == bureau and r.valid(records)]
                if keep:
                    self.groups[bureau] = ([rows[i] for i in keep], vectors[keep])
        known = phrasings()
        self.asked = {
            b: [tuple(known.get(r.source, {}).get(r.heading, ())) for r in rows]
            for b, (rows, _) in self.groups.items()
        }
        self.questions = {
            b: self._questions(rows, self.asked[b]) for b, (rows, _) in self.groups.items()
        }

    @staticmethod
    def _questions(rows, asked):
        """One vector per known question, with the row that owns it."""
        pairs = [
            (i, part.strip())
            for i, row in enumerate(rows)
            for part in (*re.findall(r"[^?]+\??", row.heading), *asked[i])
            if len(part.split()) > 1
        ]
        if not pairs:
            return np.zeros(0, dtype=int), np.zeros((0, 384), dtype=np.float32)
        return np.array([i for i, _ in pairs]), embed([anchor(spell(part)) for _, part in pairs])

    def retrieve(self, intent, threshold=MIN_COSINE):
        if intent.blocked:
            return {}
        topic = normalize(intent.topic)
        query = embed([topic])[0]
        results = {}
        for bureau in intent.bureaus or self.active:
            hits = []
            if bureau in self.groups:
                rows, vectors = self.groups[bureau]
                passage = vectors @ query
                owners, question_vectors = self.questions[bureau]
                question = np.full(len(rows), -1.0, dtype=np.float32)
                np.maximum.at(question, owners, question_vectors @ query)
                best = np.maximum(passage, question)
                linked = np.array([row.url in PDF_URLS for row in rows])
                ranks = passage + QUESTION_WEIGHT * best + BRIEF_BONUS * linked
                for idx in np.argsort(-ranks):
                    score = float(best[idx])
                    if score < threshold:
                        continue
                    if supported(topic, rows[idx], question[idx], self.asked[bureau][idx]):
                        hits.append(Hit(rows[idx], score, float(ranks[idx])))
                    if len(hits) == 3:
                        break
            results[bureau] = hits
        if intent.compare:
            return results
        best = sorted((hit for group in results.values() for hit in group), key=lambda h: -h.rank)
        return {"answer": best[:3]}
