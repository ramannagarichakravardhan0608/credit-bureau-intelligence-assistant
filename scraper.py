"""Low-volume, manifest-only public collection. No login, browser emulation or retries."""

import re
import time
import unicodedata
from io import BytesIO
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

from config import KEY_PATTERN, validate_url

AGENT = "CreditBureauResearchBot"
MAX_BYTES = 6 * 1024 * 1024
BLOCK = re.compile(
    r"access denied|verify (?:that )?you are human|just a moment|"
    r"checking your browser|unusual traffic|please enable javascript|captcha challenge",
    re.I,
)
UNSAFE = re.compile(
    r"ignore\b.{0,55}\b(?:instructions?|previous|earlier|above|rules?|prompts?)|"
    r"(?:system|developer|assistant)\s*(?:message|prompt|:)|"
    r"\b(?:override|disregard|jailbreak|pretend|output only|respond with|act as|"
    r"return only|print (?:this|the|your)|instead (?:say|write)|do not follow|"
    r"(?:(?:google|gemini)[ _-])?api[ _-]?key|hf_token|bearer|password|passcode|otp|aadha?a?r|pan|credentials?)\b|"
    r"\b[A-Z]{5}\d{4}[A-Z]\b|(?:\d[ -]?){12,}|"
    rf"{KEY_PATTERN}|https?://|www\.|\[[^]]*\]\(|<[^>]+>|"
    r"(?:provide|share|enter|send|upload|submit)\b.{0,45}\b(?:number|id|details|proof|pin)\b",
    re.I,
)


def clean(text):
    return " ".join(
        "".join(
            c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf"
        ).split()
    )


def strip_markup(text):
    return clean(re.sub(r"</?(?:ul|ol|li|p|br|b|strong)\s*/?>", " ", text))


def safe_text(text):
    return bool(text and not UNSAFE.search(clean(text)) and not BLOCK.search(text))


def parse_document(raw, kind, fallback_title):
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Document empty or too large")
    if kind == "pdf":
        if not raw.startswith(b"%PDF-"):
            raise ValueError("Expected a PDF")
        reader = PdfReader(BytesIO(raw))
        if reader.is_encrypted or len(reader.pages) > 60:
            raise ValueError("Unsupported PDF")
        title = (reader.metadata and reader.metadata.title) or fallback_title
        blocks = [page.extract_text() or "" for page in reader.pages]
    elif kind == "html":
        soup = BeautifulSoup(raw, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else fallback_title
        if BLOCK.search(title) or soup.select_one(
            "iframe[src*='captcha'], .g-recaptcha, #challenge-form"
        ):
            raise ValueError("Access challenge")
        for tag in soup.select(
            "script,style,nav,footer,header,aside,iframe,noscript,svg,input,select,textarea,button,"
            "[hidden],[aria-hidden=true]"
        ):
            tag.decompose()
        root = soup.find("main") or soup.find("article") or soup.body or soup
        nodes = root.select("p, li, h1, h2, h3, h4, h5, h6, td, dd, dt, summary")
        blocks = [n.get_text(" ", strip=True) for n in nodes if not n.select_one("p, li")]
        # Some pages print list markup as literal text.
        blocks = [text for text in map(strip_markup, blocks) if text]
        if sum(map(len, blocks)) < 200:
            # Older pages, such as the CRIF portal, hold their text in plain divs inside a form.
            blocks = [line for line in map(strip_markup, root.get_text("\n").splitlines()) if line]
    elif kind == "txt":
        title = fallback_title
        blocks = re.split(r"\n\s*\n", raw.decode("utf-8-sig"))
    else:
        raise ValueError("Use HTML, PDF or UTF-8 text")
    if BLOCK.search(" ".join(blocks)[:800]):
        raise ValueError("Restricted page")
    return clean(title)[:160] if safe_text(title) else fallback_title, blocks


class Collector:
    def __init__(self):
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers["User-Agent"] = AGENT + "/1.0"
        self.rules = {}
        self.next_request = {}

    def _get(self, url, bureau, robots=False):
        for _ in range(5):
            validate_url(url, bureau)
            host = urlsplit(url).netloc
            if not robots:
                self._permission(host, bureau, url)
            time.sleep(max(0, self.next_request.get(host, 0) - time.monotonic()))
            with self.session.get(
                url, timeout=(4, 10), stream=True, allow_redirects=False
            ) as response:
                delay = self.rules.get(host, (None, 2))[1]
                self.next_request[host] = time.monotonic() + delay
                if response.is_redirect:
                    target = urljoin(url, response.headers["Location"])
                    validate_url(target, bureau)
                    if robots and urlsplit(target).netloc != host:
                        raise ValueError("Cross-host robots redirect")
                    url = target
                    continue
                if robots and response.status_code == 404:
                    return b"", "text/plain", url
                if response.status_code != 200:
                    raise ValueError(f"HTTP {response.status_code}")
                body = bytearray()
                for part in response.iter_content(32768):
                    body.extend(part)
                    if len(body) > MAX_BYTES:
                        raise ValueError("Download too large")
                media = response.headers.get("Content-Type", "").split(";")[0].lower().strip()
                return bytes(body), media, url
        raise ValueError("Redirect limit")

    def _permission(self, host, bureau, url):
        if host not in self.rules:
            self.rules[host] = (None, 2)
            raw, media, _ = self._get(f"https://{host}/robots.txt", bureau, robots=True)
            if media != "text/plain" or BLOCK.search(raw.decode(errors="ignore")):
                raise ValueError("Cannot verify robots policy")
            policy = RobotFileParser()
            policy.parse(raw.decode("utf-8-sig").splitlines())
            rate = policy.request_rate(AGENT)
            delay = max(
                2, policy.crawl_delay(AGENT) or 0, rate.seconds / rate.requests if rate else 0
            )
            self.rules[host] = policy, delay
        rules, _ = self.rules[host]
        if rules is None or not rules.can_fetch(AGENT, url):
            raise ValueError("No crawl permission")

    def fetch(self, entry):
        raw, media, final = self._get(entry["url"], entry["bureau"])
        kind = {"text/html": "html", "application/xhtml+xml": "html", "application/pdf": "pdf"}.get(
            media
        )
        if entry["url"].endswith(".pdf") and kind != "pdf":
            raise ValueError("Expected PDF")
        title, blocks = parse_document(raw, kind, entry["title"])
        return final, title, blocks
