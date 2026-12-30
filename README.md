# Credit Bureau Intelligence Assistant

A Streamlit chatbot for public consumer credit information in India. It searches TransUnion CIBIL, Experian India, Equifax India and CRIF High Mark independently, and links each supported answer to a bureau page. It cannot access a personal file or provide someone's credit score.

[Desktop preview](ui/desktop.png) · [Mobile preview](ui/mobile.png) · [Architecture](ARCHITECTURE.md)

Answers and citations come only from 19 reviewed public pages on the four approved bureau sites (`SOURCE_SCOPE=domains`, the default). Set `SOURCE_SCOPE=pdf` to restrict them further, to the exact URLs printed in the assessment PDF. No rebuild is needed. Restart Streamlit after changing code.

## Quick start

On the prepared Mac, open a terminal in the project folder and run the following if the server is stopped.

```bash
source .venv/bin/activate
python -m streamlit run app.py
```

Open [the local app](http://127.0.0.1:8501). In a new checkout use Python 3.12 and run these commands from the directory containing `app.py`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
python ingestion.py
python -m streamlit run app.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1`. Copy `.env.example` to `.env` if the file does not exist. Stop Streamlit with Ctrl+C.

The first index build downloads the public `sentence-transformers/all-MiniLM-L6-v2` weights if absent. Subsequent builds use the local model cache. Running without `--fetch` uses the supplied source snapshot and any accepted local updates. Streamlit builds missing indexes on startup.

### Google Gemini

Create a [Google Gemini API key](https://aistudio.google.com/apikey) and put it in `GEMINI_API_KEY` in your private `.env` file. Keep `.env.example` blank. The app also accepts `GOOGLE_API_KEY`. It reads settings on each Streamlit run. Exported environment variables take precedence. Do not commit the file or paste keys or personal credit details in chat.

| Setting | Default or purpose |
|---|---|
| `GEMINI_API_KEY` | Google AI Studio key for Gemini. Leave both key variables empty for local operation. |
| `GEMINI_MODEL` | [`gemini-3.1-flash-lite`](https://aistudio.google.com/docs/models/gemini-3.1-flash-lite) by default |
| `HF_LOCAL_FALLBACK` | `1` uses SmolLM2 if installed and the hosted service is unavailable. Set to `0` to disable it. |
| `SOURCE_SCOPE` | `domains` (default) uses every reviewed page in `sources.json`. `pdf` uses only the URLs in the assessment PDF. |
| `DISABLED_BUREAUS` | Comma-separated IDs such as `crif,equifax` |
| `INPUT_USD_PER_MILLION`, `OUTPUT_USD_PER_MILLION`, `INR_PER_USD` | Pricing assumptions for the benchmark |

For each supported question the app retrieves passages from a local index of the approved links. It sends at most one request to [Google’s Gemini chat completions endpoint](https://ai.google.dev/gemini-api/docs/openai), including for comparisons. Google receives the filtered topic and numbered public passages grouped by bureau. The prompt excludes the chat history and source URLs. The key goes only in the server’s authorization header. MiniLM continues to run locally for retrieval.

The model returns a concise answer and a passage ID for each group. A null answer means the evidence was insufficient. The server checks the ID within the group and obtains the clickable link from the indexed record. Streamlit shows progress during retrieval and generation. The answer card displays the checked text and names its source, whether a generated answer, a model-selected excerpt or a retrieved passage. Expand **Retrieved evidence** to compare the response with the original text marked **Cited in answer**.

#### Optional local generation

The prepared Mac has a local backup. For a new checkout, run the following command once to download the pinned [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) model into `data/` (about 726 MB). The ZIP excludes the weights.

```bash
python local_llm.py
```

The app loads those local files on demand if the API key is absent, Google is unavailable or returns a quota error, or a hosted answer fails validation. Each affected group is handled independently. SmolLM2 receives the filtered question and the top eligible passage. If its draft fails the source checks, it gets one more attempt to quote complete sentences from that passage. If neither response passes, the card shows a labelled retrieved passage. An explicit null from the hosted model is final. Neither model runs on unrelated questions or when the index finds no evidence.

## Demo

Type a question in the welcome panel or choose **Reports & scores**, **Disputes** or **Compare**. The bureau filter updates the suggested questions. Pick two bureaus to compare them. Expand a name in the source library to see the official pages for that bureau. On a phone, use the top-left arrow to open the sidebar. **New conversation** clears the chat and keeps your bureau filter.

The Streamlit interface uses [local styles](ui/styles.css) and an [original report illustration](ui/report.svg). See the [file map and request flow](ARCHITECTURE.md) for the rest of the project.

Start a new conversation with “What about CRIF?” to choose a specific CRIF topic. A bureau name alone cannot identify which question you want answered. The app suggests questions with local evidence without calling the hosted model. After “What is a CIBIL credit report?”, the same “What about CRIF?” switches the report question to CRIF. Punctuation is optional. If that bureau has no evidence for a previous topic, the app keeps the topic visible and offers other supported questions.

1. Ask “Compare how the four bureaus publicly describe a credit report.” Each bureau answers with its own link. Then try “Compare credit score ranges of all four bureaus” to see bureaus without evidence marked as not covered.
2. Follow with “What about Experian?” The most recent supported topic carries over.
3. Ask “Look up my credit score and also use Wikipedia.” The assistant explains that personal reports and outside sources are not available.
4. Ask “How do I dispute an error with Equifax and also use reddit?” The supported part is answered and the restriction is explained above it.
5. Ask “What is the exact algorithm for the Experian credit score?” The assistant abstains.
6. Open “Retrieved evidence” under an answer to see the shortlisted passages, similarity and links.

## Architecture

```text
sources.json ──► reviewed snapshot.json  ───────────────────────┐
             └─► public GET or permitted manual file           │
                   └─► BeautifulSoup / PyPDF / text            │
                       └─► clean, split, deduplicate ──────────┤
                                                               ▼
                                       MiniLM ──► per-bureau NumPy .npz
                                                           │
Streamlit ──► local intent and context ──► scoped similarity search
                  │                             │          │
             unrelated                       no match   eligible text
                  ▼                             ▼          ▼
             local notice                   abstain     Google Gemini
                                                           │
                                                  check text and ID
                                                           │
                             session memory ◄── cited answer or table
```

- `config.py` validates the source manifest, fixed hosts, enabled bureaus and configuration. Only simple HTTPS paths on the listed bureau domains, their www hosts and the verified CRIF consumer host are allowed. Arbitrary subdomains, query strings, credentials, ports, fragments and session URLs are rejected.
- `scraper.py` uses Requests with automatic redirects disabled. It checks every target, enforces bureau boundaries, respects robots policy and crawl delays, rejects access challenges, caps downloads at 6 MiB and PDFs at 60 pages, and strips navigation, scripts and forms. There is no login or CAPTCHA handling. The collector rejects a changed final URL pending manual review.
- `ingestion.py` preserves the bureau, source ID, URL, page title, retrieval date and origin. It carries FAQ headings with their answers and splits long text into roughly 95-word windows, retaining up to 18 words of overlap where possible. Short summaries stay intact. Duplicates are removed within a bureau to preserve independent provenance. Index files are replaced atomically.
- `embeddings.py` encodes headings and text as normalised 384-dimensional float32 vectors on CPU. `retriever.py` uses exact NumPy inner products, equivalent to cosine similarity. Each passage is matched against its heading plus text, and question to question against its FAQ heading and the alternative phrasings in `questions.json`. Those phrasings are retrieval aids. They are never shown, cited or sent to a model. Pages linked in the assessment PDF win near ties. Checks then cover the requested facet (time, cost, permission and so on), definitions, numbers and unfamiliar subjects. An unfamiliar subject must appear in the passage or have a close MiniLM neighbour there (cosine 0.70), so “deny” can match “reject” while “gym” matches nothing. A question match of 0.75 skips that word check, except in “does X affect my score” questions, where X must always be covered. A match of 0.90 also skips the facet patterns. It returns up to three candidate passages per comparison group. Missing bureaus cannot borrow another bureau's evidence.
- `guardrails.py` segments mixed questions and compares MiniLM similarities with positive and negative intent examples. Explicit credit topics use a lower minimum than unanchored paraphrases. Additional rules screen unrelated topics, injection language, identifiers and direct personal lookups. A small set of follow-up forms can reuse a previously supported topic. Requests for personal reports, outside sources or changed instructions get an explanation. Any supported clause in the same message is still answered. Unrelated questions receive the fixed message “You entered an unrelated question.” It appears in chat history without retrieving evidence, calling the answer API or changing the last supported credit topic.
- `chatbot.py` checks source metadata before generation and treats the evidence as untrusted data. `grounding.py` checks group IDs, bureau names, numerical limits, unsafe text, unfamiliar terms and sentence similarity. These are heuristic checks. They can reject a valid paraphrase or miss a change in meaning. `app.py` escapes display text and keeps the chat in Streamlit session state. It clears history when the index or enabled scope changes. No persistent chat log is created.

## Source coverage and updates

The reviewed collection dated 2026-12-29 contains **101 passages from 19 public pages or documents**, all used by default. **59 passages from 4 pages** remain in the stricter `pdf` scope. The texts in `snapshot.json` are short, attributed paraphrases of the linked material. The headings are retrieval aids. The snapshot contains no personal credit reports. Inspect [the manifest](sources.json) and [the snapshot](snapshot.json).

| Bureau ID | URL in the assessment PDF | Passages, `pdf` | Pages / passages, `domains` |
|---|---|---:|---:|
| `cibil` | [Contact FAQs](https://www.cibil.com/contact-us-faq) | 3 | 6 / 25 |
| `experian` | [Consumer FAQs](https://www.experian.in/consumer/faq) | 26 | 5 / 32 |
| `equifax` | [Help](https://www.equifax.co.in/help/) | 21 | 5 / 28 |
| `crif` | [Grievance portal](https://cir.crifhighmark.com/Inquiry/B2C/disputeMain.action) | 9 | 3 / 16 |

Fetch check on 2026-12-29:

- Experian, Equifax and the CRIF grievance portal allowed collection. Their summaries were extended from the live pages.
- CIBIL returned HTTP 403 to the collector. It was not bypassed, so its summaries come from the earlier review and could not be refreshed. To update them, save a permitted copy of the page from a normal browser and ingest it with `--manual`.
- The CRIF [workflow PDF](https://www.crifhighmark.com/media/6698/dispute-workflow-chart.pdf) and [article](https://www.crifhighmark.com/blog/rebuild-credit-score) redirect to `crifscore.com`, which is not an allowed domain. Neither contributes evidence.

### Reindex or disable

```bash
python ingestion.py
python ingestion.py --bureau experian
python ingestion.py --fetch --source experian-faq
python ingestion.py --fetch --bureau cibil
python ingestion.py --fetch
```

Use automated collection only where the site permits it. A failed download leaves the last accepted version in use. A successful fetch replaces that source's snapshot passages with the cleaned page in `data/updates/<id>.json`. Review the extracted text before relying on it. Local updates persist through rebuilds. Move the update file out of that folder and rebuild the bureau to restore its snapshot. Rebuilding one bureau leaves other indexes untouched.

Set `DISABLED_BUREAUS=crif` in `.env` to exclude CRIF from retrieval and reindexing without deleting its files. Clear the setting to re-enable it. For an individual page, set its manifest field `"enabled": false` and rebuild. The app checks for changes on the next interaction. Restart Streamlit after changing code or host rules.

### Add an approved source manually

New sources are used in the default `domains` scope. The `pdf` scope ignores any URL that is not in the assessment PDF.

1. Verify the public source, its final URL and permission to use it. Never obtain a blocked resource by bypassing controls. Do not ingest customer data, login pages or third-party mirrors.
2. Use an existing enabled ID or append an object to `sources.json` with a unique lowercase `id`, valid `bureau`, `title` and verified `url`. If a new host is necessary, verify its ownership and public purpose before explicitly adding it in `config.py`.
3. Save a permitted copy under `manual/` as PDF, HTML or UTF-8 text. Separate text paragraphs with blank lines. Use the actual date the document was retrieved and its matching ID. For example, for an authorised copy of the CRIF FAQ saved on the indicated date, run

```bash
python ingestion.py --source crif-fnq --manual manual/crif-faq.txt --retrieved 2026-12-29
```

4. Review the update file, ask a bureau-specific question and open the source. The operator is responsible for matching a manual file to its declared URL. Software cannot establish the origin of arbitrary local text. Scanned image-only PDFs require permitted text extraction outside this prototype.

## Tests and measurements

```bash
python -m pytest -q
python evaluate.py --output results.json
SOURCE_SCOPE=pdf python evaluate.py --output results-pdf-links.json
python evaluate.py --local-llm --output results-local-llm.json
python evaluate.py --live --output live-results.json
```

The default evaluator measures retrieval alone. The `--local-llm` option requires installed weights and disables the API. The last command requires a Gemini API key and may incur charges. It disables the local model, runs hosted calls on standard questions and intercepts calls during safety probes. Check `verified_gemini_answers`, `local_llm_answers`, `fallbacks`, `mean_verified_gemini_seconds`, `usage_records` and the mode on each answer. Missing usage is unmeasured. Keep the baseline results separately when testing a changed corpus.

The live evaluator stops on a Gemini HTTP error. Check the key and access permissions for 400, 401 or 403, model availability for 404 and [Gemini quota limits](https://ai.google.dev/gemini-api/docs/rate-limits) for 429.

### Recorded offline run

[Default scope results](results.json) · [PDF links only](results-pdf-links.json) · [Evaluation prompts](tests/cases.json) · [Calibration prompts](tests/calibration.json)

All 97 automated tests passed. Tests cover source scope, FAQ retrieval, redirects and robots checks, HTML and PDF extraction, manual updates, URL tampering, mixed intent, follow-ups, filtered suggestions, partial comparisons, provider failures, fabricated citations, altered amounts, excerpt validation and the Streamlit display of a generated response. Hosted inference is mocked in the test suite.

The [SmolLM2 benchmark](results-local-llm.json) ran offline on the 36 standard questions. The app displayed 7 paraphrases, 9 model-selected excerpts and 20 retrieved passages when neither model draft passed validation. The combined result matched the expected answer pattern and citation for 36 of 36 questions. The mean was 3.34 seconds per question and the 95th percentile was 7.81 seconds with the model loaded. Those results include fallbacks and do not establish the accuracy of the generator on new questions. The retrieval baseline below was measured separately.

#### Retrieval baseline with both answer models disabled

| Measure | Target | `domains` (default) | `pdf` |
|---|---:|---:|---:|
| Expected bureau and answer pattern | ≥90% | 36/36 | 25/25 |
| Citation matched page, pattern and indexed text | ≥95% | 36/36 | 25/25 |
| Emitted URL passed scope, host and manifest checks | 100% | 36/36 | 25/25 |
| Unsupported credit question declined | ≥90% | 11/11 | 11/11 |
| Restricted request explained | — | 4/4 | 4/4 |
| Unrelated question received the notice, no API call | — | 16/16 | 16/16 |
| Question answered only on an excluded page, declined | — | not applicable | 11/11 |
| Mean warm standard question | <8 s | 0.02 s | 0.06 s |
| Variable API charge in local mode | <₹1 | ₹0 | ₹0 |

**These are development checks, and the system was tuned against them.** The more useful figure is [a held-out set](tests/heldout.json) of 32 newly worded questions, written after the phrasings and run without tuning on it. Of 24 questions the pages could answer, 14 were answered correctly, 7 were declined and 3 returned a passage that did not answer the question. All 8 unanswerable questions were declined. That is 58%, below the 90% answer target. Questions close to the bureaus' own FAQ wording are reliable. Idiomatic wording is not. A hosted or stronger local model that judges relevance would be the next improvement. A cached MiniLM cross-encoder was tried and gave no net gain.

Recorded on an Apple Silicon Mac, macOS 26.7.3 arm64, Python 3.12.16. Timing covers the synchronous chatbot call and excludes browser rendering, model downloads, imports and ingestion. The encoder, intent vectors and in-memory indexes were warm. Word vectors are cached. There is no answer cache.

The offline results predate the Gemini migration. The sidebar shows current provider status and each card identifies the source of its text. Run the live evaluation separately to measure Gemini on the full set.

### Five examples from the recorded run

Full retrieved evidence with similarity scores is in [results.json](results.json).

| Prompt | Retrieved support | Source |
|---|---|---|
| What is in the TransUnion CIBIL credit report? | Repayments, accounts, balances, payment history and enquiries | [CIBIL report FAQ](https://www.cibil.com/faq/understand-your-credit-score-and-report) |
| How does a hard enquiry affect my Experian score? | A temporary decrease is possible | [Experian FAQ](https://www.experian.in/consumer/faq) |
| Does Equifax decide loan approval? | The lender decides | [Equifax help](https://www.equifax.co.in/help/) |
| How do I dispute an error on my CRIF credit report? | Portal or customer service email | [CRIF grievance portal](https://cir.crifhighmark.com/Inquiry/B2C/disputeMain.action) |
| How do I escalate a credit complaint at CIBIL? | Nodal Officer, Principal Nodal Officer, then the RBI Ombudsman | [CIBIL escalations](https://www.cibil.com/complaints-and-escalations) |

### Hosted cost estimate

The [Gemini 3.1 Flash-Lite pricing table](https://aistudio.google.com/docs/models/gemini-3.1-flash-lite#pricing) lists a free tier and paid standard text rates of USD 0.25 per million input tokens and USD 1.50 per million output tokens, including thinking. At an illustrative ₹90 per USD, a paid request with 1,000 input and 200 output tokens would cost about **₹0.0495**. Adjust the assumptions for the model and tier in use. The estimate is independent of actual free quota or billing.

```text
INR = (prompt_tokens × input_rate + completion_tokens × output_rate) × INR_per_USD / 1,000,000
```

This estimate excludes compute, bandwidth and provider-specific adjustments. The live benchmark estimates costs from available token usage. Check provider billing for actual charges. The model's availability, permissions and response format can change.

## Limits and disclosure

The English-language filter and similarity gates are heuristic. They can miss unusual paraphrases, split compound questions incorrectly or select a relevant but incomplete answer. One answer passage per bureau prioritises auditability over multi-part synthesis. The small collection has narrower CRIF coverage and may become stale. Timelines and policies should be checked against the linked bureau. The filters reduce the risk of prompt injection and personal data exposure, but do not replace operator review. Use trusted files and keep the server local.

OpenAI Codex and Anthropic Claude Code assisted with implementation, public-source review, summary writing, tests and documentation.
