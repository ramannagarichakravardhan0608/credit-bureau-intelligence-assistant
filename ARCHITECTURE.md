# Credit Bureau Intelligence Assistant

The app uses **retrieval-augmented generation (RAG)**. It searches a local collection of approved bureau passages, sends the relevant text and the filtered question to Google Gemini, then checks the response before displaying it in Streamlit.

## Project files

Start with [app.py](app.py) for the interface and [chatbot.py](chatbot.py) for the sequence of calls.

```text
task/
├── app.py                         Streamlit chat, session memory, cards and links
├── ui/
│   ├── styles.css                 Desktop and mobile layouts, colours and spacing
│   └── report.svg                 Local illustration for the welcome screen
├── chatbot.py                     Coordinates retrieval, Gemini and fallback answers
├── guardrails.py                  Filters questions and resolves follow-ups
├── retriever.py                   Ranks passages and filters by bureau
├── grounding.py                   Checks the answer against the selected passage
├── local_llm.py                   Optional local SmolLM2 backup
├── config.py                      Reads settings and validates approved URLs
├── scraper.py                     Collects permitted HTML and PDF content
├── ingestion.py                   Cleans, splits and indexes bureau documents
├── embeddings.py                  Runs MiniLM locally to convert text to vectors
├── sources.json                   Approved URLs, titles and bureau IDs
├── snapshot.json                  Reviewed summaries, URLs and retrieval dates
├── questions.json                 Alternative question wording for search
├── data/
│   ├── cibil.npz                  TransUnion CIBIL index
│   ├── experian.npz               Experian India index
│   ├── equifax.npz                Equifax India index
│   ├── crif.npz                   CRIF High Mark index
│   └── SmolLM2-360M-Instruct/     Optional model files on this machine
├── .env                           Private API key and settings
├── .env.example                   Configuration template with an empty key
├── .streamlit/config.toml         Streamlit theme and server settings
├── requirements.txt               Python dependencies
├── tests/                         Automated tests and question sets
├── pytest.ini                     Test configuration
├── evaluate.py                    Runs retrieval, local or hosted evaluations
├── results*.json                  Saved evaluation reports
└── README.md                      Setup, commands, coverage and limitations
```

## 1. Preparing the knowledge base

```text
sources.json  ─── approved URLs and source IDs
     │
     ├── Reviewed content ──────────────── snapshot.json
     │                                         │
     └── Permitted fetch or manual import       │
                   │                           │
              scraper.py                       │
                   └───────────┬───────────────┘
                               ▼
                         ingestion.py
                 clean, split and deduplicate
                               │
                               ▼
                         embeddings.py
                  MiniLM · 384 values per vector
                               │
                               ▼
                        data/<bureau>.npz
                   passages, metadata and vectors
```

[ingestion.py](ingestion.py) builds each index from [snapshot.json](snapshot.json) and any accepted updates. A refresh through [scraper.py](scraper.py) can save updated content under `data/updates/`. Normal chat requests search the saved indexes. They do not download the websites again.

| Index | Public pages or documents | Passages |
|---|---:|---:|
| `cibil.npz` | 6 | 25 |
| `experian.npz` | 5 | 32 |
| `equifax.npz` | 5 | 28 |
| `crif.npz` | 3 | 16 |
| **Current total** | **19** | **101** |

These counts describe the current full indexes. The enabled bureaus and source scope determine which rows can answer a question.

## 2. Answering a question

```text
User → app.py → chatbot.py · Chatbot.ask()
                     │
                     ▼
              guardrails.py · classify()
                     ├── Unrelated → show the local notice
                     ├── Missing topic → ask for clarification
                     └── Credit question
                              │
                              ▼
                retriever.py · Index.retrieve()
                  MiniLM + NumPy similarity search
                     ├── No evidence → report missing support
                     └── Relevant passages
                              │
                              ▼
                  chatbot.py · generate()
                     Google Gemini 3.1 Flash-Lite
                       answer + passage ID
                              │
                              ▼
                grounding.py · check_summary()
                              │
                              ▼
                   app.py · render() and card()
                 answer, source link and evidence
```

- **Retrieval.** [retriever.py](retriever.py) returns up to three eligible passages for one answer, or up to three per bureau for a comparison. [questions.json](questions.json) helps match paraphrases. Its entries are never answer evidence.
- **Generation.** [chatbot.py](chatbot.py) sends the filtered question and numbered passages to Gemini in one request. The API key stays in the server's authorization header. The app obtains the link from the selected local record.
- **Validation.** [grounding.py](grounding.py) checks the passage ID, bureau, figures, conditions and wording. These checks can miss errors. Expand **Retrieved evidence** to inspect the supporting passage.
- **Fallback.** If Gemini is unavailable or a draft fails validation, [local_llm.py](local_llm.py) can try SmolLM2 on the top passage. If that fails, the app labels and displays the retrieved passage. An explicit Gemini response of `null` leaves that group unanswered.
- **Memory.** Streamlit keeps the conversation and last supported topic in session state. An unrelated question leaves that topic unchanged.

## 3. Example trace

For **“What is a CIBIL credit report?”**, the app searches `data/cibil.npz`. The matching record points to [CIBIL’s report FAQ](https://www.cibil.com/faq/understand-your-credit-score-and-report). Gemini receives the retrieved passage and question. The app checks the returned answer and displays the link from that record.

If the next question is **“What about CRIF?”**, the app reuses the credit report topic and searches `data/crif.npz`. Starting a new conversation with that same follow-up prompts the user to choose a topic.
