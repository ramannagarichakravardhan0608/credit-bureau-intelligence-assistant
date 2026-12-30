# Run the Credit Bureau Intelligence Assistant

You’ll need **Git**, **Python 3.12**, and an internet connection for the first setup. You can try the app without an API key or use your own Google Gemini key to generate answers.

## 1. Clone the repository

Open Terminal on macOS or Linux, or PowerShell on Windows. Run the remaining steps from the project folder.

```sh
git clone https://github.com/ramannagarichakravardhan0608/credit-bureau-intelligence-assistant.git
cd credit-bureau-intelligence-assistant
```

## 2. Create and activate a virtual environment

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 3. Install the dependencies

```sh
python -m pip install -r requirements.txt
```

## 4. Create your private `.env` file

The repository includes [`.env.example`](.env.example) as a template. These commands preserve an existing `.env` file.

**macOS or Linux**

```bash
test -f .env || cp .env.example .env
```

**Windows PowerShell**

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

## 5. Choose how the app answers questions

### Use Google Gemini

Create a key in [Google AI Studio](https://aistudio.google.com/apikey). Open **`.env`** in a text editor and replace the placeholder below with your own key. Keep the other settings from the template.

```dotenv
GEMINI_API_KEY=your_own_api_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
```

Keep your key in `.env` only. Git ignores that file. The public `.env.example` must stay free of credentials.

### Run without an API key

Leave `GEMINI_API_KEY=` empty and make sure neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY` is set in your shell. The app can display relevant passages and source links directly.

For optional local answer generation, run this once to download SmolLM2 (about 726 MB). Leave `HF_LOCAL_FALLBACK=1` in `.env`.

```sh
python local_llm.py
```

## 6. Build the search indexes

```sh
python ingestion.py
```

The first run downloads the MiniLM embedding model if needed. It uses the included [source snapshot](snapshot.json) to create a search index for each bureau in `data/`.

## 7. Start Streamlit

```sh
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) or the local URL printed in your terminal. Try **“What is a CIBIL credit report?”** and then **“What about CRIF?”**. Each supported answer should include a link to the relevant bureau page.

Press **Ctrl+C** in the terminal to stop the server. Next time, open the project folder, activate the existing virtual environment using the activation command in step 2, and run step 7.
