# AI Cybersecurity Investigation Agent

An ISO knowledge assistant for supplied PDF and Excel sources. It uses local
ChromaDB retrieval and Sentence Transformers embeddings before Gemini generates an
answer.

The Evidence Assessment tab accepts PDF, DOCX, XLSX, TXT, MD, or CSV uploads.
Select a clause or control, upload evidence, and the app compares the document
against retrieved ISO requirements. Results use a preliminary status: Fully Met,
Partially Met, Not Met, or Inconclusive. This does not produce certification or
an auditor's conclusion.

The ISO Question chat also includes a native attachment button for PDF, DOCX,
XLSX, TXT, MD, and CSV files. Include the target clause or control in the chat
message, for example: `Does this evidence meet Clause 5.1?`.
For general document questions—such as `What does this document indicate?`—
attach the file without a clause. The assistant summarizes only facts supported
by the uploaded document and cites uploaded PDF page markers or XLSX sheet/row
details when available.

## Public-source notice

The supplied ISO PDFs and workbook are included only where redistribution is
authorized. ISO standards and licensed PDF copies may be protected by copyright.
Verify redistribution rights before publishing or forking a public repository.
This project does not grant rights to redistribute those files.

PDF passages cite the source filename and PDF page. Excel passages cite the
workbook filename, sheet, and row. The workbook index uses only Objective,
Clause/Control, and Required evidences columns; finding and CAPA columns are
excluded. Excel evidence is suggested audit evidence, not a mandatory ISO
requirement.

## Requirements

- Python 3.12
- A Gemini API key is required to use the chat. The API health endpoint does not
  require a key.
- PDF or XLSX sources must be present under `iso_documents/`.
- The first indexing run may download `sentence-transformers/all-MiniLM-L6-v2`.

## Setup (Windows PowerShell)

From the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `GEMINI_API_KEY` in `.env`. Never commit `.env` or put API keys in source code.
The default model is `gemini-3.5-flash-lite`; use a currently supported model if
you change `GEMINI_MODEL`.

## Deploy publicly with Streamlit Community Cloud

1. Sign in at <https://share.streamlit.io/> using the GitHub account that owns
   this repository.
2. Select **Create app**, then choose repository
   `07-Deepak/ISO-Knowledge-Assistant`, branch `main`, and app file
   `frontend/app.py`.
3. In **Advanced settings**, choose Python 3.12.
4. Add these values in the app's **Secrets** settings (paste your real key only
   into the private Secrets editor; never commit it):

   ```toml
   GEMINI_API_KEY = "your-real-key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```

5. Deploy. Streamlit Cloud will provide the final public URL after the build
   succeeds.

The app is public, so anyone with its URL can open it. Do not upload confidential
company evidence: uploaded documents are sent to the Gemini API for analysis.
Review your organization's data-handling rules before sharing the app or using
real audit evidence.

If PowerShell blocks virtual-environment activation, run commands using the
environment's interpreter directly, for example:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Start the applications

Run the API from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

The health endpoint is at <http://127.0.0.1:8000/health>; interactive API
documentation is at <http://127.0.0.1:8000/docs>.

In a second terminal, start the Streamlit chat:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

## Run the smoke tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover API health, PDF/Excel extraction, Chroma retrieval, citation
metadata, and Gemini request construction. Mock Gemini tests do not make external
API calls.

## Project layout

```text
backend/
  agents/       Future agent orchestration
  database/     Future SQLite metadata and chat history
  rag/          PDF/Excel extraction and ChromaDB retrieval
  services/     Source-grounded Gemini API integration
  tools/        Future agent tools
  config.py     Environment-based settings
  main.py       FastAPI app and health endpoint
frontend/
  app.py        Streamlit Gemini chat
  data/         Reserved for frontend data
  pages/        Reserved for Streamlit pages
iso_documents/  Reserved for supplied source documents
reports/        Reserved for generated reports
tests/          Document, retrieval, API, and Gemini smoke tests
vector_store/   Persistent local ChromaDB index
```
