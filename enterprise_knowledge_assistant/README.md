# Enterprise Knowledge Assistant (RAG) — Gemini Edition (Fixed)

This version fixes a FAISS loading error by letting LangChain manage `index.pkl`.
Use this if you saw: `ValueError: not enough values to unpack (expected 2, got 1)`.

## Quick Start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY
python ingest.py
streamlit run app.py
```
If you ran the old version already, **delete the old `storage/` folder** before re-running:
```bash
rm -rf storage
python ingest.py
```
