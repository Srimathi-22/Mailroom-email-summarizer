# Mailroom — Email Summarizer (Two-Agent System)

A working ML project that summarizes emails using two cooperating agents,
with both a Python backend and a standalone browser demo.

- **Agent 1 — Summarizer**: uses **TextRank**, a graph-based ranking
  algorithm (the same family as Google's PageRank), applied to sentence
  embeddings to pick the most important sentences from the email.
- **Agent 2 — Critic**: checks the summary against the original email using
  **embedding similarity**, scoring how well the summary covers the
  original content. If coverage is too low, it sends the summary back to
  the Summarizer to include more sentences — a real feedback loop, not a
  one-shot output.

## Project structure
```
email_summarizer.py   → Python pipeline (real sentence-transformers embeddings)
sample_email.txt      → sample input for the Python version
requirements.txt      → Python dependencies
web/index.html        → standalone browser demo (no install, no API key)
```

## Two ways to run it

### 1. Python version (real embeddings, for accuracy)
```bash
pip install -r requirements.txt
python email_summarizer.py
```
Uses `sentence-transformers` (`all-MiniLM-L6-v2`) for embeddings — first run
downloads the model (~80MB), needs internet once.

### 2. Browser demo (`web/index.html`)
Just open the file in any browser — no install, no server, no API key.
It reimplements the same TextRank + coverage-scoring logic in plain
JavaScript (using a lightweight hashing vectorizer instead of a downloaded
model, so it's instant and fully self-contained), and visually walks
through both agents working: sentence ranking, the critic's coverage gauge,
retry attempts, and the final summary.

Good for demos/presentations where you don't want to depend on internet
or installs in the room.

## How the pipeline works
1. Email text is split into sentences.
2. Each sentence is embedded as a vector.
3. **Summarizer**: builds a sentence-similarity graph → runs PageRank →
   picks the top-ranked sentences.
4. **Critic**: embeds original vs. summary sentences → computes a coverage
   score via cosine similarity → approves, or asks for a longer summary.
5. Steps 3–4 repeat (up to a retry limit) until the critic approves.

## Why this design (for presenting/explaining)
- **TextRank** is unsupervised — no training data needed, works on any text.
- The **critic loop** is a self-correction mechanism, the core idea behind
  more advanced agentic AI systems (generate → evaluate → improve).
- The Python version is fully local and free — no API keys required.

### One honest caveat worth knowing
The critic doesn't call a second LLM to judge quality — it checks whether
every sentence in the original is semantically represented somewhere in the
summary, using embedding similarity. That's a real, legitimate ML technique
(and easy to explain), just simpler than an LLM-as-judge approach.

## Try it on a real email
Python: replace `sample_email.txt` with any email text.
Browser: paste any email into the text box, or click "load sample email."
