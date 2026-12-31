# Prototype: Judge Run Guide

ProvenanceRAG is a Python CLI. Everything below was verified from a
clean checkout on Python 3.12.

## 1. Clone and install

```bash
git clone https://github.com/jemsbhai/starter-hackathon-project.git
cd starter-hackathon-project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. See it work without any API key (30 seconds)

```bash
python -m trag stats     # ingest the corpus, list the 7 citable nodes
python -m pytest tests/ -q   # 18 passed, fully offline
```

`demo/DEMO.md` in this repo is a real captured transcript of the live
demo run (Gemma 4 via Ollama Cloud), provenance tables included. Read it
if you skip step 3.

## 3. Ask Gemma a question (needs Gemma access)

Pick one option:

**Option A: Ollama Cloud**

```bash
export OLLAMA_HOST=https://ollama.com
export OLLAMA_API_KEY=<your Ollama Cloud key>
export GEMMA_MODEL=gemma4:31b
```

**Option B: Local Ollama** (https://ollama.com/download)

```bash
ollama pull gemma3:4b
export OLLAMA_HOST=http://localhost:11434
# GEMMA_MODEL defaults to gemma3:4b; no API key needed
```

Then:

```bash
python -m trag ask "What is jsonld-ex, and who is its author?"
python -m trag ask "When are submissions due for the 305 CodeFest hackathon?"
python -m trag demo
```

## What to look for in the output

- The answer cites nodes as `[n1]`, `[n2]`, and so on.
- The **Provenance** section resolves each citation to a node `@id`,
  `@type`, source file, retrieval score, and the document's source note.
  Each citation also passes a support check, judged on its own clause:
  the cited node must attain the best support score for that clause
  among the shown nodes (key values weighted by how few shown nodes
  contain them, plus content-token overlap), or the citation is
  flagged UNSUPPORTED and the result is FAIL-CLOSED.
- Try to break it: ask about something outside the corpus, e.g.
  `python -m trag ask "What is the capital of France?"`. Gemma is
  instructed to answer that the provided context does not contain that
  information rather than answer from memory.

## Troubleshooting

- `ModuleNotFoundError: jsonld_ex`: the venv is not activated, or
  `pip install -r requirements.txt` was skipped.
- HTTP 401 from Ollama Cloud: `OLLAMA_API_KEY` is unset or invalid.
- Slow first answer: the first cloud call can take ~30s while the
  model loads. The client timeout is 300s.
