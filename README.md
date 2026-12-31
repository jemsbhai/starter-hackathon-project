<h1 align="center">ProvenanceRAG</h1>
<h3 align="center"><em>Typed-context RAG over JSON-LD, answered by Gemma. Every claim cited, every citation verified.</em></h3>

<p align="center"><img src="assets/thumb.png" alt="ProvenanceRAG: demo and evaluation headline results" width="720"></p>

---

**Path: technical.** ProvenanceRAG is a working system with a clear
repository, setup steps, and a feature demo.

## Submission links

- Devpost: https://devpost.com/software/provenancerag
- Kaggle writeup: https://www.kaggle.com/competitions/build-with-gemma-305-code-fest-dec-2026/writeups/provenancerag
- Demo video (short): https://youtu.be/S-CGNCQJ17g
- Backup video (5 min): https://youtu.be/fyqcH6_Qqog
- Full walkthrough (10 min): https://youtu.be/-5Rxj4wPs70
- Slides: https://drive.google.com/file/d/1jsnQ4x5RaF2sb_84o3l3LlkfcNEzGY7Z/view?usp=sharing

## What it does

ProvenanceRAG answers questions over a corpus of **JSON-LD documents**,
the machine-readable linked-data format used across the web. The model
does not get to improvise. The pipeline:

1. **Ingest.** Each JSON-LD document is expanded and flattened with
   [jsonld-ex](https://pypi.org/project/jsonld-ex/), producing one record
   per node that carries a stable `@id`. Every node keeps its `@type`,
   its properties, the file it came from, and a provenance note extracted
   from the document itself. Facts that live in nested blank nodes (a
   publisher, an author) are inlined into the parent record under dotted
   paths like `publisher.name`, so they stay citable through the parent
   instead of being dropped.
2. **Retrieve.** A deterministic, stdlib-only scorer ranks nodes for the
   question: token overlap, a bonus for matches in a node's `name`, and a
   boost when the question's implied type (*When?* points to `Event`,
   *Who?* points to `Person`) matches the node's `@type`.
3. **Answer.** Gemma receives the top nodes as numbered context (`[n1]`,
   `[n2]`, and so on) and must answer **only** from them, citing every
   factual claim.
4. **Verify.** Citations are parsed out of Gemma's reply and checked in
   two stages. Stage 1: the label must resolve to one of the retrieved
   nodes, or it is printed as **UNVERIFIED**. Stage 2: the cited node
   must actually support the claim, judged per clause, not per
   sentence. The citing sentence is split into clauses, each citation
   is attributed to its own clause, and support is scored across all
   shown nodes: the clause's key values (numbers, dates, capitalized
   multiword phrases) count more the fewer shown nodes contain them,
   and the clause's content-token overlap with the node is added. A
   citation passes only when its node attains the best score (ties
   allowed). A resolved citation that fails is printed as
   **UNSUPPORTED**, with the best-scoring node named as the likely
   correct citation. Either failure marks the result FAIL-CLOSED. A
   claim the pipeline cannot check never passes silently.

## Why provenance

Most RAG demos treat retrieval as plumbing and trust whatever the model
says at the end. A fluent answer with an invented source is worse than no
answer at all. That matters most with structured data, where every fact
already has an identity (`@id`) and a type (`@type`). ProvenanceRAG keeps
that structure intact from end to end: retrieval is type-aware, context
is labeled by `@id`, and verification is a hard gate.

## How Gemma is used

Gemma does the actual answering. It reads across the typed context,
reconciles facts that live in different nodes (a `SoftwareApplication`
and its `Person` author, say), writes the answer, and attaches the
citations. Everything around it is deterministic on purpose. Gemma is
the only creative component in the system, and the citation verifier is
what keeps that creativity honest. The demo runs **Gemma 4
(gemma4:31b)** via Ollama Cloud. Locally it defaults to `gemma3:4b` on a
self-hosted Ollama.

## Architecture

![Pipeline diagram: corpus, ingest, retrieve, Gemma answer, verify, with output and fail-closed branches](assets/architecture.png)

```
corpus/*.jsonld ──▶ trag.ingest ──▶ Node records (@id, @type, props,
   (jsonld-ex          │             source file, provenance note)
    expand/flatten)     │
                        ▼
question ──▶ trag.retrieve ──▶ top-k nodes, scored, type-boosted
                        │
                        ▼
             trag.ask ──▶ prompt with [n1..nk] context ──▶ Gemma (Ollama)
                        │
                        ▼
             citation parser + verifier ──▶ answer + provenance table
                                            (or UNVERIFIED / FAIL-CLOSED)
```

| Module | Role |
|---|---|
| `trag/ingest.py` | JSON-LD expansion/flattening via jsonld-ex; builds citable node records |
| `trag/retrieve.py` | Deterministic token-overlap retrieval with type hints |
| `trag/gemma_client.py` | Minimal Ollama chat client (stdlib `urllib`) |
| `trag/ask.py` | Prompt construction, citation parsing, verification, rendering |
| `trag/__main__.py` | CLI: `stats`, `ask`, `demo` |
| `trag/corpus/` | 7 JSON-LD documents (schema.org types) with source notes |

## The corpus

Seven small documents with public, verifiable facts. The set is small on
purpose: every answer can be checked by a human in seconds.

![Output of python -m trag stats: 7 documents ingested, 7 citable nodes listed with their types and files](assets/shot-stats.png)

| File | `@type` | Subject |
|---|---|---|
| `jsonld-ex.jsonld` | SoftwareApplication | the jsonld-ex library (PyPI) |
| `muntaser-syed.jsonld` | Person | the author |
| `gemma.jsonld` | SoftwareApplication | Google's Gemma model family |
| `ollama.jsonld` | SoftwareApplication | Ollama |
| `codefest-305.jsonld` | Event | this hackathon, incl. the submission deadline |
| `wikidata.jsonld` | Dataset | Wikidata |
| `json-ld-11.jsonld` | ScholarlyArticle | the W3C JSON-LD 1.1 Recommendation |

Each document carries a `source` note naming where its facts came from.
Ingest extracts it with jsonld-ex's `get_provenance`, and the provenance
table prints it next to every citation.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Configure Gemma access (either option):

```bash
# Option A: Ollama Cloud
export OLLAMA_HOST=https://ollama.com
export OLLAMA_API_KEY=<your key>
export GEMMA_MODEL=gemma4:31b

# Option B: local Ollama (https://ollama.com/download)
ollama pull gemma3:4b
export OLLAMA_HOST=http://localhost:11434
# GEMMA_MODEL defaults to gemma3:4b
```

## Run

```bash
python -m trag stats     # ingest the corpus, print nodes (no model needed)
python -m trag ask "When are submissions due for the 305 CodeFest hackathon?"
python -m trag demo      # the three canned demo questions
```

## Example output

```
Q: When are submissions due for the 305 CodeFest hackathon, and who sponsors it?

A: Submissions for the 305 CodeFest hackathon are due Thursday,
December 31, 2026 at 11:45 PM ET [n1]. The event is sponsored by Code
Crunch Worldwide and GDG on Campus FIU (Google Developer Group at
Florida International University) [n1].

Provenance:
  [n1] https://305codefestdec2026.devpost.com/ | @type: Event | source file: codefest-305.jsonld | retrieval score: 13.00
       source: Official competition rules, Kaggle: Build with Gemma: 305 CodeFest Dec 2026
  RESULT: all 1 citation(s) verified against the corpus.
```

(Full live transcript: [demo/DEMO.md](demo/DEMO.md).)

![A full live answer with its provenance table: two citations, both verified](assets/shot-qa.png)

And the failure mode, from the verifier stress test in
`experiments/`: a real answer whose first citation was replaced with
an invented label.

![A corrupted answer flagged UNVERIFIED and marked FAIL-CLOSED by the verifier](assets/shot-failclosed.png)

## Experiments

The final pipeline was run against a 20-question evaluation set
(single-node questions, cross-node synthesis, paraphrases, and
out-of-corpus traps) with Gemma 4 on Ollama Cloud. Headline numbers:

- Retrieval put every expected node in the top 4, at rank 1 or 2
  (rank 1 for 15 of the 19 expected-node instances).
- All 15 answerable questions were answered. 18 citations issued,
  and every one verified at both stages: 0 unsupported, 0
  unverified.
- All 5 trap questions were declined. The model answered none of
  them from memory.
- Offline ablations: the `@type` boost changed nothing in Recall@3
  or MRR on this corpus (1.0000 with and without it). The verifier
  stress test caught invented labels and citations to unretrieved
  nodes every time (15 of 15 each), and swapped-label citations in
  2 of 3 cases. The missed swap is a sentence where both nodes are
  cited on the same clause and both genuinely support it, so
  trading the labels is not an error; RESULTS.md analyzes the case.

![Headline experiment results table: live run, retrieval ablation, verifier stress test](assets/shot-experiments.png)

Methodology, the full tables, the limitations, and the earlier
runs that shaped the design: [experiments/RESULTS.md](experiments/RESULTS.md).

## Tests

Fully offline. No network, no API key:

```bash
python -m pytest tests/ -q
# 18 passed
```

The suite covers ingest counts and types, property survival through
expansion, blank-node inlining, retrieval ranking for targeted
questions, determinism, the label verifier on valid, invented, and
mixed citations, and the claim-support checker on supported, swapped,
invented, and possessive-name claims, including per-clause
attribution on a two-claim sentence and discriminative scoring on a
clause whose only key value sits in two nodes at once.

## Repository map

```
├── README.md            ← this file
├── assets/              ← thumbnail, screenshots, pipeline diagram
├── trag/                ← the ProvenanceRAG package + JSON-LD corpus
├── tests/               ← offline pytest suite
├── experiments/         ← 20-question evaluation, live run, ablations
├── demo/DEMO.md         ← captured live demo transcript
├── devpost/             ← Devpost write-up
├── prototype/           ← judge setup/run guide
├── presentation/        ← slide outline
└── demo-video/          ← 2-minute demo script
```

Built for **305 CodeFest: Build with Gemma (December 2026)**, Session B
(virtual). Solo project by Muntaser Syed.
