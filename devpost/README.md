# Devpost Write-Up — ProvenanceRAG

**Project name:** ProvenanceRAG

**Tagline:** Typed-context RAG over JSON-LD, answered by Gemma — every claim cited, every citation verified.

**Event:** 305 CodeFest: Build with Gemma (December 2026) — Session B (virtual)
**Track:** Build with Gemma
**Team:** Solo — Muntaser Syed (PhD candidate, Florida Institute of Technology)

---

## Inspiration

I work on JSON-LD tooling (the jsonld-ex library) and on governance for
AI agents, and the same failure keeps showing up in both worlds: a model
produces a fluent answer, attaches something that looks like a source,
and nobody checks whether the source actually says that — or exists at
all. Structured data is the one place where that excuse disappears.
Every fact in a JSON-LD graph already has an identity (`@id`) and a type
(`@type`). I wanted to build the RAG pipeline that takes that seriously:
if a claim can't be traced to a node, it doesn't ship.

## What it does

ProvenanceRAG answers questions over a corpus of JSON-LD documents in
four steps:

1. **Ingest** — documents are expanded and flattened with jsonld-ex into
   citable node records (`@id`, `@type`, properties, source file, and a
   provenance note pulled from the document itself).
2. **Retrieve** — a deterministic stdlib scorer ranks nodes by token
   overlap, with a `name` bonus and a boost when the question's implied
   type (*When?* → `Event`, *Who?* → `Person`) matches the node's
   `@type`.
3. **Answer** — Gemma gets the top nodes as numbered context and must
   answer only from them, citing every factual claim as `[n1]`, `[n2]`, …
4. **Verify** — citations are parsed and checked against the retrieved
   set. An unresolvable citation is printed as UNVERIFIED and the result
   is marked FAIL-CLOSED. Nothing unverifiable passes silently.

The demo corpus is seven small documents (the jsonld-ex library, its
author, Gemma, Ollama, this hackathon, Wikidata, and the W3C JSON-LD 1.1
Recommendation) — small enough that a judge can verify every answer by
eye in seconds.

## How I built it

- **Python 3.12**, runtime dependencies deliberately minimal: the stdlib
  plus **jsonld-ex 0.7.5** for JSON-LD expansion, flattening, and
  provenance extraction.
- **Gemma via Ollama**: the live demo runs **gemma4:31b** on Ollama
  Cloud; the same code defaults to a local `gemma3:4b` for anyone who
  clones the repo. Gemma is the answering engine — it reconciles facts
  across nodes and writes the cited answer. Everything around it is
  deterministic, so Gemma's output is the only thing that needs checking,
  and the verifier checks it.
- **Retrieval without embeddings**: token overlap + type hints. On a
  typed corpus, the `@type` signal does much of the work embeddings
  usually do — and the scorer is fully inspectable, which fits the
  project's point.
- **Tests**: a 9-test pytest suite that runs completely offline —
  ingest counts and types, property survival through expansion,
  retrieval ranking, determinism, and the citation verifier on valid,
  invented, and mixed citations.

## Challenges I ran into

- **Remote contexts.** My first corpus draft used
  `"@context": "https://schema.org"`, and expansion tried to fetch it —
  dead on arrival offline and non-deterministic online. Fix: every
  corpus document carries an inline context mapping its terms to
  schema.org IRIs. Expansion is now hermetic and testable.
- **Citable vs. present.** Flattening produces nested nodes (an author
  inside an application) that have no `@id` of their own. A node you
  can't point at is a node you can't cite, so ingest keeps only nodes
  with stable IRIs and says so in the docs.
- **Making verification mean something.** It's easy to "check" citations
  against the whole corpus; that's not a check. Verification here runs
  against exactly the nodes Gemma was shown, so a citation to real but
  unretrieved content still fails — the model can only cite what it was
  given.

## Accomplishments that I'm proud of

- End-to-end fail-closed citation verification: invented citations are
  caught and flagged, demonstrated by the test suite.
- The whole pipeline runs from a cold clone with two commands, and the
  test suite passes with no network and no API key.
- Retrieval with zero embeddings ranks the correct node first on every
  demo question — the `@type` boost does real work.

## What I learned

- JSON-LD expansion is a stricter test of a document than any hand-rolled
  parser: writing the corpus against a real processor surfaced modeling
  mistakes (remote contexts, unidentifiable nested nodes) immediately.
- Constraining an LLM is a systems problem, not a prompt problem. The
  prompt asks for citations; the verifier is what makes them real.

## What's next

- **Larger corpora**: ingest a full knowledge graph (e.g. a Wikidata
  slice) and add jsonld-ex vector search as a second retrieval arm,
  scored against the deterministic baseline.
- **Claim-level verification**: check not just that a citation exists,
  but that the cited node's properties actually support the claim's
  values (dates, names, numbers) — jsonld-ex confidence algebra is a
  natural fit.
- **Streaming answers with live verification**, flagging unverified
  sentences as they are produced rather than after.

## Built with

- Gemma (gemma4:31b via Ollama Cloud; gemma3:4b locally)
- Python 3.12
- jsonld-ex 0.7.5
- JSON-LD 1.1 / schema.org vocabulary
- pytest
