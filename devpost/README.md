# Devpost Write-Up: ProvenanceRAG

**Project name:** ProvenanceRAG

**Tagline:** Typed-context RAG over JSON-LD, answered by Gemma. Every claim cited, every citation verified.

**Event:** 305 CodeFest: Build with Gemma (December 2026), Session B (virtual)
**Track:** Build with Gemma
**Team:** Solo. Muntaser Syed (PhD candidate, Florida Institute of Technology)

---

## Inspiration

I work on JSON-LD tooling (the jsonld-ex library) and on governance for
AI agents. The same failure shows up in both places. A model produces a
fluent answer, attaches something that looks like a source, and nobody
checks whether the source actually says that, or whether it exists at
all. Structured data is the one place where that excuse disappears.
Every fact in a JSON-LD graph already has an identity (`@id`) and a type
(`@type`). I wanted to build the RAG pipeline that takes that seriously:
if a claim can't be traced to a node, it doesn't ship.

## What it does

ProvenanceRAG answers questions over a corpus of JSON-LD documents in
four steps:

1. **Ingest.** Documents are expanded and flattened with jsonld-ex into
   citable node records: `@id`, `@type`, properties, source file, and a
   provenance note pulled from the document itself.
2. **Retrieve.** A deterministic stdlib scorer ranks nodes by token
   overlap, with a `name` bonus and a boost when the question's implied
   type (*When?* points to `Event`, *Who?* points to `Person`) matches
   the node's `@type`.
3. **Answer.** Gemma gets the top nodes as numbered context and must
   answer only from them, citing every factual claim as `[n1]`, `[n2]`,
   and so on.
4. **Verify.** Citations are parsed and checked against the retrieved
   set. An unresolvable citation is printed as UNVERIFIED and the result
   is marked FAIL-CLOSED. Nothing unverifiable passes silently.

The demo corpus is seven small documents: the jsonld-ex library, its
author, Gemma, Ollama, this hackathon, Wikidata, and the W3C JSON-LD 1.1
Recommendation. It is small enough that a judge can verify every answer
by eye in seconds.

## How I built it

- **Python 3.12.** Runtime dependencies are deliberately minimal: the
  stdlib plus **jsonld-ex 0.7.5** for JSON-LD expansion, flattening, and
  provenance extraction.
- **Gemma via Ollama.** The live demo runs **gemma4:31b** on Ollama
  Cloud. The same code defaults to a local `gemma3:4b` for anyone who
  clones the repo. Gemma is the answering engine. It reconciles facts
  across nodes and writes the cited answer. Everything around it is
  deterministic, so Gemma's output is the only thing that needs
  checking, and the verifier checks it.
- **Retrieval without embeddings.** Token overlap plus type hints. On a
  typed corpus, the `@type` signal does much of the work embeddings
  usually do, and the scorer stays fully inspectable, which fits the
  point of the project.
- **Tests.** A 9-test pytest suite that runs completely offline:
  ingest counts and types, property survival through expansion,
  retrieval ranking, determinism, and the citation verifier on valid,
  invented, and mixed citations.

## Challenges I ran into

- **Remote contexts.** My first corpus draft used
  `"@context": "https://schema.org"`, and expansion tried to fetch it.
  Dead on arrival offline, and non-deterministic online. The fix: every
  corpus document carries an inline context mapping its terms to
  schema.org IRIs. Expansion is now hermetic and testable.
- **Citable vs. present.** Flattening produces nested nodes (an author
  inside an application) that have no `@id` of their own. A node you
  can't point at is a node you can't cite, so ingest keeps only nodes
  with stable IRIs and says so in the docs.
- **Making verification mean something.** It is easy to "check"
  citations against the whole corpus. That is not a check. Verification
  here runs against exactly the nodes Gemma was shown, so a citation to
  real but unretrieved content still fails. The model can only cite what
  it was given.

## Accomplishments that I'm proud of

- End-to-end fail-closed citation verification. Invented citations are
  caught and flagged, and the test suite demonstrates it.
- The whole pipeline runs from a cold clone with two commands, and the
  test suite passes with no network and no API key.
- A measured evaluation, not just a demo. I ran the pipeline on a
  20-question set (single-node, cross-node synthesis, paraphrases, and
  out-of-corpus traps) against Gemma 4 on Ollama Cloud. Retrieval
  placed every expected node at rank 1 or 2. The model issued 17
  citations and all 17 verified. It declined all 5 trap questions
  instead of answering from memory. Full methodology and tables are in
  `experiments/RESULTS.md` in the repo.

## What I learned

Writing the corpus against a real JSON-LD processor was a stricter test
than any hand-rolled parser would have been. It surfaced modeling
mistakes (remote contexts, unidentifiable nested nodes) immediately.

Constraining an LLM turned out to be a systems problem, not a prompt
problem. The prompt asks for citations. The verifier is what makes them
real.

## What's next

- **Larger corpora.** Ingest a full knowledge graph (a Wikidata slice,
  for example) and add jsonld-ex vector search as a second retrieval
  arm, scored against the deterministic baseline.
- **Claim-level verification.** Check not just that a citation exists,
  but that the cited node's properties actually support the claim's
  values (dates, names, numbers). jsonld-ex confidence algebra is a
  natural fit.
- **Streaming answers with live verification.** Flag unverified
  sentences as they are produced rather than after the fact.

## Built with

- Gemma (gemma4:31b via Ollama Cloud; gemma3:4b locally)
- Python 3.12
- jsonld-ex 0.7.5
- JSON-LD 1.1 / schema.org vocabulary
- pytest
