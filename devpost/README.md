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
   provenance note pulled from the document itself. Scalar properties
   of nested blank nodes are inlined into the parent under dotted
   paths (`publisher.name`, `author.name`), so those facts stay
   citable through the parent.
2. **Retrieve.** A deterministic stdlib scorer ranks nodes by token
   overlap, with a `name` bonus and a boost when the question's implied
   type (*When?* points to `Event`, *Who?* points to `Person`) matches
   the node's `@type`.
3. **Answer.** Gemma gets the top nodes as numbered context and must
   answer only from them, citing every factual claim as `[n1]`, `[n2]`,
   and so on.
4. **Verify.** Citations are parsed and checked in two stages. Stage 1:
   the label must resolve to one of the retrieved nodes, or it is
   UNVERIFIED. Stage 2: the cited node's text must support the claim,
   checked by matching the citing sentence's key values (numbers,
   dates, capitalized multiword phrases) against the node, with a
   token-overlap fallback. A resolved citation that fails is
   UNSUPPORTED, and the node that does hold the values is named as the
   likely correct citation. Either failure marks the result
   FAIL-CLOSED. Nothing unverifiable passes silently.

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
- **Tests.** A 14-test pytest suite that runs completely offline:
  ingest counts and types, property survival through expansion,
  blank-node inlining, retrieval ranking, determinism, the label
  verifier on valid, invented, and mixed citations, and the
  claim-support checker on supported, swapped, invented, and
  possessive-name claims.

## Challenges I ran into

- **Remote contexts.** My first corpus draft used
  `"@context": "https://schema.org"`, and expansion tried to fetch it.
  Dead on arrival offline, and non-deterministic online. The fix: every
  corpus document carries an inline context mapping its terms to
  schema.org IRIs. Expansion is now hermetic and testable.
- **Citable vs. present.** Flattening produces nested nodes (an author
  inside an application) that have no `@id` of their own. A node you
  can't point at is a node you can't cite, so blank nodes get no record
  of their own. The first evaluation showed the cost: the JSON-LD 1.1
  publisher lives in a nested Organization node, so its name never
  reached the model and the question went unanswered. The fix keeps
  the citable-only rule and inlines the blank node's scalar
  properties into the parent under dotted paths, recorded on the
  parent so provenance stays honest. The rerun answers that question
  with a verified citation.
- **Making verification mean something.** It is easy to "check"
  citations against the whole corpus. That is not a check. Verification
  here runs against exactly the nodes Gemma was shown, so a citation to
  real but unretrieved content still fails. The model can only cite what
  it was given.

## Accomplishments that I'm proud of

- End-to-end fail-closed citation verification, in two stages: labels
  must resolve, and the cited node must support the claim. Invented
  citations are caught and flagged, and the test suite demonstrates
  both stages.
- The whole pipeline runs from a cold clone with two commands, and the
  test suite passes with no network and no API key.
- A measured evaluation, not just a demo, and a fix loop driven by it.
  I ran the pipeline on a 20-question set (single-node, cross-node
  synthesis, paraphrases, and out-of-corpus traps) against Gemma 4 on
  Ollama Cloud. The first run exposed two weaknesses: the verifier
  checked labels only (swapped citations: 0 of 3 caught), and one
  question's answer sat in a blank node the model never saw. I fixed
  both and reran the full set. Run 2: all 15 answerable questions
  answered, retrieval placed every expected node at rank 1 or 2, 18
  citations issued with 17 verified at both stages and 0 unverified,
  all 5 trap questions declined, and swapped-citation detection up to
  2 of 3. The one unsupported citation and the one missed swap are
  analyzed, not hidden, in `experiments/RESULTS.md` in the repo.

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
- **Sharper support checks.** Claim-level verification is in (see
  above); the open problems are per-clause attribution, so a citation
  is judged against its own clause rather than its whole sentence,
  and weighing which of several nodes that contain a value is the
  best source for it. jsonld-ex confidence algebra is a natural fit
  for the scoring side.
- **Streaming answers with live verification.** Flag unverified
  sentences as they are produced rather than after the fact.

## Built with

- Gemma (gemma4:31b via Ollama Cloud; gemma3:4b locally)
- Python 3.12
- jsonld-ex 0.7.5
- JSON-LD 1.1 / schema.org vocabulary
- pytest
