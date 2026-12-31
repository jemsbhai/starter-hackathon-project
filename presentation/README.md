# Presentation Outline — ProvenanceRAG (8 slides)

1. **Title** — ProvenanceRAG: typed-context RAG over JSON-LD, answered
   by Gemma. Every claim cited, every citation verified.
2. **The problem** — RAG systems return fluent answers with decorative
   citations. If the source doesn't say it — or doesn't exist — the
   answer is a liability, not a feature.
3. **The insight** — In structured data, every fact already has an
   identity (`@id`) and a type (`@type`). Build the pipeline so those
   survive all the way to the answer.
4. **How it works** — Diagram: corpus → jsonld-ex ingest → deterministic
   type-aware retrieval → Gemma answers from numbered nodes → citation
   verifier (fail-closed).
5. **Demo** — The 305 CodeFest deadline question: Event node ranked
   first by the type boost; answer cites it; provenance table resolves
   the citation to file and source.
6. **Why Gemma** — Gemma does the cross-node reading comprehension
   (application + its author; event + its sponsor). Everything else is
   deterministic, so Gemma's output is the only thing to check — and it
   is checked.
7. **Proof it works** — 9 offline tests (ingest, retrieval ranking,
   verifier on valid/invented/mixed citations); live transcript in
   `demo/DEMO.md`; runs from a cold clone in two commands.
8. **What's next** — Claim-level verification (does the node actually
   support the value?), Wikidata-scale ingest, jsonld-ex vector search
   as a second retrieval arm. Repo link + thanks.
