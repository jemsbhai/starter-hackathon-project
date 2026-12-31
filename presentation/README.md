# Presentation Outline: ProvenanceRAG (8 slides)

1. **Title.** ProvenanceRAG: typed-context RAG over JSON-LD, answered
   by Gemma. Every claim cited, every citation verified.
2. **The problem.** RAG systems return fluent answers with decorative
   citations. If the source doesn't say it, or doesn't exist, the
   answer is a liability, not a feature.
3. **The insight.** In structured data, every fact already has an
   identity (`@id`) and a type (`@type`). Build the pipeline so those
   survive all the way to the answer.
4. **How it works.** Diagram: corpus, jsonld-ex ingest, deterministic
   type-aware retrieval, Gemma answers from numbered nodes, citation
   verifier (fail-closed).
5. **Demo.** The 305 CodeFest deadline question: the Event node ranked
   first by the type boost, the answer cites it, and the provenance
   table resolves the citation to file and source.
6. **Why Gemma.** Gemma does the cross-node reading comprehension
   (application plus its author; event plus its sponsor). Everything
   else is deterministic, so Gemma's output is the only thing to check,
   and it is checked.
7. **Proof it works.** 18 offline tests (ingest, retrieval ranking,
   both verifier stages, per-clause attribution). A 20-question live
   evaluation: all 18 citations verified, traps declined 5 of 5.
   Live transcript in `demo/DEMO.md`. Runs from a cold clone in two
   commands.
8. **What's next.** Semantic support scoring beyond lexical match,
   Wikidata-scale ingest, jsonld-ex vector search as a second
   retrieval arm. Repo link and thanks.
