# Live Demo Transcript — ProvenanceRAG

Real output of the ProvenanceRAG demo pipeline, captured from a live run
against **Gemma 4 (gemma4:31b)** on Ollama Cloud on **December 31, 2026**
(21:36 UTC). Not edited, not mocked: the answers below are the model's
own words, and the provenance tables are produced by the citation
verifier. Headline result: **3 questions, 5 citations, 5 verified,
0 unverified.**

Reproduce it yourself with `python -m trag demo` (see
[../prototype/README.md](../prototype/README.md)).

```text
Transcript captured: 2026-12-31T21:36:47.747098+00:00
Model: gemma4:31b via Ollama Cloud (https://ollama.com)
Corpus: 7 documents, 7 citable nodes

===== Demo question 1 of 3 =====

Q: What is jsonld-ex, and who is its author?

A: jsonld-ex is a Python [n1] developer application [n1] that provides JSON-LD 1.2 extensions for AI/ML, including security hardening for linked data, provenance, FHIR R4 interoperability across 31 resource types, and confidence algebra (Subjective Logic) [n1]. Its author is Muntaser Syed [n2].

Provenance:
  [n1] https://pypi.org/project/jsonld-ex/ | @type: SoftwareApplication | source file: jsonld-ex.jsonld | retrieval score: 8.50
       source: PyPI project page for jsonld-ex, version 0.7.5 (pypi.org/project/jsonld-ex)
  [n2] https://muntasersyed.com/ | @type: Person | source file: muntaser-syed.jsonld | retrieval score: 6.25
       source: muntasersyed.com, the author's public website
  RESULT: all 2 citation(s) verified against the corpus.

===== Demo question 2 of 3 =====

Q: How can I run Gemma models on my own computer?

A: You can run Gemma models on your own computer using Ollama, which allows you to download, run, and serve open models from the command line or through a local API [n2]. Additionally, Gemma models are designed to run on workstations and laptops [n1].

Provenance:
  [n1] https://ai.google.dev/gemma | @type: SoftwareApplication | source file: gemma.jsonld | retrieval score: 9.75
       source: Google AI for Developers, Gemma documentation (ai.google.dev/gemma)
  [n2] https://ollama.com/ | @type: SoftwareApplication | source file: ollama.jsonld | retrieval score: 8.25
       source: ollama.com and the Ollama GitHub repository (MIT License)
  RESULT: all 2 citation(s) verified against the corpus.

===== Demo question 3 of 3 =====

Q: When are submissions due for the 305 CodeFest hackathon, and who sponsors it?

A: Submissions for the 305 CodeFest hackathon are due Thursday, December 31, 2026 at 11:45 PM ET [n1]. The event is sponsored by Code Crunch Worldwide and GDG on Campus FIU (Google Developer Group at Florida International University) [n1].

Provenance:
  [n1] https://305codefestdec2026.devpost.com/ | @type: Event | source file: codefest-305.jsonld | retrieval score: 13.00
       source: Official competition rules, Kaggle: Build with Gemma: 305 CodeFest Dec 2026 (kaggle.com/competitions/build-with-gemma-305-code-fest-dec-2026)
  RESULT: all 1 citation(s) verified against the corpus.

===== End of transcript =====
```
