# Demo Video Script — ProvenanceRAG (2 minutes)

Format: terminal screen recording with voiceover. All commands are run
live from a clean checkout; the fallback, if anything misbehaves on
recording day, is to narrate over `demo/DEMO.md` (the captured live
transcript) scrolled in an editor.

| Time | On screen | Narration |
|---|---|---|
| 0:00–0:15 | Title card / README top | "This is ProvenanceRAG. It answers questions over JSON-LD data with Gemma — and it verifies every citation before it shows you the answer." |
| 0:15–0:35 | `python -m trag stats` output | "The corpus is seven JSON-LD documents — software, a person, an event, a dataset, a W3C spec. Ingest expands and flattens them with jsonld-ex into citable nodes. Every node has a stable @id, a type, and a provenance note." |
| 0:35–0:55 | `python -m trag ask "What is jsonld-ex, and who is its author?"` | "Ask a question and retrieval ranks typed nodes — the application first, its author second. Gemma answers only from those nodes and cites every claim." |
| 0:55–1:15 | Provenance table of the same run | "Here is the point of the project: each citation is resolved to a node @id, its type, the file it came from, and the source the facts were taken from. Nothing is taken on faith." |
| 1:15–1:40 | `python -m trag ask "When are submissions due for the 305 CodeFest hackathon?"` | "A 'when' question boosts Event nodes, so the hackathon itself ranks first — and the answer gives the exact deadline, December 31 at 11:45 PM Eastern, cited to the event node." |
| 1:40–1:55 | `python -m trag ask "What is the capital of France?"` | "Ask something outside the corpus and Gemma says the context doesn't contain it — instead of answering from memory. And if a model ever invents a citation, the verifier flags it UNVERIFIED. The pipeline fails closed." |
| 1:55–2:00 | README / repo URL | "ProvenanceRAG: typed context in, verified citations out. Code, tests, and the full transcript are in the repo. Thanks for watching." |

## Recording checklist

- [ ] Terminal font large, window ~120 columns
- [ ] venv activated, `OLLAMA_*` env set, one warm-up `ask` run done off-camera (first cloud call is slow)
- [ ] Run `python -m trag stats` once off-camera too, so the corpus is familiar
- [ ] Keep each command's output on screen long enough to read the provenance table
- [ ] Upload and paste the link into the Devpost submission
