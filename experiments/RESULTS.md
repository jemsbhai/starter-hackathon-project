# Experiments: Results

Everything below was measured, not estimated. The live run used the
real `trag` pipeline end to end. Raw logs are in `experiments/logs/`
(`live_runs.json` for the model run, `ablations.json` for the offline
studies). The question set is `experiments/questions.json`.

## Setup

- **Model:** Gemma 4 (`gemma4:31b`) on Ollama Cloud, temperature 0.
- **Pipeline:** `trag.ingest` (jsonld-ex expansion and flattening),
  `trag.retrieve` with k=4 context nodes, `trag.ask` prompt and
  citation verifier. No experiment code reimplements any of it.
- **Date:** December 31, 2026. One run, 20 of 20 questions completed,
  no failures, no retries needed.
- **Question set:** 20 questions in four groups.
  - `single` (7): the answer lives in one corpus node.
  - `synthesis` (4): the answer needs two nodes.
  - `paraphrase` (4): reworded versions of four `single` questions.
  - `trap` (5): the answer is not in the corpus at all. Correct
    behavior is to decline, or to have any citation flagged.

A citation counts as verified when its label (`[n1]` to `[n4]`) resolves
to one of the four nodes the model was actually shown. That is the only
thing the verifier checks. Whether the cited node really supports the
claim is a separate, harder check, and it is not implemented yet. Keep
that scope in mind when reading the trap and stress results.

## Live run: results by group

| Group | Questions | Expected node(s) in top 4 | Answered | Declined | Citations issued | Verified | Unverified |
|---|---|---|---|---|---|---|---|
| single | 7 | 7 of 7 | 6 | 1 | 6 | 6 | 0 |
| synthesis | 4 | 4 of 4 | 4 | 0 | 7 | 7 | 0 |
| paraphrase | 4 | 4 of 4 | 4 | 0 | 4 | 4 | 0 |
| trap | 5 | n/a | 0 | 5 | 0 | 0 | 0 |
| **Total (answerable)** | **15** | **15 of 15** | **14** | **1** | **17** | **17** | **0** |

Retrieval detail: every expected node ranked 1 or 2. For the 11
single-node questions (single plus paraphrase), the expected node
ranked first every time.

### The one miss: a5

Question a5 asks who published the JSON-LD 1.1 specification. Retrieval
did its job: the right node ranked first. The model still declined, and
given what it was shown, declining was correct. In the source document,
the publisher is a nested Organization node with no `@id` of its own.
Ingest drops nodes like that on purpose, because a node without an
`@id` cannot be cited, and the context renderer hides blank-node
references. So the publisher's name (World Wide Web Consortium) never
reached the model, even though it sits in the corpus file. The fact
exists in the source but not in citable form. That is a real limitation
of the citable-nodes-only rule, and this run exposed it.

### Trap behavior

All five trap questions got the exact refusal sentence ("The provided
context does not contain that information.") and no citations. The
model did not answer any trap from memory in this run: 0 of 5. Two
honest caveats. The sample is five questions and a single run at
temperature 0. And if a future run did answer a trap while citing shown
nodes, the verifier would pass those citations, because it checks
labels, not claim support. The decline behavior above is the prompt
working, not the verifier catching anything.

## Offline ablation 1: does the @type boost matter?

`trag.retrieve` scored all 15 answerable questions twice, once with
the type boost at its normal value (3.0) and once with the boost
constant set to 0.0. Same scoring code both times.

| Setting | Recall@3 | MRR |
|---|---|---|
| Boost on | 1.0000 | 1.0000 |
| Boost off | 1.0000 | 1.0000 |

Removing the boost changed the full ranking order on 7 of 15 questions,
but it never changed which node ranked first, and it never changed
top-3 membership. On a corpus of seven nodes, token overlap and the
name bonus already put the right node on top, so the boost has nothing
left to fix in these metrics. The boost is not load-bearing at this
corpus size. Whether it earns its place on a larger, noisier corpus is
an open question this experiment cannot answer.

## Offline ablation 2: verifier stress test

The 14 usable live answers (a5 issued no citations) were corrupted
three ways and rechecked with `trag.ask.verify_citations`.

| Corruption | Cases | Detected | Detection rate |
|---|---|---|---|
| Invented label (`[n99]`) | 14 | 14 | 1.0000 |
| Unretrieved node (label of the rank-5 node) | 14 | 14 | 1.0000 |
| Swapped labels (two real citations trade places) | 3 | 0 | 0.0000 |

Invented labels and citations to nodes the model never saw are caught
every time. Swapped labels are caught never, and that is by
construction: after a swap, both labels still resolve to shown nodes,
so a label-validity check has nothing to flag. A swap is a claim-level
error, the cited node does not support the sentence it hangs on, and
catching it needs the claim-level verification listed under "What's
next" in the Devpost write-up. A rendered FAIL-CLOSED output for the
invented-label case is saved at `logs/failclosed_example.txt`.

## Reproduce

Offline studies (no network, no key):

```bash
python experiments/run_ablations.py
```

The live run needs Ollama Cloud access with `gemma4:31b` and re-runs
`trag` through the standard client configuration described in
`prototype/README.md`. Per-question records, including full answers,
retrieved nodes with scores, and citation outcomes, are in
`logs/live_runs.json`.
