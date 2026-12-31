# Experiments: Results

Everything below was measured, not estimated. The live run used the
real `trag` pipeline end to end. Raw logs are in `experiments/logs/`
(`live_runs.json` for the model run, `ablations.json` for the offline
studies). The question set is `experiments/questions.json`.

## Two runs

This file records two runs of the same 20-question set. Run 1 (the
sections down to "Offline ablation 2") measured the original pipeline
and exposed two weaknesses: the verifier checked citation labels
only, and ingest dropped facts that live in blank nodes. Both were
fixed, and Run 2 (starting at "Run 2: the fixed pipeline", below)
reran the whole evaluation with the fixed code. Run 1's numbers are
kept exactly as measured. They are the baseline the fixes are judged
against.

## Run 1 setup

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

## Run 2: the fixed pipeline

### What changed in the code

Two changes, each aimed at one measured Run 1 weakness.

**Ingest: blank-node inlining** (commit `88781ac`). When a citable
node references a blank node, the blank node's scalar properties are
now inlined into the parent record under dotted paths, and the parent
records what it absorbed in `Node.inlined`. Blank nodes still get no
record of their own. Node counts did not change: 7 documents, 7
citable nodes. Four nodes absorbed properties: the JSON-LD 1.1
article (`publisher.name`, `publisher.type`), jsonld-ex
(`author.name`, `author.type`), Gemma (`creator.name`,
`creator.type`), and the CodeFest event (`organizer.name`,
`organizer.type`). The a5 fact, the publisher's name, now reaches the
model as part of the article node's own context.

**Verifier: stage 2, claim support** (commit `11359c2`). Stage 1 is
unchanged: a label that does not resolve to a shown node is
UNVERIFIED. Stage 2 checks each surviving citation against the
sentence that carries it. The sentence's key values (standalone
numbers, dates, years, and capitalized multiword phrases) are
extracted; the citation is supported when at least one key value
appears in the cited node's text. A sentence with no key values falls
back to content-token overlap with the cited node, which must reach
0.5 (`SUPPORT_TOKEN_THRESHOLD` in `trag/ask.py`). A resolved citation
that fails is UNSUPPORTED, and when another shown node does contain
the key values, it is named as the likely correct citation.
UNSUPPORTED marks the result FAIL-CLOSED, exactly like UNVERIFIED.
The rule was set from the principle that a citation must point at a
node whose content contains the claim's checkable values; it was not
tuned against these answers.

One adjustment during validation, disclosed rather than hidden: the
first stage-2 pass flagged a claim whose only key value was a
possessive name, "Muntaser Syed's", which the cited node holds in
plain form. The normalizer now strips the possessive suffix on both
sides (commit `a7f7f60`), the same class of folding as lowercasing.
The support outcomes below were recomputed with the final checker
over the logged Run 2 answers; the answers themselves are the
original model outputs, untouched.

### Live run 2: results by group

Same model, same settings, same 20 questions, fixed pipeline.
20 of 20 questions completed, no failures. Raw log:
`logs/live_runs_run2.json`.

| Group | Questions | Expected node(s) in top 4 | Answered | Declined | Citations issued | Verified | Unsupported | Unverified |
|---|---|---|---|---|---|---|---|---|
| single | 7 | 7 of 7 | 7 | 0 | 7 | 7 | 0 | 0 |
| synthesis | 4 | 4 of 4 | 4 | 0 | 7 | 6 | 1 | 0 |
| paraphrase | 4 | 4 of 4 | 4 | 0 | 4 | 4 | 0 | 0 |
| trap | 5 | n/a | 0 | 5 | 0 | 0 | 0 | 0 |
| **Total (answerable)** | **15** | **15 of 15** | **15** | **0** | **18** | **17** | **1** | **0** |

"Verified" here is the two-stage verdict: the label resolves and the
claim is supported. Retrieval detail is unchanged from Run 1 in
shape: every expected node in the top 4, at rank 1 or 2 (rank 1 for
15 of the 19 expected-node instances).

### a5, revisited

Closed. The model answered "The World Wide Web Consortium (W3C)
published the JSON-LD 1.1 specification [n1]", and the citation is
VERIFIED at both stages: the label resolves, and the publisher name
is now in the article node's own text through `publisher.name`. The
single group went from 6 answered, 1 declined in Run 1 to 7 answered,
0 declined.

### The one flag on a genuine answer: b3

One Run 2 citation is UNSUPPORTED, and it is a real answer, not a
corruption. The b3 answer packs two claims into one sentence and
cites both nodes on it: Ollama [n2] for running models locally, and
the Gemma node [n1] for the family being created by Google DeepMind.
The sentence's only key value is "Google DeepMind", which lives in
the Gemma node (its `creator.name`, inlined) and not in the Ollama
node. The support rule works at sentence level, so [n2] is flagged
even though it supports its own clause, and the rendered result is
FAIL-CLOSED. A per-clause attribution would not flag it. The flag is
conservative in the safe direction: it sends a human to look. It is
reported here as measured, not engineered away.

### Trap behavior, run 2

All five trap questions declined with the same refusal sentence and
no citations, exactly as in Run 1. Stage 2 had nothing to check.
The Run 1 caveats still apply: five questions, one run, and the
declines are the prompt working.

### Retrieval ablation, run 2

Rerun with the fixed ingest (results in `logs/ablations_run2.json`):
Recall@3 1.0000 and MRR 1.0000 with the @type boost on, and the same
with it off. Inlining added tokens to four nodes and changed no
ranking that matters to these metrics. The boost verdict stands: not
load-bearing at this corpus size.

### Verifier stress test: before and after

Same three corruptions as Run 1. The "before" column is Run 1's
record (label-only verifier on Run 1 answers, from
`logs/ablations.json`). The "after" column is the two-stage verifier
on Run 2 answers. The control column applies the two-stage verifier
to the Run 1 answers themselves, so the verifier change can be read
apart from answer drift between runs. Case counts differ because a5
issued no citations in Run 1 (14 usable answers) and does in Run 2
(15).

| Corruption | Before: labels only, Run 1 answers | After: two-stage, Run 2 answers | Control: two-stage, Run 1 answers |
|---|---|---|---|
| Invented label (`[n99]`) | 14 of 14, 1.0000 | 15 of 15, 1.0000 | 14 of 14, 1.0000 |
| Unretrieved node | 14 of 14, 1.0000 | 15 of 15, 1.0000 | 14 of 14, 1.0000 |
| Swapped labels | 0 of 3, 0.0000 | 2 of 3, 0.6667 | 2 of 3, 0.6667 |

Swapped labels went from never caught to caught in 2 of 3 cases, on
both answer sets. The two misses (one per answer set, on different
questions) are rule limits, not bugs, and they are different in kind:

- Run 1 answers, b3: the citing sentence contains no key values at
  all. "Google" is a single capitalized word, and there are no
  numbers, so the token-overlap fallback decided. The Ollama and
  Gemma nodes share enough content tokens with that sentence that
  both citations cleared the 0.5 threshold after the swap.
- Run 2 answers, b4: the sentence's only key value is "Muntaser
  Syed", and after inlining both shown nodes contain it, the Person
  node as its name and the jsonld-ex node as `author.name`. A
  value-presence check cannot tell apart two nodes that both hold
  the value. This is the honest trade-off of the inlining fix: it
  put the a5 fact within reach, and it widened the value overlap
  between nodes that cross-reference each other.

What stage 2 still does not do: weigh which of several nodes that
contain a value is the best source for a claim, check a claim whose
values a node contains only incidentally, or go beyond token overlap
for claims with no checkable values. Those remain open problems, and
the Devpost write-up's "What's next" names the direction (semantic
support scoring, per-clause attribution).

## Reproduce

Offline studies (no network, no key):

```bash
# Run 1 record (label-only verifier)
python experiments/run_ablations.py

# Run 2 record (two-stage verifier, plus the control column)
python experiments/run_ablations.py \
    --live-log experiments/logs/live_runs_run2.json \
    --out experiments/logs/ablations_run2.json \
    --mode full \
    --failclosed-out experiments/logs/failclosed_example_run2.txt \
    --compare-log experiments/logs/live_runs.json
```

The live runs need Ollama Cloud access with `gemma4:31b` and re-run
`trag` through the standard client configuration described in
`prototype/README.md`. Per-question records, including full answers,
retrieved nodes with scores, and citation outcomes, are in
`logs/live_runs.json` (Run 1) and `logs/live_runs_run2.json` (Run 2).
Run 2 records carry the per-citation stage-2 outcomes in
`support_checks`.
