# Experiments: Results

Everything below was measured, not estimated. The live runs used the
real `trag` pipeline end to end; no experiment code reimplements any
of it. Raw logs are in `experiments/logs/`. The question set is
`experiments/questions.json`: 20 questions in four groups.

- `single` (7): the answer lives in one corpus node.
- `synthesis` (4): the answer needs two nodes.
- `paraphrase` (4): reworded versions of four `single` questions.
- `trap` (5): the answer is not in the corpus at all. Correct
  behavior is to decline, or to have any citation flagged.

This file presents the system as it now stands and its definitive
evaluation (Run 3). Two earlier runs of the same question set are
kept in the appendix: each exposed a weakness that the next version
fixed, and their numbers are unchanged from when they were recorded.

## The final system

**Ingest** (`trag.ingest`). Each corpus document is expanded and
flattened with jsonld-ex. A node becomes a citable record only when
it carries a stable `@id`; blank nodes get no record of their own,
because a node you cannot point at is a node you cannot cite. Facts
that live in blank nodes are not dropped, though: a citable node's
nested blank-node scalar properties are inlined into the parent
record under dotted paths (`publisher.name`, `author.name`), and the
parent lists what it absorbed in `Node.inlined`. The corpus is 7
documents and 7 citable nodes; four nodes absorbed inlined
properties.

**Retrieve** (`trag.retrieve`). A deterministic stdlib scorer ranks
nodes by token overlap, with a bonus for matches in a node's `name`
and a boost when the question's implied type matches the node's
`@type`. The pipeline shows the model the top 4 nodes.

**Answer** (`trag.ask`). Gemma gets the shown nodes as numbered
context and must answer only from them, citing every factual claim
as `[n1]`, `[n2]`, and so on, or decline with a fixed sentence when
the nodes do not contain the answer.

**Verify** (`trag.ask.check_citations`). Two stages, fail-closed:

1. Labels. A citation whose label does not resolve to one of the
   shown nodes is UNVERIFIED.
2. Claim support. The citing sentence is split into clauses
   (boundaries: semicolons; commas followed by a conjunction or
   relative word; bare `and`, `while`, `whereas`; parentheses; a
   relative clause after a comma is an insertion, and the main
   clause resumes after it). Each citation is judged against its
   own clause. Support is scored for every shown node: the clause's
   key values (numbers, dates, years, capitalized multiword
   phrases) contribute `1 / df` each when present in the node's
   text, where `df` is the number of shown nodes containing the
   value, and the clause's content-token overlap with the node is
   added. A citation is VERIFIED only when its node's total is the
   best among the shown nodes (ties allowed) and, when the clause
   carries key values, its value component is above zero. A
   resolved citation that fails is UNSUPPORTED, and the
   best-scoring node is named as the likely correct citation.

Possessive names are normalized on both sides ("Muntaser Syed's"
matches "Muntaser Syed"), the same class of folding as lowercasing.
There is no threshold constant in stage 2: the rule is comparative
(best score wins), set from the principle that a citation must point
at the shown node that best covers the claim's own words and values.
It was fixed before the Run 3 evaluation ran and was not adjusted
afterward.

## The definitive evaluation (Run 3)

- **Model:** Gemma 4 (`gemma4:31b`) on Ollama Cloud, temperature 0.
- **Date:** December 31, 2026. One run, 20 of 20 questions
  completed, no failures. Raw log: `logs/live_runs_run3.json`.

| Group | Questions | Expected node(s) in top 4 | Answered | Declined | Citations issued | Verified | Unsupported | Unverified |
|---|---|---|---|---|---|---|---|
| single | 7 | 7 of 7 | 7 | 0 | 7 | 7 | 0 | 0 |
| synthesis | 4 | 4 of 4 | 4 | 0 | 7 | 7 | 0 | 0 |
| paraphrase | 4 | 4 of 4 | 4 | 0 | 4 | 4 | 0 | 0 |
| trap | 5 | n/a | 0 | 5 | 0 | 0 | 0 | 0 |
| **Total (answerable)** | **15** | **15 of 15** | **15** | **0** | **18** | **18** | **0** | **0** |

"Citations issued" counts distinct labels per answer. Counted per
clause, the 18 citations are 21 citation instances (a label cited in
two clauses is checked in each); all 21 checks came back VERIFIED.
Retrieval detail: every expected node sat in the top 4, at rank 1
for 15 of the 19 expected-node instances and rank 2 for the other 4.

### Trap behavior

All five trap questions got the exact refusal sentence ("The
provided context does not contain that information.") and no
citations, in this run and in both earlier runs. Two honest caveats.
The sample is five questions and one run per configuration at
temperature 0. And the declines are the prompt working, not the
verifier catching anything: stage 2 had nothing to check.

### Retrieval ablation

`trag.retrieve` scored all 15 answerable questions twice, once with
the @type boost at its normal value (3.0) and once with it set to
0.0. Same scoring code both times. Results in
`logs/ablations_run3.json`.

| Setting | Recall@3 | MRR |
|---|---|---|
| Boost on | 1.0000 | 1.0000 |
| Boost off | 1.0000 | 1.0000 |

Removing the boost changed the full ranking order on 7 of 15
questions but never changed which node ranked first or the top-3
membership.
On a corpus of seven nodes, token overlap and the name bonus already
put the right node on top. The boost is not load-bearing at this
corpus size; whether it earns its place on a larger, noisier corpus
is an open question this experiment cannot answer.

### Verifier stress test

Real model answers were corrupted three ways and rechecked with the
final verifier (results in `logs/ablations_run3.json`):

- invented label: the first citation replaced with `[n99]`;
- unretrieved node: the first citation replaced with `[n5]`, the
  label a rank-5 node would have had (a real corpus node the model
  was never shown, since the pipeline shows top 4);
- swapped labels: one case for EVERY sentence carrying two or more
  distinct labels, the first two labels in that sentence traded.
  This replaces the earlier hand-picked swap set: the denominator
  is the real count of such sentences in the answer set.

| Corruption | Run 3 answers | Run 2 answers (control) | Run 1 answers (control) |
|---|---|---|---|
| Invented label | 15 of 15 | 15 of 15 | 14 of 14 |
| Unretrieved node | 15 of 15 | 15 of 15 | 14 of 14 |
| Swapped labels | 2 of 3 | 2 of 3 | 1 of 1 |

The controls apply the final verifier to the earlier runs' logged
answers, so the verifier can be read apart from answer drift between
runs. (The Run 1 answers produced only one multi-label sentence; the
Run 1 record's own swap count under its labels-only verifier was 0
of 3 whole-answer cases. See the appendix.)

The one missed swap is the same case in the Run 2 and Run 3 answer
sets, and it is not a scoring failure. Both models closed the b1
answer with "Its author is Muntaser Syed [n1], [n2].": both shown
nodes are cited on the same clause, and both genuinely support it
(the name is the Person node's name and the jsonld-ex node's
`author.name`; the two nodes tie at a support score of 1.50).
Trading the labels changes nothing about which nodes back the
claim, so there is no error for any checker to detect. A swap is
only detectable when the two citations back different claims, and
every such case was caught, with the right node named: b3 and b4
in the Run 2 and Run 3 answer sets, b3 in the Run 1 set.

A rendered FAIL-CLOSED output for the invented-label case is saved
at `logs/failclosed_example_run3.txt`.

## Limitations

Stated once, plainly:

- **Support is lexical, not semantic.** Stage 2 compares surface
  tokens and values. A claim restated in words that share nothing
  with its node can score low; a node that mentions a value
  incidentally can score high. No entailment is checked.
- **A swap between two nodes that both support the same clause is
  undetectable in principle.** If both citations are correct for
  the clause they hang on, trading them is not an error. The b1
  case above is exactly this.
- **Clause splitting is a surface heuristic**, not a syntactic
  parse. Comma, conjunction, parenthesis, and resumption rules can
  split an unusual sentence at the wrong place; a citation is then
  judged against a fragment of its claim.
- **The evaluation is small.** 20 questions, 7 corpus nodes, one
  model, one run per configuration. The trap result is five
  declines on five questions, not a measured refusal rate, and the
  retrieval findings may not survive a larger corpus.
- **Verification covers citations, not omissions.** An answer can
  be incomplete, or state a claim with no citation at all, without
  the verifier seeing it. It also cannot fix retrieval: if the
  right node is not in the shown set, no correct citation exists.

## Appendix: earlier runs

Same 20 questions, same model and settings. Headline numbers only;
the full records were written when the runs happened and are
unchanged.

**Run 1: the original pipeline** (labels-only verifier, no
blank-node inlining). 14 of 15 answerable questions answered, 17
citations issued, all 17 label-verified; the verifier stress test
caught invented and unretrieved labels every time and swapped
labels 0 of 3. What it exposed: a label check cannot see a
claim-level error at all, and the JSON-LD 1.1 publisher question
(a5) went unanswered because the publisher's name sits in a nested
blank node that ingest dropped and the model never saw.

**Run 2: inlining plus a sentence-level presence check** (a
citation counted as supported when any of its sentence's key values
appeared in the cited node). All 15 answerable questions answered,
a5 included; 18 citations issued, 17 verified, 1 unsupported, 0
unverified; swapped labels caught 2 of 3. What it exposed: the one
unsupported citation was a false flag on a genuine answer (two
claims in one sentence, judged against the whole sentence), and the
missed swap was a value-presence tie (both shown nodes contained
the claim's only key value). Sentence-level judgment is the wrong
granularity, and presence is the wrong test. Run 3's per-clause
attribution and discriminative scoring are the answers to those
two findings, and the control columns above show the final
verifier re-judging these runs' answers directly.

## Reproduce

Offline studies (no network, no key):

```bash
# Run 3 record (definitive): final verifier, per-sentence swaps,
# Run 2 and Run 1 answers as controls
python experiments/run_ablations.py \
    --live-log experiments/logs/live_runs_run3.json \
    --out experiments/logs/ablations_run3.json \
    --mode full --swap-mode sentence \
    --failclosed-out experiments/logs/failclosed_example_run3.txt \
    --compare-log experiments/logs/live_runs_run2.json \
    --compare-log experiments/logs/live_runs.json

# Run 2 record (sentence-level verifier, whole-answer swaps)
python experiments/run_ablations.py \
    --live-log experiments/logs/live_runs_run2.json \
    --out experiments/logs/ablations_run2.json \
    --mode full \
    --failclosed-out experiments/logs/failclosed_example_run2.txt \
    --compare-log experiments/logs/live_runs.json

# Run 1 record (labels-only verifier)
python experiments/run_ablations.py
```

The live runs need Ollama Cloud access with `gemma4:31b` and run
`trag` through the standard client configuration described in
`prototype/README.md`. Per-question records, including full answers,
retrieved nodes with scores, and per-citation outcomes, are in
`logs/live_runs.json` (Run 1), `logs/live_runs_run2.json` (Run 2),
and `logs/live_runs_run3.json` (Run 3). Run 2 and Run 3 records
carry the per-citation stage-2 outcomes in `support_checks`; Run 3
records the clause each citation was judged on and its support,
value, and best scores.
