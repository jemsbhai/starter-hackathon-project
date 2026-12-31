"""Offline ablations for ProvenanceRAG. Deterministic, no model calls.

Run from the repo root:

    python experiments/run_ablations.py

Two studies:

1. Retrieval ablation. trag.retrieve scores every question twice, once
   with the @type boost at its normal value and once with the boost
   constant set to 0.0 (the real scoring code runs both times; only the
   module constant changes). Reports expected-node Recall@3 and MRR
   over the single, synthesis, and paraphrase questions.

2. Verifier stress test. Takes the real model answers logged by a
   live run, corrupts their citations three ways, and checks whether
   the verifier flags each corruption:
   - invented label: first citation replaced with [n99]
   - swapped labels: the first two distinct citations trade places
   - unretrieved node: first citation replaced with [n5], the label a
     rank-5 node would have had (a real corpus node the model was
     never shown, since the pipeline shows top 4)

   Two verifier modes exist. "labels" is the Run 1 verifier
   (trag.ask.verify_citations, stage 1 only). "full" is the Run 2
   two-stage verifier (trag.ask.check_citations): a corruption counts
   as detected when the corrupted citation comes back UNVERIFIED
   (invented, unretrieved) or UNSUPPORTED (swapped). In full mode the
   shown set for each answer is reconstructed from the ranking the
   live log recorded, so labels mean exactly what they meant when the
   model wrote the answer.

Default invocation reproduces the Run 1 record (labels mode on
logs/live_runs.json, results to logs/ablations.json, FAIL-CLOSED
sample to logs/failclosed_example.txt). The Run 2 record was produced
with:

    python experiments/run_ablations.py \
        --live-log experiments/logs/live_runs_run2.json \
        --out experiments/logs/ablations_run2.json \
        --mode full \
        --failclosed-out experiments/logs/failclosed_example_run2.txt \
        --compare-log experiments/logs/live_runs.json

The --compare-log run applies the full verifier to the Run 1 answers,
which isolates the verifier change from answer drift between runs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import trag.retrieve as retrieve_mod
from trag.ask import check_citations, render_result, verify_citations
from trag.ingest import load_corpus
from trag.retrieve import retrieve

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "questions.json"
LIVE_LOG = HERE / "logs" / "live_runs.json"
OUT = HERE / "logs" / "ablations.json"
FAILCLOSED_TXT = HERE / "logs" / "failclosed_example.txt"
CITATION_RE = re.compile(r"\[n(\d+)\]")
EVAL_GROUPS = ("single", "synthesis", "paraphrase")


def retrieval_metrics(questions, nodes, boost: bool) -> dict:
    original = retrieve_mod.TYPE_BOOST
    if not boost:
        retrieve_mod.TYPE_BOOST = 0.0
    try:
        recalls, rrs = [], []
        per_question = []
        for q in questions:
            full = retrieve(q["question"], nodes, k=len(nodes))
            order = [n.id for n, _ in full]
            expected = q["expected_nodes"]
            top3 = order[:3]
            recall = sum(1 for e in expected if e in top3) / len(expected)
            first_rank = min(order.index(e) + 1 for e in expected)
            recalls.append(recall)
            rrs.append(1.0 / first_rank)
            per_question.append({
                "id": q["id"], "group": q["group"],
                "recall@3": round(recall, 4),
                "first_expected_rank": first_rank,
                "ranking": order,
            })
        return {
            "type_boost": boost,
            "questions": len(questions),
            "recall@3": round(sum(recalls) / len(recalls), 4),
            "mrr": round(sum(rrs) / len(rrs), 4),
            "per_question": per_question,
        }
    finally:
        retrieve_mod.TYPE_BOOST = original


def corrupt_invented(answer: str) -> str | None:
    m = CITATION_RE.search(answer)
    if not m:
        return None
    return answer[:m.start()] + "[n99]" + answer[m.end():]


def corrupt_swap(answer: str) -> str | None:
    labels = []
    for m in CITATION_RE.finditer(answer):
        if m.group(1) not in labels:
            labels.append(m.group(1))
    if len(labels) < 2:
        return None
    a, b = labels[0], labels[1]
    out = answer.replace(f"[n{a}]", "[n@@]")
    out = out.replace(f"[n{b}]", f"[n{a}]")
    return out.replace("[n@@]", f"[n{b}]")


def corrupt_unretrieved(answer: str) -> str | None:
    m = CITATION_RE.search(answer)
    if not m:
        return None
    return answer[:m.start()] + "[n5]" + answer[m.end():]


def _recorded_ranked(rec, nodes_by_id):
    """Rebuild the shown set from the ranking a live log recorded."""
    ranked = []
    for entry in sorted(rec["retrieved"], key=lambda e: e["rank"]):
        ranked.append((nodes_by_id[entry["id"]], entry["score"]))
    return ranked


def _swap_labels(answer: str) -> tuple[int, int] | None:
    labels = []
    for m in CITATION_RE.finditer(answer):
        if m.group(1) not in labels:
            labels.append(m.group(1))
    if len(labels) < 2:
        return None
    return int(labels[0]), int(labels[1])


def _detected(name: str, bad: str, shown, mode: str,
              swap_pair: tuple[int, int] | None) -> bool:
    if mode == "labels":
        _, unverified = verify_citations(bad, shown)
        if name == "invented_label":
            return 99 in unverified
        if name == "unretrieved_node":
            return 5 in unverified
        return bool(unverified)
    checks = check_citations(bad, shown)
    if name == "invented_label":
        return any(c.label == 99 and c.status == "UNVERIFIED"
                   for c in checks)
    if name == "unretrieved_node":
        return any(c.label == 5 and c.status == "UNVERIFIED"
                   for c in checks)
    return any(c.label in swap_pair and c.status != "VERIFIED"
               for c in checks)


def stress_test(nodes, live_path: Path, mode: str,
                failclosed_out: Path | None = None) -> dict:
    if not live_path.exists():
        return {"error": f"{live_path.name} not found; run the live "
                          "experiment first"}
    live = json.loads(live_path.read_text(encoding="utf-8"))
    nodes_by_id = {n.id: n for n in nodes}
    used = set()
    results = {"mode": mode,
               "invented_label": {"cases": 0, "detected": 0},
               "swapped_labels": {"cases": 0, "detected": 0},
               "unretrieved_node": {"cases": 0, "detected": 0}}
    failclosed_written = False
    for rec in live["records"]:
        if rec.get("status") != "ok" or rec["group"] == "trap":
            continue
        if mode == "full":
            shown = _recorded_ranked(rec, nodes_by_id)
        else:
            shown = retrieve(rec["question"], nodes, k=4)
        answer = rec["answer"]
        swap_pair = _swap_labels(answer)
        for name, corrupt in (
                ("invented_label", corrupt_invented),
                ("swapped_labels", corrupt_swap),
                ("unretrieved_node", corrupt_unretrieved)):
            bad = corrupt(answer)
            if bad is None or bad == answer:
                continue
            results[name]["cases"] += 1
            detected = _detected(name, bad, shown, mode, swap_pair)
            if detected:
                results[name]["detected"] += 1
            if (name == "invented_label" and detected
                    and not failclosed_written
                    and failclosed_out is not None):
                failclosed_out.write_text(
                    "Real model answer with its first citation replaced "
                    "by the invented label [n99], rendered by "
                    "trag.ask.render_result.\n"
                    f"Question id: {rec['id']} (group: {rec['group']})\n\n"
                    + render_result(rec["question"], bad, shown) + "\n",
                    encoding="utf-8")
                failclosed_written = True
        used.add(rec["id"])
    for name in ("invented_label", "swapped_labels", "unretrieved_node"):
        c = results[name]
        c["detection_rate"] = (round(c["detected"] / c["cases"], 4)
                               if c["cases"] else None)
    results["answers_used"] = len(used)
    results["failclosed_example_written"] = failclosed_written
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-log", type=Path, default=LIVE_LOG)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--mode", choices=("labels", "full"),
                        default="labels")
    parser.add_argument("--failclosed-out", type=Path,
                        default=FAILCLOSED_TXT)
    parser.add_argument("--compare-log", type=Path, default=None,
                        help="also run the full verifier stress test "
                             "on this log's answers")
    args = parser.parse_args()
    spec = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    nodes, _ = load_corpus()
    eval_questions = [q for q in spec["questions"]
                      if q["group"] in EVAL_GROUPS]
    out = {
        "retrieval_ablation": {
            "boost_on": retrieval_metrics(eval_questions, nodes, True),
            "boost_off": retrieval_metrics(eval_questions, nodes, False),
        },
        "verifier_stress_test": stress_test(
            nodes, args.live_log, args.mode, args.failclosed_out),
    }
    if args.compare_log is not None:
        out["verifier_stress_test_compare"] = stress_test(
            nodes, args.compare_log, "full")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    ra = out["retrieval_ablation"]
    print(f"retrieval boost ON : Recall@3={ra['boost_on']['recall@3']} "
          f"MRR={ra['boost_on']['mrr']}")
    print(f"retrieval boost OFF: Recall@3={ra['boost_off']['recall@3']} "
          f"MRR={ra['boost_off']['mrr']}")
    for key in ("verifier_stress_test", "verifier_stress_test_compare"):
        st = out.get(key)
        if not st:
            continue
        if "error" in st:
            print(f"{key}:", st["error"])
            continue
        print(f"{key} (mode={st['mode']}, "
              f"answers={st['answers_used']}):")
        for name in ("invented_label", "swapped_labels",
                     "unretrieved_node"):
            r = st[name]
            print(f"  stress {name}: {r['detected']}/{r['cases']} "
                  f"detected (rate {r['detection_rate']})")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
