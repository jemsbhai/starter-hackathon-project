"""Offline ablations for ProvenanceRAG. Deterministic, no model calls.

Run from the repo root:

    python experiments/run_ablations.py

Two studies:

1. Retrieval ablation. trag.retrieve scores every question twice, once
   with the @type boost at its normal value and once with the boost
   constant set to 0.0 (the real scoring code runs both times; only the
   module constant changes). Reports expected-node Recall@3 and MRR
   over the single, synthesis, and paraphrase questions.

2. Verifier stress test. Takes the real model answers logged by the
   live run (experiments/logs/live_runs.json), corrupts their
   citations three ways, and checks whether trag.ask.verify_citations
   flags each corruption:
   - invented label: first citation replaced with [n99]
   - swapped labels: the first two distinct citations trade places
   - unretrieved node: first citation replaced with the label of the
     node ranked 5th for that question (a real corpus node the model
     was never shown, since the pipeline shows top 4)

Results go to experiments/logs/ablations.json. The invented-label
corruption of the first usable answer is also rendered with
trag.ask.render_result and saved to
experiments/logs/failclosed_example.txt as a genuine FAIL-CLOSED
output sample.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import trag.retrieve as retrieve_mod
from trag.ask import render_result, verify_citations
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


def stress_test(nodes) -> dict:
    if not LIVE_LOG.exists():
        return {"error": "live_runs.json not found; run the live "
                          "experiment first"}
    live = json.loads(LIVE_LOG.read_text(encoding="utf-8"))
    by_id = {}
    results = {"invented_label": {"cases": 0, "detected": 0},
               "swapped_labels": {"cases": 0, "detected": 0},
               "unretrieved_node": {"cases": 0, "detected": 0}}
    failclosed_written = False
    for rec in live["records"]:
        if rec.get("status") != "ok" or rec["group"] == "trap":
            continue
        shown = retrieve(rec["question"], nodes, k=4)
        answer = rec["answer"]
        for name, corrupt, marker in (
                ("invented_label", corrupt_invented, 99),
                ("swapped_labels", corrupt_swap, None),
                ("unretrieved_node", corrupt_unretrieved, 5)):
            bad = corrupt(answer)
            if bad is None or bad == answer:
                continue
            _, unverified = verify_citations(bad, shown)
            results[name]["cases"] += 1
            detected = (marker in unverified) if marker else bool(unverified)
            if detected:
                results[name]["detected"] += 1
            if (name == "invented_label" and detected
                    and not failclosed_written):
                FAILCLOSED_TXT.write_text(
                    "Real model answer with its first citation replaced "
                    "by the invented label [n99], rendered by "
                    "trag.ask.render_result.\n"
                    f"Question id: {rec['id']} (group: {rec['group']})\n\n"
                    + render_result(rec["question"], bad, shown) + "\n",
                    encoding="utf-8")
                failclosed_written = True
        by_id[rec["id"]] = True
    for name in results:
        c = results[name]
        c["detection_rate"] = (round(c["detected"] / c["cases"], 4)
                               if c["cases"] else None)
    results["answers_used"] = len(by_id)
    results["failclosed_example_written"] = failclosed_written
    return results


def main() -> int:
    spec = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    nodes, _ = load_corpus()
    eval_questions = [q for q in spec["questions"]
                      if q["group"] in EVAL_GROUPS]
    out = {
        "retrieval_ablation": {
            "boost_on": retrieval_metrics(eval_questions, nodes, True),
            "boost_off": retrieval_metrics(eval_questions, nodes, False),
        },
        "verifier_stress_test": stress_test(nodes),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    ra = out["retrieval_ablation"]
    print(f"retrieval boost ON : Recall@3={ra['boost_on']['recall@3']} "
          f"MRR={ra['boost_on']['mrr']}")
    print(f"retrieval boost OFF: Recall@3={ra['boost_off']['recall@3']} "
          f"MRR={ra['boost_off']['mrr']}")
    st = out["verifier_stress_test"]
    if "error" in st:
        print("stress test:", st["error"])
    else:
        for name, r in st.items():
            if isinstance(r, dict) and "cases" in r:
                print(f"stress {name}: {r['detected']}/{r['cases']} "
                      f"detected (rate {r['detection_rate']})")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
