"""Ask a question: retrieve typed context, let Gemma answer, verify.

The prompt hands Gemma a numbered list of retrieved JSON-LD nodes and
requires it to answer only from those nodes, citing every factual
claim as ``[nX]``. After the reply arrives, citations are parsed and
checked against the retrieved set. A citation that does not resolve to
a retrieved node is reported as UNVERIFIED -- the pipeline is
fail-closed: a citation it cannot check never passes silently.
"""

from __future__ import annotations

import re

from . import gemma_client
from .ingest import Node
from .retrieve import retrieve

CITATION_RE = re.compile(r"\[n(\d+)\]")

SYSTEM_PROMPT = (
    "You are Gemma, answering questions strictly from the JSON-LD "
    "context nodes provided by the user. Rules:\n"
    "1. Use ONLY facts stated in the provided nodes. Do not use "
    "outside knowledge.\n"
    "2. Cite every factual claim with the node it came from, using "
    "the node's label, e.g. [n1] or [n2].\n"
    "3. If the nodes do not contain the answer, reply exactly: "
    "\"The provided context does not contain that information.\"\n"
    "4. Never invent a citation label that was not provided."
)


def build_messages(question: str, ranked: list[tuple[Node, float]]) -> list[dict]:
    blocks = []
    for i, (node, _score) in enumerate(ranked, start=1):
        lines = node.context_lines()
        blocks.append(f"[n{i}] " + "\n".join(lines))
    user = (
        "Context nodes:\n\n" + "\n\n".join(blocks) +
        f"\n\nQuestion: {question}\n\n"
        "Answer using only these nodes, citing every factual claim."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def verify_citations(answer: str, ranked: list[tuple[Node, float]]) -> tuple[list[int], list[int]]:
    """Split cited labels into (verified, unverified) 1-based indices."""
    cited = {int(m) for m in CITATION_RE.findall(answer)}
    verified = sorted(c for c in cited if 1 <= c <= len(ranked))
    unverified = sorted(c for c in cited if not 1 <= c <= len(ranked))
    return verified, unverified


def render_result(question: str, answer: str,
                  ranked: list[tuple[Node, float]]) -> str:
    verified, unverified = verify_citations(answer, ranked)
    out = [f"Q: {question}", "", "A: " + answer.strip(), "", "Provenance:"]
    if not verified and not unverified:
        out.append("  (the answer made no citations)")
    for idx in verified:
        node, score = ranked[idx - 1]
        out.append(
            f"  [n{idx}] {node.id} | @type: {node.type} | "
            f"source file: {node.source_file} | retrieval score: {score:.2f}"
        )
        if node.source:
            out.append(f"       source: {node.source}")
    for idx in unverified:
        out.append(f"  [n{idx}] UNVERIFIED -- no retrieved node has this label; "
                   "the claim it supports must not be trusted.")
    if unverified:
        out.append("  RESULT: FAIL-CLOSED -- unverified citation(s) present.")
    elif verified:
        out.append(f"  RESULT: all {len(verified)} citation(s) verified against the corpus.")
    return "\n".join(out)


def ask(question: str, nodes: list[Node], k: int = 4) -> str:
    """Full pipeline for one question; returns the rendered result."""
    ranked = retrieve(question, nodes, k=k)
    messages = build_messages(question, ranked)
    answer = gemma_client.chat(messages)
    return render_result(question, answer, ranked)
