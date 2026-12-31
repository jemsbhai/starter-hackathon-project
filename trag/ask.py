"""Ask a question: retrieve typed context, let Gemma answer, verify.

The prompt hands Gemma a numbered list of retrieved JSON-LD nodes and
requires it to answer only from those nodes, citing every factual
claim as ``[nX]``. After the reply arrives, citations go through two
checks, and the pipeline is fail-closed: anything it cannot confirm
never passes silently.

Stage 1 (labels): a citation whose label does not resolve to one of
the retrieved nodes is UNVERIFIED.

Stage 2 (claim support): a citation whose label resolves is checked
against the claim it hangs on. The citing sentence's key values
(numbers, dates, years, and capitalized multiword phrases) must appear
in the cited node's text; a sentence with no key values falls back to
content-token overlap with the cited node, which must reach
``SUPPORT_TOKEN_THRESHOLD``. A resolved citation that fails this check
is UNSUPPORTED, and when another shown node's text does contain the
key values, that node is named as the likely correct citation. Label
checking alone cannot catch a swapped citation (both labels resolve);
the support check is what catches it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import gemma_client
from .ingest import Node
from .retrieve import retrieve, tokenize

CITATION_RE = re.compile(r"\[n(\d+)\]")

# Fallback support rule: when a citing sentence carries no key values,
# at least this fraction of its content tokens must appear in the
# cited node's text for the citation to count as supported.
SUPPORT_TOKEN_THRESHOLD = 0.5

# Standalone number tokens only: the lookbehind keeps digit fragments
# inside words (the "3" in "W3C") from counting as checkable values.
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*")
_CAP_WORD = r"[A-Z][A-Za-z0-9&.'-]*"
_CONNECTOR = r"(?:of|the|at|for|and|de)"
_PHRASE_RE = re.compile(
    rf"{_CAP_WORD}(?:\s+(?:{_CAP_WORD}|{_CONNECTOR}))*\s+{_CAP_WORD}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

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
    """Stage 1 only: split cited labels into (verified, unverified).

    "Verified" here means the label resolves to a retrieved node. It
    says nothing about whether that node supports the claim; use
    ``check_citations`` for the full two-stage result.
    """
    cited = {int(m) for m in CITATION_RE.findall(answer)}
    verified = sorted(c for c in cited if 1 <= c <= len(ranked))
    unverified = sorted(c for c in cited if not 1 <= c <= len(ranked))
    return verified, unverified


def split_sentences(text: str) -> list[str]:
    """Split an answer into sentences, keeping citations attached."""
    parts = _SENTENCE_SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def _normalize(text: str) -> str:
    """Case/punctuation folding for support matching.

    Lowercases, drops commas inside numbers, and strips the
    possessive "'s" suffix: "Muntaser Syed's" in a sentence and
    "Muntaser Syed" in a node are the same name, and a possessive
    apostrophe must not make a present value look absent. Applied to
    both the key values and the node text, so the comparison is
    symmetric.
    """
    text = text.lower().replace(",", "")
    text = re.sub(r"'s\b", "", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_key_values(sentence: str) -> list[str]:
    """The checkable values of a sentence, in order of appearance.

    Numbers (including versions and decimals), dates and years, and
    capitalized multiword phrases such as "World Wide Web Consortium".
    A phrase that opens the sentence also contributes its tail without
    the first word, because that word is capitalized by position, not
    because it is part of a name. Citation labels are stripped first,
    so "[n1]" never counts as a value.
    """
    clean = CITATION_RE.sub("", sentence)
    found: list[tuple[int, str]] = []
    for m in _NUMBER_RE.finditer(clean):
        found.append((m.start(), m.group(0)))
    for m in _PHRASE_RE.finditer(clean):
        phrase = m.group(0)
        found.append((m.start(), phrase))
        if m.start() == 0:
            tail = phrase.split(None, 1)
            if len(tail) == 2 and len(tail[1].split()) >= 2:
                found.append((m.start(), tail[1]))
    values: list[str] = []
    for _, value in sorted(found):
        if value not in values:
            values.append(value)
    return values


def _token_overlap(sentence: str, node: Node) -> float:
    """Fraction of the sentence's content tokens present in the node."""
    sentence_tokens = set(tokenize(CITATION_RE.sub("", sentence)))
    if not sentence_tokens:
        return 1.0  # nothing checkable in the sentence
    node_tokens = set(tokenize(node.text))
    return len(sentence_tokens & node_tokens) / len(sentence_tokens)


@dataclass
class CitationCheck:
    """Outcome of the two-stage check for one citation in one sentence."""

    label: int
    sentence: str
    status: str  # "VERIFIED", "UNVERIFIED", or "UNSUPPORTED"
    node_id: str | None = None          # cited node, when the label resolves
    likely_label: int | None = None     # shown node that does hold the values
    likely_node_id: str | None = None
    key_values: list[str] = field(default_factory=list)


def check_citations(answer: str,
                    ranked: list[tuple[Node, float]]) -> list[CitationCheck]:
    """Run both verification stages over every citation in an answer.

    One check per (sentence, distinct label) pair, in answer order.
    A citation is VERIFIED only when its label resolves to a shown
    node AND that node's text supports the citing sentence (see the
    module docstring for the support rule).
    """
    node_texts = [_normalize(node.text) for node, _ in ranked]
    checks: list[CitationCheck] = []
    for sentence in split_sentences(answer):
        labels = [int(m) for m in CITATION_RE.findall(sentence)]
        for label in dict.fromkeys(labels):
            key_values = extract_key_values(sentence)
            if not 1 <= label <= len(ranked):
                checks.append(CitationCheck(
                    label=label, sentence=sentence, status="UNVERIFIED",
                    key_values=key_values))
                continue
            node = ranked[label - 1][0]
            if key_values:
                supported = any(_normalize(kv) in node_texts[label - 1]
                                for kv in key_values)
                likely = None
                if not supported:
                    for j, text in enumerate(node_texts, start=1):
                        if j != label and any(
                                _normalize(kv) in text for kv in key_values):
                            likely = j
                            break
            else:
                supported = (_token_overlap(sentence, node)
                             >= SUPPORT_TOKEN_THRESHOLD)
                likely = None
                if not supported:
                    best = max(
                        ((_token_overlap(sentence, other), j)
                         for j, (other, _) in enumerate(ranked, start=1)
                         if j != label),
                        default=None)
                    if best and best[0] >= SUPPORT_TOKEN_THRESHOLD:
                        likely = best[1]
            checks.append(CitationCheck(
                label=label, sentence=sentence,
                status="VERIFIED" if supported else "UNSUPPORTED",
                node_id=node.id,
                likely_label=likely,
                likely_node_id=(ranked[likely - 1][0].id if likely else None),
                key_values=key_values))
    return checks


def render_result(question: str, answer: str,
                  ranked: list[tuple[Node, float]]) -> str:
    checks = check_citations(answer, ranked)
    out = [f"Q: {question}", "", "A: " + answer.strip(), "", "Provenance:"]
    cited_order: list[int] = []
    for check in checks:
        if check.label not in cited_order:
            cited_order.append(check.label)
    if not cited_order:
        out.append("  (the answer made no citations)")
    for idx in cited_order:
        if 1 <= idx <= len(ranked):
            node, score = ranked[idx - 1]
            out.append(
                f"  [n{idx}] {node.id} | @type: {node.type} | "
                f"source file: {node.source_file} | retrieval score: {score:.2f}"
            )
            if node.source:
                out.append(f"       source: {node.source}")
        else:
            out.append(f"  [n{idx}] UNVERIFIED -- no retrieved node has this label; "
                       "the claim it supports must not be trusted.")
        for check in checks:
            if check.label != idx or check.status != "UNSUPPORTED":
                continue
            if check.key_values:
                basis = ("key values not found in the cited node: "
                         + ", ".join(check.key_values))
            else:
                basis = ("content-token overlap with the cited node below "
                         f"the {SUPPORT_TOKEN_THRESHOLD} threshold")
            line = (f"  [n{idx}] UNSUPPORTED -- {basis}. "
                    f"Claim: \"{check.sentence}\"")
            if check.likely_label:
                line += (f" The values do appear in [n{check.likely_label}] "
                         f"{check.likely_node_id}, the likely correct citation.")
            out.append(line)
    n_unverified = sum(1 for c in checks if c.status == "UNVERIFIED")
    n_unsupported = sum(1 for c in checks if c.status == "UNSUPPORTED")
    if n_unverified or n_unsupported:
        out.append(f"  RESULT: FAIL-CLOSED -- {n_unverified} unverified, "
                   f"{n_unsupported} unsupported citation(s) present.")
    elif cited_order:
        out.append(f"  RESULT: all {len(cited_order)} citation(s) verified "
                   "against the corpus (labels resolve, claims supported).")
    return "\n".join(out)


def ask(question: str, nodes: list[Node], k: int = 4) -> str:
    """Full pipeline for one question; returns the rendered result."""
    ranked = retrieve(question, nodes, k=k)
    messages = build_messages(question, ranked)
    answer = gemma_client.chat(messages)
    return render_result(question, answer, ranked)
