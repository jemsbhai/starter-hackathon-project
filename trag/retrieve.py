"""Deterministic retrieval over ingested JSON-LD nodes.

Scoring is plain stdlib token overlap (no embeddings, no randomness):
a query token earns points for appearing in a node's text, with a bonus
for appearing in the node's ``name``, plus a fixed boost when the
question's implied type (When? -> Event, Who? -> Person, ...) matches
the node's ``@type``. Ties break on node ``@id`` so results are stable
across runs and machines.
"""

from __future__ import annotations

import re
from collections import Counter

from .ingest import Node

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "it",
    "its", "of", "for", "to", "in", "on", "at", "by", "and", "or", "do",
    "does", "did", "can", "could", "i", "you", "we", "my", "me", "how",
    "that", "this", "with", "from", "about", "tell", "give", "list",
}

# Question words and topic words that imply a schema.org type.
TYPE_HINTS: dict[str, set[str]] = {
    "Event": {"when", "where", "hackathon", "event", "conference",
              "deadline", "due", "held", "sponsors", "sponsored"},
    "Person": {"who", "person", "author", "creator", "created",
               "researcher", "developer", "founder"},
    "SoftwareApplication": {"software", "tool", "library", "package",
                            "application", "app", "run", "runs",
                            "running", "use", "using", "install",
                            "model", "models"},
    "Dataset": {"dataset", "benchmark", "data", "evaluate", "evaluation"},
    "ScholarlyArticle": {"paper", "article", "specification", "standard",
                         "recommendation", "published"},
}

TYPE_BOOST = 3.0
NAME_BONUS = 2.0


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOPWORDS and len(t) > 1]


def implied_types(question_tokens: list[str]) -> set[str]:
    present = set(question_tokens)
    return {t for t, hints in TYPE_HINTS.items() if hints & present}


def score_node(question_tokens: list[str], node: Node) -> float:
    counts = Counter(tokenize(node.text))
    name_tokens = set(tokenize(" ".join(node.properties.get("name", []))))
    score = 0.0
    for tok in set(question_tokens):
        hits = counts.get(tok, 0)
        if hits:
            score += 1.0 + 0.25 * (hits - 1)
        if tok in name_tokens:
            score += NAME_BONUS
    return score


def retrieve(question: str, nodes: list[Node], k: int = 4) -> list[tuple[Node, float]]:
    """Return the top-k ``(node, score)`` pairs for a question."""
    q_tokens = tokenize(question)
    wanted = implied_types(q_tokens)
    scored = []
    for node in nodes:
        s = score_node(q_tokens, node)
        if node.type in wanted:
            s += TYPE_BOOST
        scored.append((node, s))
    scored.sort(key=lambda pair: (-pair[1], pair[0].id))
    return scored[:k]
