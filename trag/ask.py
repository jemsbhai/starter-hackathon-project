"""Ask a question: retrieve typed context, let Gemma answer, verify.

The prompt hands Gemma a numbered list of retrieved JSON-LD nodes and
requires it to answer only from those nodes, citing every factual
claim as ``[nX]``. After the reply arrives, citations go through two
checks, and the pipeline is fail-closed: anything it cannot confirm
never passes silently.

Stage 1 (labels): a citation whose label does not resolve to one of
the retrieved nodes is UNVERIFIED.

Stage 2 (claim support): a citation whose label resolves is judged
against the clause it supports, not its whole sentence. The sentence
is split into clauses (see ``split_clauses``), each citation is
attributed to the clause it appears in, and support is scored
discriminatively across all shown nodes (see ``_clause_scores``): a
citation is VERIFIED only when its node attains the best support
score among the shown nodes (ties allowed) and, when the clause
carries key values, the cited node's value component is above zero.
A resolved citation that fails is UNSUPPORTED, and the best-scoring
node is named as the likely correct citation. Label checking alone
cannot catch a swapped citation (both labels resolve); the support
check is what catches it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import gemma_client
from .ingest import Node
from .retrieve import retrieve, tokenize

CITATION_RE = re.compile(r"\[n(\d+)\]")

# Standalone number tokens only: the lookbehind keeps digit fragments
# inside words (the "3" in "W3C") from counting as checkable values.
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*")
_CAP_WORD = r"[A-Z][A-Za-z0-9&.'-]*"
_CONNECTOR = r"(?:of|the|at|for|and|de)"
_PHRASE_RE = re.compile(
    rf"{_CAP_WORD}(?:\s+(?:{_CAP_WORD}|{_CONNECTOR}))*\s+{_CAP_WORD}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Words that, following a comma, open a new clause: coordinating
# conjunctions and relative pronouns among them.
_COMMA_BOUNDARY_WORDS = {
    "and", "but", "or", "nor", "so", "yet", "because",
    "which", "who", "whom", "whose", "while", "whereas",
}
# Words that open a relative clause. A relative clause opened after a
# comma is an insertion: the main clause resumes after it.
_RELATIVE_WORDS = {"which", "who", "whom", "whose"}
# Words that, after a comma inside a relative insertion, mark the
# main clause resuming: prepositions that open a trailing phrase of
# the main clause ("..., on your own computer"). A comma inside the
# insertion that is followed by anything else (an adjective in a
# list, say) does not end the insertion.
_RESUMPTION_WORDS = {
    "on", "in", "at", "by", "for", "with", "from", "to", "under",
    "over", "upon", "as", "per", "via", "during", "after", "before",
    "within", "without", "between", "among", "against", "through",
    "across",
}
# Conjunctions that open a new clause even without a preceding comma.
_BARE_BOUNDARY_WORDS = ("and", "while", "whereas")
_WORD_AFTER_RE = re.compile(r"\s+([A-Za-z]+)")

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


def split_clauses(sentence: str) -> list[str]:
    """Split one sentence into clauses for per-clause attribution.

    Boundaries, scanned left to right outside parentheses:

    - a semicolon;
    - a comma followed by a conjunction or relative word (``and``,
      ``but``, ``or``, ``nor``, ``so``, ``yet``, ``because``,
      ``which``, ``who``, ``whom``, ``whose``, ``while``,
      ``whereas``): the comma stays with the clause it ends;
    - a bare ``and``, ``while``, or ``whereas`` with no comma;
    - a parenthesis: the parenthetical is its own clause, and the
      text after the closing parenthesis starts a new one.

    A relative clause opened after a comma is an insertion, and the
    main clause resumes after it. The insertion ends at the first
    later comma that either is followed by a resumption word (a
    preposition opening a trailing phrase of the main clause, as in
    ", on your own computer") or directly follows the insertion's
    own closing citation. A comma followed by a capitalized word
    never ends it: that is a name list inside the clause, as in
    "Melbourne, Florida". The rule is a surface heuristic, not a
    parse; RESULTS.md states what it cannot do.

    A segment that holds nothing but citation labels and punctuation
    is merged into the clause before it: a citation standing alone
    right after a clause belongs to that clause (it appears in the
    clause it immediately follows). Empty segments are dropped.
    """
    raw: list[str] = []
    start = 0
    i = 0
    depth = 0
    in_relative = False
    n = len(sentence)
    while i < n:
        ch = sentence[i]
        if ch == "(":
            if depth == 0 and i > start:
                raw.append(sentence[start:i])
                start = i
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            if depth == 0 and i < n:
                raw.append(sentence[start:i])
                start = i
            continue
        if depth == 0 and ch == ";":
            raw.append(sentence[start:i + 1])
            start = i + 1
            in_relative = False
            i += 1
            continue
        if depth == 0 and ch == ",":
            m = _WORD_AFTER_RE.match(sentence, i + 1)
            word = m.group(1) if m else ""
            if word.lower() in _COMMA_BOUNDARY_WORDS:
                raw.append(sentence[start:i + 1])
                start = i + 1
                if word.lower() in _RELATIVE_WORDS:
                    in_relative = True
                i += 1
                continue
            if in_relative and (
                    word.lower() in _RESUMPTION_WORDS
                    or sentence[start:i].rstrip().endswith("]")):
                # The main clause resumes: either a resumption word
                # follows, or the insertion's last word before this
                # comma carries its citation, which closes it.
                raw.append(sentence[start:i + 1])
                start = i + 1
                in_relative = False
                i += 1
                continue
            i += 1
            continue
        if depth == 0 and any(
                sentence.startswith(f" {w} ", i)
                for w in _BARE_BOUNDARY_WORDS):
            raw.append(sentence[start:i])
            start = i + 1
            i += 1
            continue
        i += 1
    if start < n:
        raw.append(sentence[start:])
    clauses: list[str] = []
    for segment in raw:
        segment = segment.strip()
        if not segment:
            continue
        content = CITATION_RE.sub("", segment).strip(" \t,;.")
        if not content and clauses:
            clauses[-1] = clauses[-1] + " " + segment
            continue
        clauses.append(segment)
    return clauses


def _normalize(text: str) -> str:
    """Case/punctuation folding for support matching.

    Lowercases, drops commas inside numbers, and strips the
    possessive "'s" suffix: "Muntaser Syed's" in a clause and
    "Muntaser Syed" in a node are the same name, and a possessive
    apostrophe must not make a present value look absent. Applied to
    both the key values and the node text, so the comparison is
    symmetric.
    """
    text = text.lower().replace(",", "")
    text = re.sub(r"'s\b", "", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_key_values(text: str) -> list[str]:
    """The checkable values of a clause, in order of appearance.

    Numbers (including versions and decimals), dates and years, and
    capitalized multiword phrases such as "World Wide Web Consortium".
    A phrase that opens the text also contributes its tail without
    the first word, because that word is capitalized by position, not
    because it is part of a name. Citation labels are stripped first,
    so "[n1]" never counts as a value.
    """
    clean = CITATION_RE.sub("", text)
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


def _clause_scores(clause: str,
                   node_texts: list[str],
                   node_token_sets: list[set[str]]
                   ) -> tuple[list[str], list[tuple[float, float, float]]]:
    """Support score of one clause against every shown node.

    Returns the clause's key values and, per shown node, a
    ``(value, token, total)`` triple:

    - value: for each of the clause's key values that appears in the
      node's text, ``1 / df`` where ``df`` is the number of shown
      nodes whose text contains the value. A value held by exactly
      one shown node is decisive evidence for it (weight 1.0); a
      value held by all of them is weak evidence for any (weight
      ``1 / len(shown)``). Presence alone no longer decides: two
      nodes that both hold a value are told apart by how much of the
      rest of the clause each one covers.
    - token: the fraction of the clause's content tokens that appear
      in the node's text (0.0 when the clause has no content tokens).
    - total: value + token. The two parts are on comparable scales
      by design: one decisive value (1.0) counts as much as full
      token coverage (1.0).
    """
    key_values = extract_key_values(clause)
    norm_values = [_normalize(v) for v in key_values]
    doc_freq = [sum(1 for t in node_texts if v in t) for v in norm_values]
    clause_tokens = set(tokenize(CITATION_RE.sub("", clause)))
    scores: list[tuple[float, float, float]] = []
    for j, text in enumerate(node_texts):
        value_score = sum(
            1.0 / df for v, df in zip(norm_values, doc_freq)
            if df and v in text)
        if clause_tokens:
            token_score = (len(clause_tokens & node_token_sets[j])
                           / len(clause_tokens))
        else:
            token_score = 0.0
        scores.append((value_score, token_score, value_score + token_score))
    return key_values, scores


@dataclass
class CitationCheck:
    """Outcome of the two-stage check for one citation in one clause."""

    label: int
    sentence: str
    status: str  # "VERIFIED", "UNVERIFIED", or "UNSUPPORTED"
    clause: str = ""                    # the clause the citation was judged on
    node_id: str | None = None          # cited node, when the label resolves
    likely_label: int | None = None     # best-scoring shown node, when not cited
    likely_node_id: str | None = None
    key_values: list[str] = field(default_factory=list)
    support_score: float = 0.0          # cited node's total support score
    value_score: float = 0.0            # cited node's value component
    best_score: float = 0.0             # best total among the shown nodes


def check_citations(answer: str,
                    ranked: list[tuple[Node, float]]) -> list[CitationCheck]:
    """Run both verification stages over every citation in an answer.

    One check per (clause, distinct label) pair, in answer order.
    A citation is VERIFIED only when its label resolves to a shown
    node AND that node attains the best support score for the clause
    among the shown nodes (ties allowed) AND, when the clause carries
    key values, the node's value component is above zero (see
    ``_clause_scores`` for the scoring rule).
    """
    node_texts = [_normalize(node.text) for node, _ in ranked]
    node_token_sets = [set(tokenize(node.text)) for node, _ in ranked]
    checks: list[CitationCheck] = []
    for sentence in split_sentences(answer):
        for clause in split_clauses(sentence):
            labels = [int(m) for m in CITATION_RE.findall(clause)]
            if not labels:
                continue
            key_values, scores = _clause_scores(
                clause, node_texts, node_token_sets)
            best_score = max((s[2] for s in scores), default=0.0)
            for label in dict.fromkeys(labels):
                if not 1 <= label <= len(ranked):
                    checks.append(CitationCheck(
                        label=label, sentence=sentence, clause=clause,
                        status="UNVERIFIED", key_values=key_values,
                        best_score=best_score))
                    continue
                value_c, _token_c, total_c = scores[label - 1]
                supported = (
                    total_c >= best_score - 1e-9
                    and (not key_values or value_c > 0))
                likely = None
                if not supported:
                    better = [(scores[j][2], j + 1)
                              for j in range(len(ranked))
                              if j + 1 != label
                              and scores[j][2] > total_c + 1e-9]
                    if better:
                        likely = min(
                            better, key=lambda p: (-p[0], p[1]))[1]
                    elif key_values and value_c == 0:
                        holders = [(scores[j][2], j + 1)
                                   for j in range(len(ranked))
                                   if j + 1 != label and scores[j][0] > 0]
                        if holders:
                            likely = min(
                                holders, key=lambda p: (-p[0], p[1]))[1]
                node = ranked[label - 1][0]
                checks.append(CitationCheck(
                    label=label, sentence=sentence, clause=clause,
                    status="VERIFIED" if supported else "UNSUPPORTED",
                    node_id=node.id,
                    likely_label=likely,
                    likely_node_id=(ranked[likely - 1][0].id
                                    if likely else None),
                    key_values=key_values,
                    support_score=total_c,
                    value_score=value_c,
                    best_score=best_score))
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
            if check.key_values and check.value_score == 0:
                basis = ("none of the clause's key values appear in the "
                         "cited node: " + ", ".join(check.key_values))
            else:
                basis = (f"support score {check.support_score:.2f} for the "
                         f"cited node, below the best shown node's "
                         f"{check.best_score:.2f}")
            line = (f"  [n{idx}] UNSUPPORTED -- {basis}. "
                    f"Claim (clause): \"{check.clause}\"")
            if check.likely_label:
                line += (f" The best-scoring node is "
                         f"[n{check.likely_label}] {check.likely_node_id}, "
                         f"the likely correct citation.")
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
