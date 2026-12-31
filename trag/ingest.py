"""Ingest JSON-LD documents into citable node records.

Each document in ``trag/corpus/`` is expanded and flattened with
jsonld-ex (``JsonLdEx``), and its provenance note is extracted with
``JsonLdEx.get_provenance``. Flattening yields one record per node that
carries a stable ``@id`` IRI; blank nodes (no ``@id``) never become
records of their own, because a node you cannot point at is a node you
cannot cite.

Blank nodes still carry facts, though (a publisher's name, an author's
name), and dropping them outright would hide those facts from the
model. So when a citable node references a blank node, the blank
node's scalar (literal) properties are inlined into the parent record
under dotted property paths: the publisher Organization inside the
JSON-LD 1.1 node becomes ``publisher.name`` on the article node itself.
The values stay attributed to the parent node and its source file,
which is where they physically live in the document, and the parent
record lists every dotted path it absorbed in ``Node.inlined``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from jsonld_ex.processor import JsonLdEx

CORPUS_DIR = Path(__file__).parent / "corpus"


def _short(iri: str) -> str:
    """Turn a full IRI into its final path/fragment segment."""
    if not isinstance(iri, str):
        return str(iri)
    return iri.rsplit("/", 1)[-1].rsplit("#", 1)[-1] or iri


def _values(raw) -> list[str]:
    """Normalize an expanded JSON-LD value list to plain strings."""
    out: list[str] = []
    items = raw if isinstance(raw, list) else [raw]
    for item in items:
        if isinstance(item, dict):
            if "@value" in item:
                out.append(str(item["@value"]))
            elif "@id" in item:
                out.append(str(item["@id"]))
        else:
            out.append(str(item))
    return out


def _literal_values(raw) -> list[str]:
    """Only the literal (``@value``) entries of an expanded value list.

    Node references (``@id``) are not scalars and are left out; this is
    what blank-node inlining is allowed to absorb.
    """
    out: list[str] = []
    items = raw if isinstance(raw, list) else [raw]
    for item in items:
        if isinstance(item, dict):
            if "@value" in item:
                out.append(str(item["@value"]))
        else:
            out.append(str(item))
    return out


def _blank_scalars(raw: dict) -> dict[str, list[str]]:
    """Scalar properties of one flattened blank node, keyed by short name.

    The node's ``@type`` is included under ``type``; references to other
    nodes are not scalars and are skipped.
    """
    props: dict[str, list[str]] = {}
    types = raw.get("@type") or []
    if types:
        props["type"] = [_short(types[0])]
    for key, vals in raw.items():
        if key in ("@id", "@type"):
            continue
        lits = _literal_values(vals)
        if lits:
            props[_short(key)] = lits
    return props


@dataclass
class Node:
    """One citable unit of the corpus: a flattened JSON-LD node."""

    id: str
    type: str
    properties: dict[str, list[str]] = field(default_factory=dict)
    source_file: str = ""
    source: str = ""
    # Dotted property paths absorbed from nested blank nodes during
    # ingest (e.g. "publisher.name"). The values live in ``properties``
    # under the same paths and come from this node's own document.
    inlined: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        """Flat text blob used for retrieval scoring."""
        parts = [self.type]
        for prop, vals in self.properties.items():
            parts.append(prop)
            parts.extend(vals)
        return " ".join(parts)

    def context_lines(self) -> list[str]:
        """Human/LLM-readable rendering; blank-node refs are omitted."""
        lines = [f"@type: {self.type} | @id: {self.id}"]
        for prop, vals in self.properties.items():
            visible = [v for v in vals if not v.startswith("_:")]
            if visible:
                lines.append(f"{prop}: {'; '.join(visible)}")
        return lines


def load_corpus(corpus_dir: Path | None = None,
                processor: JsonLdEx | None = None) -> tuple[list[Node], int]:
    """Load every ``*.jsonld`` file in the corpus directory.

    Returns ``(nodes, document_count)``. Raises if a document fails
    JSON-LD expansion, so malformed input never enters the corpus.
    """
    corpus_dir = Path(corpus_dir) if corpus_dir else CORPUS_DIR
    processor = processor or JsonLdEx()
    nodes: list[Node] = []
    doc_count = 0
    for path in sorted(corpus_dir.glob("*.jsonld")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc_count += 1
        processor.expand(doc)  # validation pass: raises on bad JSON-LD
        provenance = processor.get_provenance(doc)
        source = getattr(provenance, "source", None) or ""
        flat = processor.flatten(doc)
        # Blank nodes get no record of their own, but their scalar
        # properties are collected here so citable parents can absorb
        # them under dotted paths (see the module docstring).
        blanks: dict[str, dict[str, list[str]]] = {}
        for raw in flat:
            blank_id = raw.get("@id")
            if blank_id and blank_id.startswith("_:"):
                blanks[blank_id] = _blank_scalars(raw)
        for raw in flat:
            node_id = raw.get("@id")
            if not node_id or node_id.startswith("_:"):
                continue  # not citable: no stable IRI
            types = raw.get("@type") or ["Thing"]
            props: dict[str, list[str]] = {}
            inlined: list[str] = []
            for key, vals in raw.items():
                if key in ("@id", "@type"):
                    continue
                short = _short(key)
                props[short] = _values(vals)
                items = vals if isinstance(vals, list) else [vals]
                for item in items:
                    if not (isinstance(item, dict)
                            and str(item.get("@id", "")).startswith("_:")):
                        continue
                    for sub, subvals in blanks.get(item["@id"], {}).items():
                        dotted = f"{short}.{sub}"
                        props.setdefault(dotted, []).extend(subvals)
                        if dotted not in inlined:
                            inlined.append(dotted)
            nodes.append(Node(
                id=node_id,
                type=_short(types[0]),
                properties=props,
                source_file=path.name,
                source=source,
                inlined=inlined,
            ))
    return nodes, doc_count
