"""Ingest JSON-LD documents into citable node records.

Each document in ``trag/corpus/`` is expanded and flattened with
jsonld-ex (``JsonLdEx``), and its provenance note is extracted with
``JsonLdEx.get_provenance``. Flattening yields one record per node that
carries a stable ``@id`` IRI; blank nodes (no ``@id``) are skipped,
because a node you cannot point at is a node you cannot cite.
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


@dataclass
class Node:
    """One citable unit of the corpus: a flattened JSON-LD node."""

    id: str
    type: str
    properties: dict[str, list[str]] = field(default_factory=dict)
    source_file: str = ""
    source: str = ""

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
        for raw in processor.flatten(doc):
            node_id = raw.get("@id")
            if not node_id or node_id.startswith("_:"):
                continue  # not citable: no stable IRI
            types = raw.get("@type") or ["Thing"]
            props: dict[str, list[str]] = {}
            for key, vals in raw.items():
                if key in ("@id", "@type"):
                    continue
                props[_short(key)] = _values(vals)
            nodes.append(Node(
                id=node_id,
                type=_short(types[0]),
                properties=props,
                source_file=path.name,
                source=source,
            ))
    return nodes, doc_count
