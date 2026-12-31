"""Offline tests for ProvenanceRAG. No network, no API key required."""

import pytest

from trag.ask import verify_citations
from trag.ingest import Node, load_corpus
from trag.retrieve import retrieve


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def test_ingest_counts_and_types(corpus):
    nodes, doc_count = corpus
    assert doc_count == 7
    assert len(nodes) == 7
    types = sorted(n.type for n in nodes)
    assert types == [
        "Dataset",
        "Event",
        "Person",
        "ScholarlyArticle",
        "SoftwareApplication",
        "SoftwareApplication",
        "SoftwareApplication",
    ]


def test_every_node_is_citable(corpus):
    nodes, _ = corpus
    for node in nodes:
        # A citable node needs a stable IRI and a provenance trail.
        assert node.id.startswith("http")
        assert node.source_file.endswith(".jsonld")
        assert node.source  # provenance note extracted from the document


def test_node_properties_survive_expansion(corpus):
    nodes, _ = corpus
    by_id = {n.id: n for n in nodes}
    jsonld_ex = by_id["https://pypi.org/project/jsonld-ex/"]
    assert jsonld_ex.properties["name"] == ["jsonld-ex"]
    assert jsonld_ex.properties["softwareVersion"] == ["0.7.5"]
    assert jsonld_ex.properties["programmingLanguage"] == ["Python"]


def test_blank_node_properties_are_inlined(corpus):
    nodes, _ = corpus
    by_id = {n.id: n for n in nodes}
    article = by_id["https://www.w3.org/TR/json-ld11/"]
    # The publisher is a nested Organization with no @id of its own.
    # Its name must land on the article node under a dotted path,
    # attributed to the article, not as a separate citable record.
    assert "publisher.name" in article.inlined
    assert article.properties["publisher.name"] == [
        "World Wide Web Consortium (W3C)"]
    assert len(nodes) == 7  # the blank node got no record of its own
    # Same mechanism on the jsonld-ex node: its nested Person author.
    app = by_id["https://pypi.org/project/jsonld-ex/"]
    assert "author.name" in app.inlined
    assert app.properties["author.name"] == ["Muntaser Syed"]


def test_retrieval_event_question(corpus):
    nodes, _ = corpus
    ranked = retrieve(
        "When are submissions due for the 305 CodeFest hackathon?",
        nodes, k=4)
    assert ranked[0][0].id == "https://305codefestdec2026.devpost.com/"
    assert ranked[0][0].type == "Event"


def test_retrieval_jsonld_ex_question(corpus):
    nodes, _ = corpus
    ranked = retrieve("What is jsonld-ex, and who is its author?",
                      nodes, k=4)
    assert ranked[0][0].id == "https://pypi.org/project/jsonld-ex/"
    # The author (a Person node) must be in the retrieved context too.
    assert "https://muntasersyed.com/" in [n.id for n, _ in ranked]


def test_retrieval_is_deterministic(corpus):
    nodes, _ = corpus
    q = "How can I run Gemma models on my own computer?"
    first = [(n.id, s) for n, s in retrieve(q, nodes)]
    second = [(n.id, s) for n, s in retrieve(q, nodes)]
    assert first == second


def _fake_ranked():
    return [
        (Node(id="https://example.org/a", type="Dataset"), 5.0),
        (Node(id="https://example.org/b", type="Event"), 3.0),
    ]


def test_citation_verifier_accepts_valid():
    verified, unverified = verify_citations(
        "The dataset is open [n1] and the event is virtual [n2].",
        _fake_ranked())
    assert verified == [1, 2]
    assert unverified == []


def test_citation_verifier_flags_invented_labels():
    verified, unverified = verify_citations(
        "This claim cites a node that was never retrieved [n7].",
        _fake_ranked())
    assert verified == []
    assert unverified == [7]


def test_citation_verifier_mixed():
    verified, unverified = verify_citations(
        "Grounded [n1], invented [n9], grounded again [n2].",
        _fake_ranked())
    assert verified == [1, 2]
    assert unverified == [9]
