"""Offline tests for ProvenanceRAG. No network, no API key required."""

import pytest

from trag.ask import check_citations, verify_citations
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


def _support_ranked():
    article = Node(
        id="https://www.w3.org/TR/json-ld11/",
        type="ScholarlyArticle",
        properties={
            "name": ["JSON-LD 1.1: A JSON-based Serialization "
                     "for Linked Data"],
            "datePublished": ["2020-07-16"],
            "publisher.name": ["World Wide Web Consortium (W3C)"],
        })
    person = Node(
        id="https://example.org/person",
        type="Person",
        properties={
            "name": ["Ada Example"],
            "jobTitle": ["Researcher"],
        })
    return [(article, 9.0), (person, 4.0)]


def test_support_check_accepts_supported_claim():
    checks = check_citations(
        "The JSON-LD 1.1 specification was published by the "
        "World Wide Web Consortium (W3C) [n1].",
        _support_ranked())
    assert len(checks) == 1
    assert checks[0].status == "VERIFIED"
    assert checks[0].node_id == "https://www.w3.org/TR/json-ld11/"


def test_support_check_flags_swapped_citation():
    # Same claim, citation swapped to the Person node: the label
    # resolves (stage 1 passes) but the node holds none of the
    # claim's key values, and the checker must name the right node.
    checks = check_citations(
        "The JSON-LD 1.1 specification was published by the "
        "World Wide Web Consortium (W3C) [n2].",
        _support_ranked())
    assert len(checks) == 1
    assert checks[0].status == "UNSUPPORTED"
    assert checks[0].likely_label == 1
    assert checks[0].likely_node_id == "https://www.w3.org/TR/json-ld11/"


def test_support_check_possessive_name_matches():
    # The sentence carries the name as a possessive ("Syed's"); the
    # node holds the plain name. Normalization strips the possessive
    # on both sides, so the citation counts as supported.
    person = Node(
        id="https://example.org/person",
        type="Person",
        properties={
            "name": ["Muntaser Syed"],
            "jobTitle": ["AI systems researcher"],
        })
    checks = check_citations(
        "Muntaser Syed's job title is AI systems researcher [n1].",
        [(person, 9.0)])
    assert len(checks) == 1
    assert checks[0].status == "VERIFIED"


def test_support_check_invented_label_stays_unverified():
    checks = check_citations(
        "The specification appeared in 2020 [n9].",
        _support_ranked())
    assert len(checks) == 1
    assert checks[0].status == "UNVERIFIED"
    assert checks[0].node_id is None
