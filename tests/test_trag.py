"""Offline tests for ProvenanceRAG. No network, no API key required."""

import pytest

from trag.ask import check_citations, split_clauses, verify_citations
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


# The two answers below are the real gemma4:31b outputs logged by the
# evaluation (experiments/logs/live_runs_run2.json, questions b3 and
# b4). They are the cases the sentence-level checker got wrong in
# Run 2: b3 was falsely flagged, and a b4 swap was invisible because
# both shown nodes contain the answer's only key value.

B3_QUESTION = ("Which tool lets me run the model family created by "
               "Google DeepMind on my own computer?")
B3_ANSWER = (
    "Ollama lets you run open models such as Gemma [n2], which is a "
    "family of lightweight, state-of-the-art open models created by "
    "Google DeepMind [n1], on your own computer [n2].")

B4_QUESTION = "Where is the author of jsonld-ex based?"
B4_ANSWER = ("The author of jsonld-ex is Muntaser Syed [n1], who is "
             "based in Melbourne, Florida [n2].")
B4_ANSWER_SWAPPED = ("The author of jsonld-ex is Muntaser Syed [n2], "
                     "who is based in Melbourne, Florida [n1].")


def test_clause_split_relative_insertion():
    # The relative clause is an insertion: the main clause resumes
    # after it, and the trailing citation belongs to the resumed
    # fragment, not to the insertion.
    assert split_clauses(B3_ANSWER) == [
        "Ollama lets you run open models such as Gemma [n2],",
        "which is a family of lightweight, state-of-the-art open "
        "models created by Google DeepMind [n1],",
        "on your own computer [n2].",
    ]
    # A capitalized word after a comma is a name list inside the
    # clause, not a resumption: "Melbourne, Florida" stays together.
    assert split_clauses(B4_ANSWER) == [
        "The author of jsonld-ex is Muntaser Syed [n1],",
        "who is based in Melbourne, Florida [n2].",
    ]


def test_per_clause_attribution_b3(corpus):
    # Two claims in one sentence, two citations, each backed by its
    # own node. Judged per clause, both verify; judged per sentence,
    # the Ollama citation was flagged in Run 2 because the sentence's
    # only key value lives in the Gemma node.
    nodes, _ = corpus
    ranked = retrieve(B3_QUESTION, nodes, k=4)
    checks = check_citations(B3_ANSWER, ranked)
    assert len(checks) == 3
    assert [c.status for c in checks] == ["VERIFIED"] * 3
    assert checks[0].clause.startswith("Ollama lets you run")
    assert checks[1].clause.startswith("which is a family")
    assert checks[2].clause.startswith("on your own computer")


def test_discriminative_scoring_b4_genuine(corpus):
    # The answer's only key value, "Muntaser Syed", sits in two shown
    # nodes (the Person node, and author.name on the jsonld-ex node).
    # Presence cannot separate them; the scored comparison can, and
    # the genuine citations verify.
    nodes, _ = corpus
    ranked = retrieve(B4_QUESTION, nodes, k=4)
    checks = check_citations(B4_ANSWER, ranked)
    assert len(checks) == 2
    assert [c.status for c in checks] == ["VERIFIED", "VERIFIED"]


def test_discriminative_scoring_b4_swapped(corpus):
    # Same answer with the two citations traded. The based-in clause
    # now cites the jsonld-ex node, whose text covers none of it,
    # while the Person node scores best: flagged, with the right
    # node named.
    nodes, _ = corpus
    ranked = retrieve(B4_QUESTION, nodes, k=4)
    checks = check_citations(B4_ANSWER_SWAPPED, ranked)
    by_label = {c.label: c for c in checks}
    assert by_label[1].status == "UNSUPPORTED"
    assert by_label[1].likely_label == 2
    assert by_label[1].likely_node_id == "https://muntasersyed.com/"
    assert "Melbourne" in by_label[1].clause
