"""ProvenanceRAG: typed-context RAG over JSON-LD, answered by Gemma.

Every factual claim in an answer must cite a retrieved JSON-LD node, and
every citation is verified against the corpus before the answer is shown.
Unverifiable citations are flagged, never passed silently.
"""

__version__ = "0.1.0"
