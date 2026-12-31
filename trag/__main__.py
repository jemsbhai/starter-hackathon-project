"""ProvenanceRAG command line.

Usage:
    python -m trag stats
    python -m trag ask "When are submissions due for the 305 CodeFest hackathon?"
    python -m trag demo
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from .ask import ask
from .ingest import load_corpus

DEMO_QUESTIONS = [
    "What is jsonld-ex, and who is its author?",
    "How can I run Gemma models on my own computer?",
    "When are submissions due for the 305 CodeFest hackathon, and who sponsors it?",
]


def cmd_stats(_args) -> int:
    nodes, doc_count = load_corpus()
    print(f"Documents ingested: {doc_count}")
    print(f"Citable nodes:      {len(nodes)}")
    counts = Counter(n.type for n in nodes)
    for node_type, count in sorted(counts.items()):
        print(f"  {node_type}: {count}")
    print()
    for node in nodes:
        print(f"  {node.id}  (@type: {node.type}, from {node.source_file})")
    return 0


def cmd_ask(args) -> int:
    nodes, _ = load_corpus()
    print(ask(args.question, nodes))
    return 0


def cmd_demo(_args) -> int:
    nodes, _ = load_corpus()
    for i, question in enumerate(DEMO_QUESTIONS, start=1):
        print(f"\n===== Demo question {i} of {len(DEMO_QUESTIONS)} =====\n")
        print(ask(question, nodes))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("stats", help="ingest the corpus and print node stats")
    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question")
    sub.add_parser("demo", help="run the three canned demo questions")
    args = parser.parse_args(argv)
    handler = {"stats": cmd_stats, "ask": cmd_ask, "demo": cmd_demo}[args.command]
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
