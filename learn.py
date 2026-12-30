"""Search the public web and save source-linked notes to Cluster AI's local knowledge base."""
from __future__ import annotations

import argparse

from cluster_ai.knowledge import document_count, save_sources
from cluster_ai.research import deep_search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="+", help="Topic to research and remember")
    parser.add_argument("--max-results", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.max_results <= 10:
        parser.error("--max-results must be between 1 and 10")
    query = " ".join(args.query).strip()
    print(f"Searching the public web for: {query}")
    sources = deep_search(query, max_results=args.max_results)
    if not sources:
        print("No sources found. Try another query.")
        return
    saved = save_sources(sources)
    print(f"Saved/updated {saved} source notes.")
    for index, source in enumerate(sources, 1):
        print(f"[{index}] {source['title']} — {source['url']}")
    print(f"Knowledge base now contains {document_count()} source documents.")
    print("Note: saved notes are retrieval context, not new model training.")


if __name__ == "__main__":
    main()
