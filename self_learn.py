"""Autonomous, bounded web knowledge collection. Does not train model weights."""
import argparse
import time
from cluster_ai.knowledge import save_sources
from cluster_ai.research import deep_search

TOPICS = (
    "computer science fundamentals", "mathematics fundamentals",
    "physics fundamentals", "biology fundamentals", "world history",
    "geography fundamentals", "economics fundamentals", "astronomy fundamentals",
    "chemistry fundamentals", "software engineering fundamentals",
)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--interval", type=int, default=60, help="Seconds between searches")
    parser.add_argument("--sources", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or args.interval < 10 or not 1 <= args.sources <= 8:
        parser.error("rounds must be 1-100, interval at least 10, sources 1-8")
    for cycle in range(args.rounds):
        for index, topic in enumerate(TOPICS):
            try:
                sources = deep_search(topic, max_results=args.sources)
                readable = [s for s in sources if s.get("page_text")]
                saved = save_sources(readable)
                print(f"Round {cycle+1}: {topic}: {saved} readable sources saved", flush=True)
            except Exception as exc:
                print(f"{topic}: {type(exc).__name__}: {exc}", flush=True)
            if cycle < args.rounds - 1 or index < len(TOPICS) - 1:
                time.sleep(args.interval)

if __name__ == "__main__":
    main()
