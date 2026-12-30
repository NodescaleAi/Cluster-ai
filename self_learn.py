"""Autonomous, bounded web knowledge collection. Does not train model weights."""
import argparse
import json
import itertools
import time
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen
from cluster_ai.research_pages import fetch_page_text
from cluster_ai.knowledge import save_sources
from cluster_ai.research import deep_search

TOPICS = (
    "computer science fundamentals", "mathematics fundamentals",
    "physics fundamentals", "biology fundamentals", "world history",
    "geography fundamentals", "economics fundamentals", "astronomy fundamentals",
    "chemistry fundamentals", "software engineering fundamentals",
)

def wikipedia_sources(topic, limit):
    """Fallback discovery for general topics when the search engine is unavailable."""
    params = urlencode({"action": "query", "list": "search", "srsearch": topic,
                        "srlimit": limit, "format": "json", "origin": "*"})
    request = Request("https://en.wikipedia.org/w/api.php?" + params,
                      headers={"User-Agent": "ClusterAIResearch/1.0 (public educational research)"})
    with urlopen(request, timeout=12) as response:
        data = json.load(response)
    sources = []
    for item in data.get("query", {}).get("search", []):
        title = item["title"]
        url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
        page_text = fetch_page_text(url)
        if page_text:
            sources.append({"title": title, "url": url, "page_text": page_text})
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--interval", type=int, default=60, help="Seconds between searches")
    parser.add_argument("--sources", type=int, default=3)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or args.interval < 0 or not 1 <= args.sources <= 8:
        parser.error("rounds must be 1-100, interval nonnegative, sources 1-8")
    for cycle in (itertools.count() if args.continuous else range(args.rounds)):
        for index, topic in enumerate(TOPICS):
            readable = []
            try:
                sources = deep_search(topic, max_results=args.sources)
                readable = [s for s in sources if s.get("page_text")]
                print(f"{topic}: web search found {len(sources)} results, {len(readable)} readable", flush=True)
            except Exception as exc:
                print(f"{topic}: web search failed: {type(exc).__name__}: {exc}", flush=True)
            if not readable:
                try:
                    readable = wikipedia_sources(topic, args.sources)
                    print(f"{topic}: Wikipedia fallback found {len(readable)} readable sources", flush=True)
                except Exception as exc:
                    print(f"{topic}: Wikipedia fallback failed: {type(exc).__name__}: {exc}", flush=True)
            saved = save_sources(readable)
            print(f"Round {cycle+1}: {topic}: {saved} readable sources saved", flush=True)
            if cycle < args.rounds - 1 or index < len(TOPICS) - 1:
                if args.interval:
                    time.sleep(args.interval)

if __name__ == "__main__":
    main()
