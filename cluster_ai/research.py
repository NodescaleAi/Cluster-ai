"""Keyless web research using DuckDuckGo HTML results.

This is a lightweight research preview, not a guaranteed or comprehensive search API.
"""
from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import parse_qs, quote_plus, urljoin, urlparse
from urllib.request import Request, urlopen
from cluster_ai.research_pages import fetch_page_text


def _result_url(href):
    """Resolve DuckDuckGo's relative tracking links to the actual source."""
    if not href:
        return ""
    url = urljoin("https://html.duckduckgo.com", href)
    parsed = urlparse(url)
    if parsed.hostname in {"duckduckgo.com", "html.duckduckgo.com"}:
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            url = target
    return url if urlparse(url).scheme in {"http", "https"} else ""


class _ResultsParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self._anchor = False
        self._snippet = False
        self._current = None
        self._buffer = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = set(attrs.get("class", "").split())
        if tag == "a" and "result__a" in classes:
            self._anchor = True
            self._current = {"title": "", "url": _result_url(attrs.get("href", ""))}
            self._buffer = []
        elif tag in {"a", "div", "td"} and classes.intersection({"result__snippet"}):
            self._snippet = True
            self._buffer = []

    def handle_data(self, data):
        if self._anchor or self._snippet:
            self._buffer.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._anchor:
            self._current["title"] = " ".join(" ".join(self._buffer).split())
            if self._current["url"].startswith("http"):
                self.results.append(self._current)
            self._current = None
            self._anchor = False
            self._buffer = []
        elif self._snippet and tag in {"a", "div", "td"}:
            snippet = " ".join(" ".join(self._buffer).split())
            if snippet and self.results:
                self.results[-1]["snippet"] = snippet
            self._snippet = False
            self._buffer = []


def deep_search(query: str, *, max_results: int = 8) -> list[dict[str, str]]:
    """Run several focused query variants and deduplicate source URLs."""
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise ValueError("query must contain 1–500 characters.")
    variants = [query.strip(), query.strip() + " overview", query.strip() + " latest developments"]
    found = []
    seen = set()
    for term in variants:
        url = "https://html.duckduckgo.com/html/?q=" + quote_plus(term)
        request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; ClusterAIResearch/1.0)"})
        with urlopen(request, timeout=12) as response:
            html = response.read(1_500_000).decode("utf-8", errors="replace")
        parser = _ResultsParser()
        parser.feed(html)
        for item in parser.results:
            canonical = item["url"].split("#", 1)[0]
            if canonical in seen:
                continue
            seen.add(canonical)
            host = urlparse(canonical).netloc
            found.append({
                "title": item.get("title", "")[:300],
                "url": canonical[:2000],
                "snippet": item.get("snippet", "")[:800],
                "page_text": fetch_page_text(canonical),
                "domain": host[:200],
            })
            if len(found) >= max_results:
                return found
    return found
