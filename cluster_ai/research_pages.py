"""Bounded extraction of public HTML source pages for research previews."""
from __future__ import annotations
import ipaddress
import socket
from html.parser import HTMLParser
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

class _TextParser(HTMLParser):
    BLOCKED = {"script", "style", "noscript", "svg", "nav", "footer", "header"}
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.parts = []
    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCKED: self.depth += 1
    def handle_endtag(self, tag):
        if tag in self.BLOCKED and self.depth: self.depth -= 1
    def handle_data(self, data):
        if not self.depth:
            value = " ".join(data.split())
            if value: self.parts.append(value)

def _public_url(url):
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password: return False
    try:
        rows = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        return bool(rows) and all(ipaddress.ip_address(row[4][0]).is_global for row in rows)
    except (OSError, ValueError): return False

class _SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _public_url(newurl): raise ValueError("Unsafe redirect target")
        return super().redirect_request(req, fp, code, msg, headers, newurl)

def fetch_page_text(url, max_chars=5000):
    """Return readable text from a public HTML page, or empty text on failure."""
    if not _public_url(url): return ""
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; ClusterAIResearch/1.0)", "Accept": "text/html"})
    try:
        with build_opener(_SafeRedirect).open(request, timeout=8) as response:
            if not _public_url(response.geturl()): return ""
            if "text/html" not in response.headers.get("Content-Type", "").lower(): return ""
            raw = response.read(750000)
        parser = _TextParser()
        parser.feed(raw.decode("utf-8", errors="replace"))
        return " ".join(parser.parts)[:max_chars]
    except (OSError, ValueError): return ""
