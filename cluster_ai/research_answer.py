"""Source-grounded extractive web research, without pretrained models."""
import re
from cluster_ai.research import deep_search
from cluster_ai.research_pages import fetch_page_text

STOP = set("a an and are as at be by for from how in is it of on or that the to what when where which who why with tell me about explain please".split())

def terms(text):
    return {word for word in re.findall(r"[^\W_]+", text.casefold()) if len(word) > 1 and word not in STOP}

def research_answer(query, max_sources=8, max_passages=5):
    """Return relevant source passages with numbered citations; never invent a summary."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Enter a non-empty research question.")
    sources = deep_search(query.strip(), max_results=max_sources)
    wanted = terms(query)
    ranked = []
    for index, source in enumerate(sources, 1):
        text = fetch_page_text(source["url"], max_chars=20000) or source.get("page_text", "")
        title_terms = terms(source.get("title", ""))
        for passage in re.split(r"(?<=[.!?।])\s+", text):
            passage = passage.strip()
            if not 40 <= len(passage) <= 1200:
                continue
            words = terms(passage)
            overlap = len(wanted & words)
            if not overlap:
                continue
            score = overlap / max(1, len(wanted)) + 0.15 * len(wanted & title_terms) / max(1, len(wanted))
            ranked.append((score, index, passage))
    ranked.sort(key=lambda row: row[0], reverse=True)
    selected, seen = [], set()
    for score, index, passage in ranked:
        key = passage.casefold()
        if key in seen:
            continue
        seen.add(key)
        selected.append((index, passage))
        if len(selected) >= max_passages:
            break
    if not selected:
        return "No relevant readable passages found. Try a more specific question."
    used = {index for index, _ in selected}
    lines = ["Relevant passages found on the web (not an AI-written summary):"]
    lines.extend(f"[{index}] {passage}" for index, passage in selected)
    lines.append("\nSources:")
    for index in sorted(used):
        source = sources[index - 1]
        lines.append(f"[{index}] {source.get('title') or 'Untitled'} — {source['url']}")
    return "\n".join(lines)
