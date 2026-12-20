"""Lightweight token-level diagnostics for generated text (not quality scores)."""


def generation_diagnostics(token_ids: list[int]) -> dict:
    """Describe repetition patterns in generated token IDs without judging meaning."""
    if any(not isinstance(token, int) or token < 0 for token in token_ids):
        raise ValueError("token_ids must contain non-negative integers")
    count = len(token_ids)
    unique_ratio = len(set(token_ids)) / count if count else 0.0
    bigrams = [tuple(token_ids[i:i + 2]) for i in range(max(0, count - 1))]
    trigrams = [tuple(token_ids[i:i + 3]) for i in range(max(0, count - 2))]
    repeated_bigram_fraction = (
        (len(bigrams) - len(set(bigrams))) / len(bigrams) if bigrams else 0.0
    )
    repeated_trigram_fraction = (
        (len(trigrams) - len(set(trigrams))) / len(trigrams) if trigrams else 0.0
    )
    return {
        "generated_token_count": count,
        "unique_token_ratio": round(unique_ratio, 4),
        "repeated_bigram_fraction": round(repeated_bigram_fraction, 4),
        "repeated_trigram_fraction": round(repeated_trigram_fraction, 4),
        "interpretation": "descriptive_only_not_a_semantic_quality_score",
    }
