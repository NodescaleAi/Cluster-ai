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


def confidence_summary(scores: list[int]) -> dict:
    """Summarize human 1–5 scores with a Wilson interval for score >= 4."""
    import math

    if not scores or any(type(score) is not int or not 1 <= score <= 5 for score in scores):
        raise ValueError("scores must be a non-empty list of integers from 1 through 5")
    count = len(scores)
    successes = sum(score >= 4 for score in scores)
    proportion = successes / count
    z = 1.959963984540054
    denominator = 1 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count)) / denominator
    return {
        "count": count,
        "mean_score": round(sum(scores) / count, 4),
        "score_at_least_4_fraction": round(proportion, 4),
        "score_at_least_4_wilson_95_ci": [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)],
        "interval_note": "Wilson interval describes reviewer ratings only; it is not a model confidence estimate.",
    }
