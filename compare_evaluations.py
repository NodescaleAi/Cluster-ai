"""Compare two reproducible evaluation reports on identical evaluation inputs."""

import argparse
import json
import math
from pathlib import Path

REQUIRED = (
    "evaluation_schema_version",
    "checkpoint_sha256",
    "evaluation_file_sha256",
    "tokenizer_sha256",
    "evaluation_settings",
    "tokens_evaluated",
    "mean_loss",
    "perplexity",
)


def load_report(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as source:
        report = json.load(source)
    if not isinstance(report, dict):
        raise ValueError(f"{path}: evaluation report must be a JSON object")
    missing = [key for key in REQUIRED if key not in report]
    if missing:
        raise ValueError(f"{path}: missing required fields: {', '.join(missing)}")
    if report["evaluation_schema_version"] != 1:
        raise ValueError(f"{path}: unsupported evaluation schema version")
    for key in ("checkpoint_sha256", "evaluation_file_sha256", "tokenizer_sha256"):
        value = report[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{path}: {key} must be a lowercase SHA-256 digest")
    if not isinstance(report["evaluation_settings"], dict):
        raise ValueError(f"{path}: evaluation_settings must be an object")
    if type(report["tokens_evaluated"]) is not int or report["tokens_evaluated"] < 1:
        raise ValueError(f"{path}: tokens_evaluated must be a positive integer")
    for key in ("mean_loss", "perplexity"):
        value = report[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < (0 if key == "mean_loss" else 0):
            raise ValueError(f"{path}: {key} must be a finite positive number")
    return report


def compare_reports(baseline: dict, candidate: dict) -> dict:
    for label, report in (("baseline", baseline), ("candidate", candidate)):
        missing = [key for key in REQUIRED if key not in report]
        if missing:
            raise ValueError(f"{label}: missing required fields: {', '.join(missing)}")
        if report["evaluation_schema_version"] != 1:
            raise ValueError(f"{label}: unsupported evaluation schema version")
    for key in ("evaluation_file_sha256", "tokenizer_sha256", "evaluation_settings", "tokens_evaluated"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Cannot compare: {key} differs between reports.")
    if baseline["checkpoint_sha256"] == candidate["checkpoint_sha256"]:
        raise ValueError("Baseline and candidate refer to the same checkpoint.")
    baseline_loss = float(baseline["mean_loss"])
    candidate_loss = float(candidate["mean_loss"])
    baseline_ppl = float(baseline["perplexity"])
    candidate_ppl = float(candidate["perplexity"])
    if not all(math.isfinite(v) and v >= 0 for v in (baseline_loss, candidate_loss)) or not all(math.isfinite(v) and v > 0 for v in (baseline_ppl, candidate_ppl)):
        raise ValueError("Loss and perplexity values must be finite and positive.")
    delta_loss = candidate_loss - baseline_loss
    delta_ppl = candidate_ppl - baseline_ppl
    if delta_loss < 0:
        outcome = "candidate_lower_loss"
    elif delta_loss > 0:
        outcome = "baseline_lower_loss"
    else:
        outcome = "equal_loss"
    warnings = []
    for key in ("device",):
        if baseline.get(key) != candidate.get(key):
            warnings.append(f"{key} differs; small numerical variation may occur.")
    for key in ("runtime",):
        if baseline.get(key) != candidate.get(key):
            warnings.append(f"{key} differs; runtime variation may affect exact reproducibility.")
    return {
        "comparison_schema_version": 1,
        "status": "compared",
        "outcome_by_mean_loss": outcome,
        "baseline": {
            "checkpoint_sha256": baseline["checkpoint_sha256"],
            "mean_loss": baseline_loss,
            "perplexity": baseline_ppl,
        },
        "candidate": {
            "checkpoint_sha256": candidate["checkpoint_sha256"],
            "mean_loss": candidate_loss,
            "perplexity": candidate_ppl,
        },
        "delta_candidate_minus_baseline": {
            "mean_loss": delta_loss,
            "perplexity": delta_ppl,
        },
        "relative_mean_loss_change_percent": (delta_loss / baseline_loss) * 100.0,
        "evaluation_file_sha256": baseline["evaluation_file_sha256"],
        "tokenizer_sha256": baseline["tokenizer_sha256"],
        "evaluation_settings": baseline["evaluation_settings"],
        "tokens_evaluated": baseline["tokens_evaluated"],
        "warnings": warnings,
        "limitations": [
            "Lower next-token loss or perplexity does not prove better conversational quality, factuality, safety, or multilingual ability.",
            "A fair comparison still depends on a genuinely held-out, representative, rights-cleared evaluation set.",
            "Hashes establish exact file identity, not data quality, independence, or rights.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Baseline evaluation JSON report")
    parser.add_argument("--candidate", required=True, help="Candidate evaluation JSON report")
    parser.add_argument("--output", default="artifacts/evaluation_comparison.json")
    args = parser.parse_args()
    try:
        baseline = load_report(args.baseline)
        candidate = load_report(args.candidate)
        result = compare_reports(baseline, candidate)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
