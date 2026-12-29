"""Run one gated SFT improvement cycle with before/after held-out evaluation.

The cycle refuses to proceed unless dataset review and rights preflight pass.
Evaluation captures model responses for human review; it never auto-approves a
checkpoint based on loss or unverified semantic scores.
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)

def run_cycle(dataset: Path, rights_registry: Path, preflight_config: Path,
              base_checkpoint: Path, benchmark: Path, output_dir: Path,
              steps: int | None = None, cpu: bool = False) -> dict:
    for path in (dataset, rights_registry, preflight_config, base_checkpoint, benchmark):
        if not path.is_file():
            raise FileNotFoundError(f"Required input does not exist: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    preflight_report = output_dir / "preflight.json"
    split_dir = output_dir / "sft_data"
    sft_dir = output_dir / "sft"
    before_report = output_dir / "evaluation_before.json"
    after_report = output_dir / "evaluation_after.json"

    run([sys.executable, "native_training_preflight.py",
         "--dataset", str(dataset), "--config", str(preflight_config),
         "--rights-registry", str(rights_registry),
         "--output", str(preflight_report), "--require-ready"])
    run([sys.executable, "prepare_sft_data.py", "--input", str(dataset),
         "--output-dir", str(split_dir), "--validation-fraction", "0.1",
         "--seed", "42", "--stratify-language"])
    evaluate_command = [sys.executable, "evaluate_generation.py", "--checkpoint",
                        str(base_checkpoint), "--benchmark", str(benchmark),
                        "--output", str(before_report), "--cpu" if cpu else "--seed", "42"]
    if cpu:
        evaluate_command = [item for item in evaluate_command if item != "--seed"] + ["--seed", "42"]
    run(evaluate_command)

    sft_command = [sys.executable, "train_sft.py", "--init-checkpoint",
                   str(base_checkpoint), "--train", str(split_dir / "train.jsonl"),
                   "--validation", str(split_dir / "validation.jsonl"),
                   "--config", "configs/sft_cpu.json", "--output-dir", str(sft_dir)]
    if steps is not None:
        sft_command.extend(["--max-steps", str(steps)])
    if cpu:
        sft_command.append("--cpu")
    run(sft_command)

    run([sys.executable, "evaluate_generation.py", "--checkpoint",
         str(sft_dir / "cluster_ai_sft.pt"), "--benchmark", str(benchmark),
         "--output", str(after_report), "--seed", "42"] + (["--cpu"] if cpu else []))

    result = {
        "schema_version": 1,
        "status": "completed_for_human_review",
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "base_checkpoint": str(base_checkpoint),
        "benchmark_sha256": hashlib.sha256(benchmark.read_bytes()).hexdigest(),
        "preflight": str(preflight_report),
        "before_evaluation": str(before_report),
        "sft_report": str(sft_dir / "sft_report.json"),
        "candidate_checkpoint": str(sft_dir / "cluster_ai_sft.pt"),
        "after_evaluation": str(after_report),
        "human_review_required": True,
        "note": "Compare the before/after response sets with the benchmark rubric. Do not promote automatically; check capability regressions and data rights.",
    }
    (output_dir / "improvement_cycle.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rights-registry", type=Path, required=True)
    parser.add_argument("--preflight-config", type=Path, default=Path("configs/native_cpu.json"))
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/improvement_cycle"))
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    try:
        result = run_cycle(args.dataset, args.rights_registry, args.preflight_config,
                           args.base_checkpoint, args.benchmark, args.output_dir,
                           args.max_steps, args.cpu)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
