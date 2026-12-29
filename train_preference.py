"""Rights-gated Direct Preference Optimization for Cluster AI checkpoints."""
from __future__ import annotations
import argparse, copy, hashlib, json, math, random
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F
from cluster_ai.checkpointing import load_checkpoint
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer
from rights_evidence_registry import audit_registry

ALLOWED_PERMISSION_BASES = {"created_by_contributor", "public_domain", "license_permits_training", "written_permission", "explicit_informed_consent", "ai_generated_original_draft"}

def validate_preference_record(record: Any, index: int) -> dict:
    if not isinstance(record, dict):
        raise ValueError(f"record {index}: expected an object")
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"record {index}: metadata must be an object")
    for field in ("dataset_id", "example_id", "source", "license", "permission_basis", "review_status"):
        if not isinstance(metadata.get(field), str) or not metadata[field].strip():
            raise ValueError(f"record {index}: metadata.{field} must be non-empty")
    if metadata["review_status"] != "approved":
        raise ValueError(f"record {index}: preference pair is not approved")
    if any(marker in metadata["license"].casefold() for marker in ("pending", "undecided", "not yet determined")):
        raise ValueError(f"record {index}: unresolved license/rights declaration")
    if metadata["permission_basis"] not in ALLOWED_PERMISSION_BASES:
        raise ValueError(f"record {index}: unsupported permission_basis")
    for field in ("prompt", "chosen", "rejected"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"record {index}: {field} must be non-empty text")
    if record["chosen"].strip() == record["rejected"].strip():
        raise ValueError(f"record {index}: chosen and rejected answers must differ")
    return record

def load_preference_records(path: Path, rights_registry: Path) -> list[dict]:
    records, seen = [], set()
    for index, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = validate_preference_record(json.loads(raw), index)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {index}: invalid JSON: {exc.msg}") from exc
        example_id = record["metadata"]["example_id"]
        if example_id in seen:
            raise ValueError(f"line {index}: duplicate example_id {example_id}")
        seen.add(example_id)
        records.append(record)
    if len(records) < 2:
        raise ValueError("At least two approved preference pairs are required.")
    rights = audit_registry(path, rights_registry, "internal_training")
    if not rights["passed"]:
        raise ValueError("Preference dataset failed rights preflight: " + "; ".join(rights["blockers"][:8]))
    return records

def completion_log_probability(model, tokenizer: ByteTokenizer, prompt: str, completion: str, block_size: int, device) -> torch.Tensor:
    prompt_ids, completion_ids = tokenizer.encode(prompt), tokenizer.encode(completion)
    if not prompt_ids or not completion_ids:
        raise ValueError("Prompt and completion must both encode to at least one byte.")
    if len(completion_ids) + 1 > block_size:
        raise ValueError("Completion exceeds model context; shorten it before preference training.")
    prompt_ids = prompt_ids[-(block_size - len(completion_ids)):]
    sequence = prompt_ids + completion_ids
    if len(sequence) < 2:
        raise ValueError("Preference sequence must contain at least two tokens.")
    inputs = torch.tensor([sequence[:-1]], dtype=torch.long, device=device)
    targets = torch.tensor([sequence[1:]], dtype=torch.long, device=device)
    logits, _ = model(inputs)
    token_log_probs = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    answer_start = len(prompt_ids) - 1
    return token_log_probs[:, answer_start:].sum()

def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor, reference_chosen: torch.Tensor, reference_rejected: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    policy_margin = policy_chosen - policy_rejected
    reference_margin = reference_chosen - reference_rejected
    return -F.logsigmoid(beta * (policy_margin - reference_margin)).mean()

def run_training(checkpoint_path: Path, dataset_path: Path, rights_registry: Path, output_path: Path, steps: int = 100, learning_rate: float = 1e-5, beta: float = 0.1, seed: int = 42, force_cpu: bool = False) -> dict:
    if steps < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("steps and learning_rate must be positive.")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive.")
    records = load_preference_records(dataset_path, rights_registry)
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model_config = checkpoint["model_config"]
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    if model_config["vocab_size"] != tokenizer.vocab_size:
        raise ValueError("Checkpoint tokenizer vocabulary does not match model configuration.")
    policy = ClusterLanguageModel(**model_config)
    policy.load_state_dict(checkpoint["model_state_dict"], strict=True)
    reference = copy.deepcopy(policy)
    policy.to(device).train()
    reference.to(device).eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate)
    history = []
    for step in range(steps):
        record = records[step % len(records)]
        prompt, chosen, rejected = record["prompt"], record["chosen"], record["rejected"]
        p_chosen = completion_log_probability(policy, tokenizer, prompt, chosen, policy.block_size, device)
        p_rejected = completion_log_probability(policy, tokenizer, prompt, rejected, policy.block_size, device)
        with torch.no_grad():
            r_chosen = completion_log_probability(reference, tokenizer, prompt, chosen, reference.block_size, device)
            r_rejected = completion_log_probability(reference, tokenizer, prompt, rejected, reference.block_size, device)
        loss = dpo_loss(p_chosen, p_rejected, r_chosen, r_rejected, beta)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite DPO loss.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    report = {
        "method": "DPO",
        "optimizer_steps_completed": steps,
        "beta": beta,
        "learning_rate": learning_rate,
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "starting_checkpoint": str(checkpoint_path),
        "mean_training_loss": sum(history) / len(history),
        "rights_scope": "internal_training",
        "note": "DPO training completed on approved pairs; held-out semantic evaluation is still required.",
    }
    result = dict(checkpoint)
    result.update({"model_state_dict": policy.state_dict(), "preference_training": report})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output_path)
    return report

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Approved SFT checkpoint")
    parser.add_argument("--dataset", type=Path, required=True, help="Approved preference-pair JSONL")
    parser.add_argument("--rights-registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/preference/cluster_ai_dpo.pt"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    try:
        report = run_training(args.checkpoint, args.dataset, args.rights_registry, args.output, args.steps, args.learning_rate, args.beta, args.seed, args.cpu)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Preference checkpoint: {args.output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
