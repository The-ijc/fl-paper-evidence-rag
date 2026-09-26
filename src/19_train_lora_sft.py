"""Train a Qwen2.5 LoRA adapter with strict assistant-only loss masking."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
from typing import Any
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sft_pipeline import (
    MODEL_NAME,
    load_jsonl,
    resolve_model_source,
    tokenize_with_assistant_mask,
    validate_standardized_record,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument(
        "--train_file",
        type=Path,
        default=PROJECT_ROOT / "data" / "sft" / "train.jsonl",
    )
    parser.add_argument(
        "--val_file",
        type=Path,
        default=PROJECT_ROOT / "data" / "sft" / "val.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROJECT_ROOT / "adapters" / "sft_tiny_overfit",
    )
    parser.add_argument(
        "--initial_adapter",
        type=Path,
        help="Optionally continue training from an existing LoRA adapter.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_length", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument(
        "--save_steps",
        type=int,
        default=50,
        help="Save a resumable checkpoint every N optimizer steps; 0 disables.",
    )
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        help="Checkpoint root (default: checkpoints/<output directory name>).",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=Path,
        help="Resume adapter, optimizer, scheduler, RNG, and data position.",
    )
    parser.add_argument(
        "--tiny_samples",
        type=int,
        default=0,
        help="Deterministically train on only the first N records.",
    )
    parser.add_argument(
        "--local_files_only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


class TokenizedDataset(Dataset):
    def __init__(self, rows: list[dict[str, list[int]]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.rows[index]


@dataclass
class AssistantOnlyCollator:
    pad_token_id: int

    def __call__(
        self, features: list[dict[str, list[int]]]
    ) -> dict[str, torch.Tensor]:
        max_length = max(len(item["input_ids"]) for item in features)
        batch: dict[str, list[list[int]]] = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
        }
        for item in features:
            padding = max_length - len(item["input_ids"])
            batch["input_ids"].append(
                item["input_ids"] + [self.pad_token_id] * padding
            )
            batch["attention_mask"].append(
                item["attention_mask"] + [0] * padding
            )
            batch["labels"].append(item["labels"] + [-100] * padding)
        return {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in batch.items()
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_tiny_records(
    records: list[dict[str, Any]], count: int, seed: int
) -> list[dict[str, Any]]:
    """Select a deterministic 75/25 sufficient/insufficient tiny set."""
    if count > len(records):
        raise ValueError("--tiny_samples exceeds the training set size")
    sufficient = [
        row for row in records if row.get("evidence_status") == "sufficient"
    ]
    insufficient = [
        row for row in records if row.get("evidence_status") == "insufficient"
    ]
    if sufficient and insufficient:
        rng = random.Random(seed)
        rng.shuffle(sufficient)
        rng.shuffle(insufficient)
        insufficient_count = max(1, round(count * 0.25))
        sufficient_count = count - insufficient_count
        if sufficient_count > len(sufficient) or insufficient_count > len(insufficient):
            raise ValueError("Not enough rows for stratified tiny selection")
        selected = sufficient[:sufficient_count] + insufficient[:insufficient_count]
        rng.shuffle(selected)
        return selected
    return records[:count]


def verify_target_modules(model: torch.nn.Module) -> dict[str, int]:
    counts = {
        target: sum(
            1 for name, _ in model.named_modules()
            if name.endswith(f".{target}")
        )
        for target in TARGET_MODULES
    }
    missing = [name for name, count in counts.items() if count == 0]
    if missing:
        raise RuntimeError(f"LoRA target modules not found: {missing}")
    return counts


def parameter_report(model: torch.nn.Module) -> dict[str, float | int]:
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    invalid_trainable = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]
    if invalid_trainable:
        raise RuntimeError(
            "Non-LoRA parameters are trainable: "
            + ", ".join(invalid_trainable[:10])
        )
    if trainable == 0:
        raise RuntimeError("No trainable LoRA parameters were found.")
    return {
        "trainable_params": trainable,
        "all_params": total,
        "trainable_percentage": 100.0 * trainable / total,
    }


def move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def batch_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> float:
    model.eval()
    return float(model(**move_batch(batch, device)).loss.detach().cpu())


def linear_warmup_decay(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
):
    from torch.optim.lr_scheduler import LambdaLR

    def multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        remaining = max(total_steps - step, 0)
        decay_steps = max(total_steps - warmup_steps, 1)
        return remaining / decay_steps

    return LambdaLR(optimizer, multiplier)


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value.expanduser().resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def optimizer_to(
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def checkpoint_step(path: Path) -> int:
    match = __import__("re").search(r"(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def validate_checkpoint(path: Path) -> dict[str, Any]:
    required = (
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pt",
        "training_state.json",
    )
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise RuntimeError(f"Incomplete checkpoint {path}: missing {missing}")
    state = json.loads((path / "training_state.json").read_text(encoding="utf-8"))
    torch.load(path / "optimizer.pt", map_location="cpu", weights_only=False)
    torch.load(path / "scheduler.pt", map_location="cpu", weights_only=False)
    torch.load(path / "rng_state.pt", map_location="cpu", weights_only=False)
    return state


def prune_checkpoints(root: Path, limit: int) -> None:
    if limit <= 0:
        return
    checkpoints = sorted(
        (
            path for path in root.iterdir()
            if path.is_dir() and path.name.startswith("checkpoint-")
            and ".tmp-" not in path.name
            and "interrupted" not in path.name
        ),
        key=checkpoint_step,
    )
    for old in checkpoints[:-limit]:
        if old.resolve().parent != root.resolve():
            raise RuntimeError(f"Refusing to prune outside checkpoint root: {old}")
        shutil.rmtree(old)


def save_checkpoint(
    root: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    state: dict[str, Any],
    save_total_limit: int,
    name: str | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    checkpoint_name = name or f"checkpoint-{state['global_step']}"
    final_path = root / checkpoint_name
    if final_path.exists():
        validate_checkpoint(final_path)
        return final_path
    temporary = root / f".{checkpoint_name}.tmp-{uuid.uuid4().hex}"
    try:
        temporary.mkdir(parents=False, exist_ok=False)
        model.save_pretrained(temporary, safe_serialization=True)
        torch.save(optimizer.state_dict(), temporary / "optimizer.pt")
        torch.save(scheduler.state_dict(), temporary / "scheduler.pt")
        torch.save(capture_rng_state(), temporary / "rng_state.pt")
        (temporary / "training_state.json").write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_checkpoint(temporary)
        temporary.replace(final_path)
        validate_checkpoint(final_path)
        prune_checkpoints(root, save_total_limit)
        print(json.dumps({
            "checkpoint_saved": str(final_path),
            "global_step": state["global_step"],
        }))
        return final_path
    except BaseException:
        if temporary.exists() and temporary.resolve().parent == root.resolve():
            shutil.rmtree(temporary, ignore_errors=True)
        raise


def load_resume_state(
    checkpoint: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    checkpoint = checkpoint.expanduser().resolve()
    state = validate_checkpoint(checkpoint)
    saved = state["training_config"]
    required_matches = (
        "model_name",
        "train_file",
        "max_length",
        "batch_size",
        "gradient_accumulation_steps",
        "seed",
        "learning_rate",
        "warmup_ratio",
        "weight_decay",
        "epochs",
    )
    current = serializable_args(args)
    mismatches = {
        key: {"checkpoint": saved.get(key), "current": current.get(key)}
        for key in required_matches
        if str(saved.get(key)) != str(current.get(key))
    }
    if mismatches:
        raise ValueError(f"Resume configuration mismatch: {mismatches}")
    return (
        state,
        torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=False),
        torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=False),
        torch.load(checkpoint / "rng_state.pt", map_location="cpu", weights_only=False),
    )


def main() -> int:
    args = parse_args()
    if args.tiny_samples < 0:
        raise ValueError("--tiny_samples cannot be negative")
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("--epochs and --batch_size must be positive")
    if args.gradient_accumulation_steps <= 0 or args.max_length <= 0:
        raise ValueError(
            "--gradient_accumulation_steps and --max_length must be positive"
        )
    if args.save_steps < 0 or args.save_total_limit <= 0:
        raise ValueError("--save_steps must be non-negative and save_total_limit positive")
    if args.initial_adapter is not None and args.resume_from_checkpoint is not None:
        raise ValueError("Use either --initial_adapter or --resume_from_checkpoint, not both")
    checkpoint_root = (
        args.checkpoint_dir.expanduser().resolve()
        if args.checkpoint_dir is not None
        else PROJECT_ROOT / "checkpoints" / args.output_dir.name
    )
    set_seed(args.seed)

    resume_state = None
    resume_optimizer_state = None
    resume_scheduler_state = None
    resume_rng_state = None
    if args.resume_from_checkpoint is not None:
        (
            resume_state,
            resume_optimizer_state,
            resume_scheduler_state,
            resume_rng_state,
        ) = load_resume_state(args.resume_from_checkpoint, args)

    records = load_jsonl(args.train_file)
    if not records:
        raise ValueError("Training dataset is empty")
    for record in records:
        record.pop("_source_line", None)
        validate_standardized_record(record)
    if args.tiny_samples:
        records = select_tiny_records(records, args.tiny_samples, args.seed)

    validation_records = load_jsonl(args.val_file)
    if not validation_records:
        raise ValueError("Validation dataset is empty")
    for record in validation_records:
        record.pop("_source_line", None)
        validate_standardized_record(record)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_source(args.model_name, args.local_files_only),
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized = [
        tokenize_with_assistant_mask(tokenizer, record, args.max_length)
        for record in records
    ]
    first = tokenized[0]
    mask_report = {
        "sample_id": records[0].get("id"),
        "total_token_count": len(first["labels"]),
        "ignored_label_count": first["labels"].count(-100),
        "supervised_assistant_token_count": sum(
            label != -100 for label in first["labels"]
        ),
    }
    print("Mask check:", json.dumps(mask_report, ensure_ascii=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        resolve_model_source(args.model_name, args.local_files_only),
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=args.local_files_only,
    )
    model.name_or_path = args.model_name
    model.config._name_or_path = args.model_name
    target_counts = verify_target_modules(model)
    if args.resume_from_checkpoint is not None:
        initial_adapter = args.resume_from_checkpoint.expanduser().resolve()
        model = PeftModel.from_pretrained(
            model,
            str(initial_adapter),
            is_trainable=True,
        ).to(device)
    elif args.initial_adapter is not None:
        initial_adapter = args.initial_adapter.expanduser().resolve()
        if not initial_adapter.is_dir():
            raise FileNotFoundError(
                f"Initial adapter directory not found: {initial_adapter}"
            )
        model = PeftModel.from_pretrained(
            model,
            str(initial_adapter),
            is_trainable=True,
        ).to(device)
    else:
        initial_adapter = None
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=TARGET_MODULES,
                bias="none",
            ),
        ).to(device)
    model.config.use_cache = False
    params = parameter_report(model)
    print("Parameters:", json.dumps(params, ensure_ascii=False))

    collator = AssistantOnlyCollator(tokenizer.pad_token_id)
    dataset = TokenizedDataset(tokenized)
    batches_per_epoch = (len(dataset) + args.batch_size - 1) // args.batch_size
    reference_batch = collator([tokenized[0]])
    measured_initial_loss = batch_loss(model, reference_batch, device)
    initial_loss = (
        float(resume_state["initial_loss"])
        if resume_state is not None
        else measured_initial_loss
    )

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = (
        batches_per_epoch + args.gradient_accumulation_steps - 1
    ) // args.gradient_accumulation_steps
    total_steps = updates_per_epoch * args.epochs
    warmup_steps = round(total_steps * args.warmup_ratio)
    scheduler = linear_warmup_decay(optimizer, warmup_steps, total_steps)

    history: list[dict[str, float | int]] = (
        list(resume_state["history"]) if resume_state is not None else []
    )
    global_step = int(resume_state["global_step"]) if resume_state else 0
    start_epoch = int(resume_state.get("resume_epoch", 1)) if resume_state else 1
    resume_batch_index = (
        int(resume_state.get("resume_batch_index", 0)) if resume_state else 0
    )
    last_loss = float(resume_state.get("last_loss", initial_loss)) if resume_state else initial_loss
    best_loss = float(resume_state.get("best_loss", initial_loss)) if resume_state else initial_loss

    if resume_state is not None:
        if int(resume_state["max_steps"]) != total_steps:
            raise ValueError("Resume max_steps does not match the current run")
        optimizer.load_state_dict(resume_optimizer_state)
        optimizer_to(optimizer, device)
        scheduler.load_state_dict(resume_scheduler_state)
        restore_rng_state(resume_rng_state)
        print(json.dumps({
            "resumed_from": str(args.resume_from_checkpoint),
            "global_step": global_step,
            "resume_epoch": start_epoch,
            "resume_batch_index": resume_batch_index,
        }))

    def current_state(epoch: int, batch_index: int) -> dict[str, Any]:
        at_epoch_end = batch_index >= batches_per_epoch
        return {
            "epoch": epoch,
            "batch_index": batch_index,
            "resume_epoch": epoch + 1 if at_epoch_end else epoch,
            "resume_batch_index": 0 if at_epoch_end else batch_index,
            "global_step": global_step,
            "max_steps": total_steps,
            "initial_loss": initial_loss,
            "best_loss": best_loss,
            "last_loss": last_loss,
            "seed": args.seed,
            "history": history,
            "training_config": serializable_args(args),
            "dataset": {
                "train_file": str(args.train_file.resolve()),
                "validation_file": str(args.val_file.resolve()),
                "train_sample_count": len(records),
                "validation_sample_count": len(validation_records),
                "sample_ids": [record.get("id") for record in records],
            },
            "model": {
                "base_model": args.model_name,
                "lora_r": 8,
                "lora_alpha": 16,
                "lora_dropout": 0.05,
                "target_modules": TARGET_MODULES,
            },
        }

    optimizer.zero_grad(set_to_none=True)
    active_epoch = start_epoch
    active_batch_index = resume_batch_index
    last_safe_batch_index = resume_batch_index
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            active_epoch = epoch
            epoch_skip = resume_batch_index if epoch == start_epoch else 0
            last_safe_batch_index = epoch_skip
            generator = torch.Generator().manual_seed(args.seed + epoch - 1)
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=collator,
                generator=generator,
            )
            model.train()
            accumulation_count = 0
            accumulation_loss = 0.0
            for batch_index, batch in enumerate(loader, start=1):
                active_batch_index = batch_index
                if batch_index <= epoch_skip:
                    continue
                output = model(**move_batch(batch, device))
                loss = output.loss / args.gradient_accumulation_steps
                loss.backward()
                accumulation_loss += float(output.loss.detach().cpu())
                accumulation_count += 1
                should_step = (
                    accumulation_count == args.gradient_accumulation_steps
                    or batch_index == len(loader)
                )
                if should_step:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    last_loss = accumulation_loss / accumulation_count
                    best_loss = min(best_loss, last_loss)
                    entry = {
                        "epoch": epoch,
                        "step": global_step,
                        "loss": last_loss,
                        "learning_rate": scheduler.get_last_lr()[0],
                    }
                    history.append(entry)
                    print(json.dumps(entry))
                    last_safe_batch_index = batch_index
                    accumulation_count = 0
                    accumulation_loss = 0.0
                    if args.save_steps and global_step % args.save_steps == 0:
                        save_checkpoint(
                            checkpoint_root,
                            model,
                            optimizer,
                            scheduler,
                            current_state(epoch, batch_index),
                            args.save_total_limit,
                        )
            resume_batch_index = 0
            if not args.save_steps or global_step % args.save_steps:
                save_checkpoint(
                    checkpoint_root,
                    model,
                    optimizer,
                    scheduler,
                    current_state(epoch, batches_per_epoch),
                    args.save_total_limit,
                )
    except KeyboardInterrupt:
        interrupted_name = f"checkpoint-interrupted-{global_step}"
        saved = save_checkpoint(
            checkpoint_root,
            model,
            optimizer,
            scheduler,
            current_state(active_epoch, last_safe_batch_index),
            args.save_total_limit,
            name=interrupted_name,
        )
        print(f"Caught interrupt; emergency checkpoint saved: {saved}")
        return 130

    final_loss = batch_loss(model, reference_batch, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    report: dict[str, Any] = {
        "base_model": args.model_name,
        "initial_adapter": (
            str(initial_adapter) if initial_adapter is not None else None
        ),
        "device": str(device),
        "sample_count": len(records),
        "sample_ids": [record.get("id") for record in records],
        "evidence_status_counts": {
            status: sum(
                record.get("evidence_status") == status for record in records
            )
            for status in ("sufficient", "insufficient")
        },
        "validation_sample_count": len(validation_records),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "seed": args.seed,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "max_length": args.max_length,
        "train_file": str(args.train_file.resolve()),
        "validation_file": str(args.val_file.resolve()),
        "checkpoint_dir": str(checkpoint_root),
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "resumed_from_checkpoint": (
            str(args.resume_from_checkpoint.resolve())
            if args.resume_from_checkpoint is not None else None
        ),
        "lora": {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": TARGET_MODULES,
            "target_module_counts": target_counts,
        },
        "parameters": params,
        "mask_check": mask_report,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "history": history,
    }
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
