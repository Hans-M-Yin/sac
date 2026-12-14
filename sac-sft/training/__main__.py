"""Prepare and train text-only SaC trajectories with ms-swift on local Qwen3.5 models."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from prepare import LOSS_SCALE, check, prepare
from verify import verify


def command(args, data):
    lr = args.lr if args.lr else (6e-5 if args.tuner == "lora" else 1e-5)
    # Run the CLI from the same Python environment used in the preflight.
    cmd = [sys.executable, "-m", "swift.cli.sft",
           "--model", args.model, "--dataset", data, "--output_dir", args.out / "model",
           "--add_version", "false", "--tuner_type", args.tuner, "--torch_dtype", "bfloat16",
           "--bf16", "true", "--max_length", args.max_length, "--truncation_strategy", "delete",
           "--strict", "true", "--split_dataset_ratio", 0, "--seed", args.seed,
           "--data_seed", args.seed, "--gradient_checkpointing", "true",
           "--per_device_train_batch_size", 1, "--gradient_accumulation_steps", args.accumulate,
           "--num_train_epochs", args.epochs, "--learning_rate", lr, "--warmup_ratio", 0.03,
           "--lr_scheduler_type", "cosine", "--logging_steps", 1, "--dataloader_num_workers", 0,
           "--dataset_num_proc", 1, "--save_strategy", "epoch", "--save_total_limit", 1,
           "--save_only_model", "true", "--report_to", "none", "--attn_impl", "sdpa",
           "--loss_scale", LOSS_SCALE, "--enable_thinking", "false", "--use_hf", "true",
           "--freeze_vit", "true", "--freeze_aligner", "true"]
    if args.tuner == "lora":
        cmd.extend(["--lora_rank", args.rank, "--lora_alpha", args.rank * 2,
                    "--target_modules", "all-linear"])
    else:
        cmd.extend(["--freeze_llm", "false"])
    if args.steps:
        # Zero warmup ensures even a one-step smoke run changes adapter weights.
        cmd[cmd.index("--warmup_ratio") + 1] = 0
        cmd.extend(["--max_steps", args.steps])
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) > 1:
        cmd[2:2] = ["torch.distributed.run", "--standalone", "--nproc_per_node", len(devices), "-m"]
    return list(map(str, cmd))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--real", action="append", type=Path, default=[])
    p.add_argument("--simulated", action="append", type=Path, default=[])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--tuner", choices=("lora", "full"), default="lora")
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--steps", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=4129)
    args = p.parse_args()
    check(args.real or args.simulated, "specify --real and/or --simulated")
    check(min(args.max_length, args.accumulate, args.epochs, args.rank) > 0
          and (args.steps is None or args.steps > 0)
          and (args.lr is None or math.isfinite(args.lr) and args.lr > 0), "invalid hyperparameters")
    args.model = args.model.resolve(strict=True)
    args.out = args.out.resolve()
    os.umask(0o077)
    if not args.prepare_only:
        check(os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() not in ("", "-1"),
              "explicitly select training GPU(s) via CUDA_VISIBLE_DEVICES")
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    data = prepare(args)
    if args.prepare_only:
        return
    cmd = command(args, data)
    (args.out / "command.json").write_text(json.dumps(cmd, ensure_ascii=False, indent=2) + "\n")
    with (args.out / "train.log").open("w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    check(rc == 0, f"ms-swift exited with {rc}, inspect {args.out}/train.log")
    metrics = verify(args.out, args.tuner, args.steps)
    (args.out / "success.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
