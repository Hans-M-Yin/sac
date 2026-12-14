"""Verify an existing training directory after training or transfer."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from prepare import LOSS_SCALE, check


def verify(root, tuner, expected_steps=None):
    from safetensors import safe_open
    data = root / "data"
    audit = json.loads((data / "audit.json").read_text())
    with (data / "train.jsonl").open("rb") as fh:
        check(hashlib.file_digest(fh, "sha256").hexdigest() == audit["sha256"], "training data changed")
    settings = json.loads((root / "model/args.json").read_text())
    check(settings["tuner_type"] == tuner and settings["loss_scale"] == LOSS_SCALE,
          "unexpected trainer configuration")
    states = list((root / "model").glob("checkpoint-*/trainer_state.json"))
    check(states, "missing trainer state")
    state_path = max(states, key=lambda p: int(p.parent.name.split("-")[-1]))
    state = json.loads(state_path.read_text())
    steps = state["global_step"]
    check(steps > 0 and steps == (expected_steps or state["max_steps"]), "incomplete training")
    history = [r for r in state["log_history"] if "loss" in r and "grad_norm" in r]
    check(history and all(math.isfinite(float(r[k])) for r in history for k in ("loss", "grad_norm"))
          and any(float(r["loss"]) > 0 and float(r["grad_norm"]) > 0 for r in history),
          "no finite gradient update")
    checkpoint = state_path.parent
    pattern = "adapter_model*.safetensors" if tuner == "lora" else "model*.safetensors"
    weights = list(checkpoint.glob(pattern))
    check(weights and all(p.stat().st_size for p in weights), "missing weights")
    if tuner == "lora":
        import torch
        check((checkpoint / "adapter_config.json").is_file(), "missing adapter configuration")
        changed = False
        for path in weights:
            with safe_open(path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    t = f.get_tensor(key)
                    check(torch.isfinite(t).all().item(), "non-finite adapter")
                    if "lora_B" in key and torch.count_nonzero(t).item():
                        changed = True
        check(changed, "LoRA B weights still at zero initialization")
    else:
        for path in weights:
            with safe_open(path, framework="pt", device="cpu") as f:
                check(f.keys(), "empty model shard")
    result = dict(tuner=tuner, sha256=audit["sha256"], checkpoint=str(checkpoint.relative_to(root)), steps=steps,
                  last_loss=history[-1]["loss"], last_grad_norm=history[-1]["grad_norm"],
                  weight_bytes=sum(p.stat().st_size for p in weights))
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tuner", choices=("lora", "full"), default="lora")
    parser.add_argument("--steps", type=int)
    opts = parser.parse_args()
    verify(opts.root, opts.tuner, opts.steps)
