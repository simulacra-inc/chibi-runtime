"""A LoRA of chibi-asr-v2 as crates/asr-v2/src/lora.rs reads it, and its sum with the weights, which dump.py --lora uses.

    uv run python lora.py <checkpoint folder> <out.safetensors> [--seed S]

writes a LoRA of random values on the matrices the trainer lowers, the in_proj and out_proj of stacks 3 to 5 and the
joiner's three, at rank 8 and scale 1, with each matrix's change a twentieth of its root mean square, so that the check
sees outputs change.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load, save

from chibi_reference import checkpoint
from pins import CHECKPOINTS

RANK = 8
FROM = 3
CHANGE = 0.05
JOINER = ("joiner.encoder_proj", "joiner.decoder_proj", "joiner.output_linear")


def lowered(name):
    parts = name.split(".")
    in_stack = parts[:2] == ["encoder", "encoders"] and int(parts[2]) >= FROM and name.endswith((".in_proj", ".out_proj"))
    return in_stack or name in JOINER


def identity(folder):
    _, sha = checkpoint.pinned(folder, CHECKPOINTS)
    return json.loads((Path(folder) / "config.json").read_text())["version"], sha


def add(model, lora_bytes, version, sha):
    """Adds the LoRA file's scale x up x down into `model`'s matrices, in float32, as the runtime does into a float32 file."""
    about = json.loads(lora_bytes[8:8 + int.from_bytes(lora_bytes[:8], "little")])["__metadata__"]
    if (about["model"], about["base_version"], about["base_checkpoint"]) != ("chibi-asr-v2", version, sha):
        raise ValueError(f"the LoRA was trained on {about['base_version']} ({about['base_checkpoint'][:12]}), not {version} ({sha[:12]})")
    tensors, scale = load(lora_bytes), float(about["scale"])
    params = dict(model.named_parameters())
    for key in sorted(tensors):
        if not key.endswith(".lora_down"):
            continue
        matrix = key.removesuffix(".lora_down")
        weight = params[f"{matrix}.weight"]
        down, up = (torch.from_numpy(tensors[f"{matrix}.{p}"].astype(np.float32)) for p in ("lora_down", "lora_up"))
        # convert.py stores these in another order, which a LoRA of the file's matrices follows and this sum would not.
        if matrix.startswith("encoder_embed.") or weight.shape != (up.shape[0], down.shape[1]):
            raise ValueError(f"{matrix} is not a matrix stored as the checkpoint has it, {up.shape[0]} x {down.shape[1]}")
        with torch.no_grad():
            weight += scale * up @ down


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    version, sha = identity(a.checkpoint)
    weights = load((Path(a.checkpoint) / "model.safetensors").read_bytes())
    rng = np.random.default_rng(a.seed)
    tensors = {}
    for name in sorted(n.removesuffix(".weight") for n in weights if lowered(n.removesuffix(".weight"))):
        w = weights[f"{name}.weight"]
        down = rng.uniform(-1, 1, (RANK, w.shape[1])) / np.sqrt(w.shape[1])
        up = rng.standard_normal((w.shape[0], RANK))
        up *= CHANGE * np.sqrt(np.mean(w.astype(np.float64) ** 2) / np.mean((up @ down) ** 2))
        tensors[f"{name}.lora_down"], tensors[f"{name}.lora_up"] = down.astype(np.float16), up.astype(np.float16)
    about = {"model": "chibi-asr-v2", "base_version": version, "base_checkpoint": sha, "scale": "1",
             "words": json.dumps([{"written": "逆瀬川", "readings": ["サカセガワ"]}], ensure_ascii=False)}
    a.out.write_bytes(save(tensors, metadata=about))
    print(f"{a.out}: {len(tensors) // 2} matrices, {sum(t.size for t in tensors.values())} values")


if __name__ == "__main__":
    main()
