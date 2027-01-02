"""The transducer loss of the pinned chibi-asr-v2 with a LoRA beside its matrices, and the gradients of the LoRA's
matrices, which check-asr-v2-tune compares chibi-asr-v2-tune's trainer with.

    uv run python gradients.py <checkpoint folder> <lora.safetensors> <out dir> <audio.wav>...

Each WAVE file, 16-bit mono at 16 kHz, is heard whole and as a stream, the encoder's output computed as recognition
computes it, with the labels that greedy search gives it without the LoRA; one with none is left out. The loss is the
negative log-likelihood over the whole lattice, and the gradients are those of the loss per label.
<out dir>/<file>-<full|stream>/ holds samples.npy, labels.npy, loss.npy and, for each matrix M of the LoRA,
M.lora_down.npy and M.lora_up.npy, and encoded.npy, the encoder's output; <out dir>/lora.safetensors is the LoRA they were computed with.

<out dir>/audio.bin, gradients.bin and tune.json are what tools/bench/asr-v2-tune.html reads: the samples of every
utterance as 16-bit integers, the gradients as float32, and for each utterance and mode its text, loss and where its
samples and each matrix's gradient lie in them.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load as read_tensors
from torch import nn

from chibi_asr_v2 import load
from chibi_asr_v2.search import history
from dump import read_wave
from lora import identity


class Lowered(nn.Module):
    """A linear layer with a LoRA's two matrices beside it: y = W x + b + scale · up (down x)."""

    def __init__(self, base, down, up, scale):
        super().__init__()
        self.base, self.scale = base, scale
        self.lora_down, self.lora_up = nn.Parameter(torch.from_numpy(down)), nn.Parameter(torch.from_numpy(up))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_down.T * self.scale) @ self.lora_up.T


def put(model, lora_bytes, version, sha):
    """Puts the LoRA's matrices beside the model's -> {matrix: its Lowered}."""
    about = json.loads(lora_bytes[8:8 + int.from_bytes(lora_bytes[:8], "little")])["__metadata__"]
    if (about["model"], about["base_version"], about["base_checkpoint"]) != ("chibi-asr-v2", version, sha):
        raise ValueError(f"the LoRA was trained on {about['base_version']} ({about['base_checkpoint'][:12]}), not {version} ({sha[:12]})")
    tensors, lowered = read_tensors(lora_bytes), {}
    for key in sorted(k for k in tensors if k.endswith(".lora_down")):
        matrix = key.removesuffix(".lora_down")
        parent, _, leaf = matrix.rpartition(".")
        base = model.get_submodule(matrix)
        if not isinstance(base, nn.Linear):
            raise ValueError(f"{matrix} is not a linear layer")
        down, up = (tensors[f"{matrix}.{p}"].astype(np.float32) for p in ("lora_down", "lora_up"))
        lowered[matrix] = Lowered(base, down, up, float(about["scale"]))
        setattr(model.get_submodule(parent), leaf, lowered[matrix])
    return lowered


def transducer_loss(logits, labels):
    """logits [T, U + 1, V] and labels [U] -> -log P(labels), summed over every path of the lattice in float64."""
    logp = logits.double().log_softmax(-1)
    frames, width = logp.shape[:2]
    blank = logp[..., 0]
    emit = logp[:, :width - 1].gather(2, labels.view(1, -1, 1).expand(frames, -1, 1))[..., 0]
    # Along a frame, alpha[u] = log Σ_k≤u exp(entered[k] + emit[k:u]), entered[k] coming from the frame before by a blank.
    entered = torch.full((width,), float("-inf"), dtype=torch.float64)
    entered[0] = 0.0
    for t in range(frames):
        if t > 0:
            entered = alpha + blank[t - 1]
        written = torch.cat([entered.new_zeros(1), emit[t].cumsum(0)])
        alpha = written + torch.logcumsumexp(entered - written, 0)
    return -(alpha[-1] + blank[-1, -1])


def encoded(rec, samples, mode):
    tail = samples.new_zeros(rec.config.decoding.tail * rec.config.audio.hop)
    if mode == "full":
        return rec.encode(rec.log_mel(torch.cat([samples, tail]))).out
    return torch.cat([c.out for c in rec.chunks(rec.log_mel(samples))])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("lora", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("audio", nargs="+", type=Path)
    a = p.parse_args(argv)
    rec = load(a.checkpoint)
    with torch.no_grad():
        clips = [(path, read_wave(path, rec.config.audio.sample_rate)) for path in a.audio]
        clips = [(path, samples, labels) for path, samples in clips if (labels := rec.recognize(samples, beam=1).tokens)]
    # The searches read the output layer's weight themselves, so recognition runs before the LoRA is put beside it.
    lowered = put(rec.model, a.lora.read_bytes(), *identity(a.checkpoint))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "lora.safetensors").write_bytes(a.lora.read_bytes())
    context = rec.config.network.predictor_context
    audio, gradients, cases = [], [], []
    for path, samples, labels in clips:
        if any(rec.config.tokens[i].startswith("<") for i in labels):
            raise ValueError(f"{path.name}'s labels have a token that writes no text, where the trainer takes a text")
        audio.append((samples * 32768).round().astype("<i2"))
        for mode in ("full", "stream"):
            for m in lowered.values():
                m.lora_down.grad = m.lora_up.grad = None
            out = encoded(rec, torch.from_numpy(samples), mode)
            joiner = rec.model.joiner
            predicted = rec.model.decoder(torch.tensor([history(labels[:u], context) for u in range(len(labels) + 1)]))
            logits = joiner(joiner.encoder_proj(out)[:, None], joiner.decoder_proj(predicted)[None])
            loss = transducer_loss(logits, torch.tensor(labels))
            (loss / len(labels)).backward()
            folder = a.out / f"{path.stem}-{mode}"
            folder.mkdir(exist_ok=True)
            np.save(folder / "samples.npy", samples)
            np.save(folder / "labels.npy", np.array(labels, np.int32))
            np.save(folder / "loss.npy", np.array([loss.item()]))
            np.save(folder / "encoded.npy", out.detach().numpy())
            case = {"name": folder.name, "mode": mode, "text": "".join(rec.config.tokens[i] for i in labels), "loss": loss.item(),
                    "samples": [sum(map(len, audio[:-1])), len(samples)], "gradients": {}}
            for matrix, m in lowered.items():
                for part, grad in (("lora_down", m.lora_down.grad), ("lora_up", m.lora_up.grad)):
                    np.save(folder / f"{matrix}.{part}.npy", grad.numpy())
                    case["gradients"][f"{matrix}.{part}"] = [sum(map(len, gradients)), grad.numel()]
                    gradients.append(grad.numpy().astype("<f4").ravel())
            cases.append(case)
            print(folder.name, f"{len(samples) / 16000:.1f} s", len(labels), "labels, loss", f"{loss.item():.4f}", flush=True)
    np.concatenate(audio).tofile(a.out / "audio.bin")
    np.concatenate(gradients).tofile(a.out / "gradients.bin")
    (a.out / "tune.json").write_text(json.dumps({"cases": cases}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
