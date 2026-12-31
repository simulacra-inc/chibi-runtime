"""Runs the three models of the pinned MaAI package on the CPU in float32 and saves what check-maai compares the runtime with.

    uv run python dump.py <checkpoint folder> <out dir> <user.wav> <system.wav> [--seconds N]

The two WAVE files are what each side of one conversation said, mono at 16 kHz. They go to <out dir>/spoken/ as they are and
to <out dir>/muted/ with stretches of digital silence, which the runtime takes a shorter way through: the user's from an
eighth of the recording to three eighths, and the system's from a quarter to five eighths. The stages are what MaAI's
process_batch, the whole-recording form of its stream, computes on the way:

  user, system          the samples, [N]
  states.user, states.system
                        the encoder's LSTM, 100 frames a second but for the last one, which the runtime gives a step later
  <model>.input         what the model's transformer reads, [T, 2 speakers, 256], the one who listens first in bc_type and nod
  <model>.each, <model>.both
                        what it gives for each speaker, [T, 2, 256], and for both together, [T, 256]
  frames                the runtime's Frame, [T, 22]

<out dir>/audio.bin and frames.bin are what tools/bench/maai.html reads: the samples of the user and then of the system as
16-bit integers, and `frames` of the recording as it is.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from chibi_reference import dump
from source import Checkpoints

STEP = 1280
# Frame's fields in their order, as MaAI names them.
FRAME = [("vap", "p_now"), ("vap", "p_future"), ("vap", "p_eot"), ("vap", "p_int"), ("vap", "vad"), ("bc_type", "p_bc"),
         ("bc_type", "p_bc_type"), ("nod", "p_nod_short"), ("nod", "p_nod_long"), ("nod", "p_nod_long_p")]


def read_wave(path, samples):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != 16000 or wave.shape[1] != 1:
        raise ValueError(f"{path} is not mono at 16000 Hz")
    return wave[:samples, 0]


def stages(models, user, system):
    out, given = {"user": user, "system": system}, {}
    for name, m in models.items():
        seen = {"states": [], "input": [], "both": [], "each": []}
        lstm = m.cores["cpc12"].enc.encoder.gAR.baseNet
        hook = lstm.register_forward_hook(lambda _m, _x, y: seen["states"].append(y[0]))
        encode, trunk = m.encode_batch, m._trunk

        def encoded(waves):
            seen["input"].append(encode(waves))
            return seen["input"][-1]

        def run(x1, x2, cache):
            y, cache = trunk(x1, x2, cache)
            seen["both"].append(y["x"][0])
            seen["each"].append(torch.stack([y["x1"][0], y["x2"][0]], 1))
            return y, cache

        m.encode_batch, m._trunk = encoded, run
        given[name] = m.process_batch(torch.from_numpy(user)[None], torch.from_numpy(system)[None])
        hook.remove()
        del m.encode_batch, m._trunk
        if name == "vap":
            states = torch.cat(seen["states"], 1)[:, :-1].numpy()
            out["states.user"], out["states.system"] = states
        out[f"{name}.input"] = seen["input"][0].transpose(0, 1).numpy()
        out[f"{name}.both"], out[f"{name}.each"] = torch.cat(seen["both"]).numpy(), torch.cat(seen["each"]).numpy()
    steps = len(user) // STEP
    out["frames"] = np.concatenate([given[model][name][0].numpy().reshape(steps, -1) for model, name in FRAME], 1)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out", type=Path)
    p.add_argument("user", type=Path)
    p.add_argument("system", type=Path)
    p.add_argument("--seconds", type=float)
    a = p.parse_args(argv)
    found = Checkpoints(a.checkpoint, pinned_only=True)
    torch.set_grad_enabled(False)
    models = found.load()
    user, system = (read_wave(path, a.seconds and int(a.seconds * 16000)) for path in (a.user, a.system))
    n = min(len(user), len(system)) // STEP * STEP
    user, system = user[:n].copy(), system[:n].copy()
    spoken = stages(models, user, system)
    dump.write(a.out / "spoken", found.sha256, spoken, {"user": a.user.name, "system": a.system.name})
    np.concatenate([np.round(w * 32768).astype("<i2") for w in (user, system)]).tofile(a.out / "audio.bin")
    spoken["frames"].astype("<f4").tofile(a.out / "frames.bin")
    # Neither end of a silence falls on a step's.
    user[n // 8 + 100:3 * n // 8 + 700] = 0
    system[n // 4 + 300:5 * n // 8 + 900] = 0
    dump.write(a.out / "muted", found.sha256, stages(models, user, system), {"user": a.user.name, "system": a.system.name})
    print(f"{a.out}: {n // STEP} steps, {n / 16000:.1f} s, spoken and muted")


if __name__ == "__main__":
    main()
