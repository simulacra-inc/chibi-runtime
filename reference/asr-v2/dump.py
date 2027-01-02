"""Runs the pinned chibi-asr-v2 package on the CPU in float32 and saves what check-asr-v2 compares the runtime with.

    uv run python dump.py <checkpoint folder> <out dir> <words.txt> <audio.wav>... [--lora <file>]

Each WAVE file, 16-bit mono at 16 kHz, goes to <out dir>/<file name without .wav>/. The stages are the Recognizer's own
methods on the input its recognize and its stream give them:

  audio                 the samples as read, in -1..1, [N]
  features              the normalised log-mel of the audio with decoding.tail frames of zeros after it, [frames, n_mels]
  embed, stack0..., encoded
                        the convolutions' output, each stack's and the encoder's with full context, [T, d]
  stream_embed, stream_stack0..., stream_encoded
                        the same of the streaming encoder, its chunks one after another
  predicted             the predictor's output before each token of the full context's greedy search, [N, d]
  joined                the joiner's logits for the first JOINED encoder frames, frame t with row t % N of `predicted`

meta.json holds `words` (the lines of words.txt) and `results`, one for each mode ("full", "stream"), beam width and
with and without the words: its settings, tokens, text, the text without fillers and, streaming, `partial` and
`partial_without_fillers`, the text after each chunk that the samples completed. Greedy search takes no words, so with
them width 1 is a beam of one.

With --lora the LoRA file's sum, as lora.py adds it, is in the weights, and the file is copied to <out dir>/lora.safetensors,
which check-asr-v2 adds into the model file as the runtime does; each meta.json says whether it had one.

<out dir>/audio.bin and audio.json are what tools/bench/asr-v2.html reads: the samples of all the files as 16-bit
integers, and `off`, where each file starts and the last ends, `words` and each file's `results`.
"""
import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch

from chibi_asr_v2 import load
from chibi_asr_v2.search import history
from chibi_reference import checkpoint, dump
from lora import add, identity
from pins import CHECKPOINTS

JOINED = 32
BLOCK = 1600                 # samples given to a stream at a time
WORD_SCORE = 1.5             # where config.json has none, for width 1


def read_wave(path, sample_rate):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, sample_rate):
            raise ValueError(f"{path} is not 16-bit mono at {sample_rate} Hz")
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768


def stages(rec, samples):
    tail = np.zeros(rec.config.decoding.tail * rec.config.audio.hop, np.float32)
    feats = rec.log_mel(np.concatenate([samples, tail]))
    full = rec.encode(feats)
    heard = rec.log_mel(samples) if rec.model.frontend.frames_of(len(samples)) else rec.silence[:0]
    chunks = rec.chunks(heard)
    out = {"features": feats, "embed": full.embed, "encoded": full.out,
           "stream_embed": torch.cat([c.embed for c in chunks]), "stream_encoded": torch.cat([c.out for c in chunks])}
    for i, stack in enumerate(full.stacks):
        out[f"stack{i}"] = stack
        out[f"stream_stack{i}"] = torch.cat([c.stacks[i] for c in chunks])
    tokens = rec.recognize(samples, beam=1).tokens
    context = rec.config.network.predictor_context
    out["predicted"] = rec.predict([history(tokens[:n], context) for n in range(len(tokens) + 1)])
    frames = full.out[:JOINED]
    out["joined"] = rec.join(frames, out["predicted"][torch.arange(len(frames)) % len(out["predicted"])])
    return out


def results(rec, samples, words):
    for mode in ("full", "stream"):
        for chosen in rec.config.decoding.searches:
            for given in ([], words):
                score = WORD_SCORE if chosen.word_score is None else chosen.word_score
                options = {"beam": chosen.beam, "words": given, "word_score": score if given else None}
                result = {"mode": mode, "beam": chosen.beam, "words": bool(given), "word_score": options["word_score"]}
                if mode == "full":
                    tokens = rec.recognize(samples, **options).tokens
                else:
                    for name, fillers in (("partial", True), ("partial_without_fillers", False)):
                        stream = rec.stream(fillers=fillers, **options)
                        blocks = (samples[i:i + BLOCK] for i in range(0, len(samples), BLOCK))
                        result[name] = [text for block in blocks for text in stream.accept(block)]
                        stream.finish()
                    tokens = stream.tokens
                yield {**result, "tokens": tokens, "text": rec.text(tokens, fillers=True),
                       "without_fillers": rec.text(tokens, fillers=False)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out", type=Path)
    p.add_argument("words", type=Path)
    p.add_argument("audio", nargs="+", type=Path)
    p.add_argument("--lora", type=Path)
    a = p.parse_args(argv)
    _, sha = checkpoint.pinned(a.checkpoint, CHECKPOINTS)
    torch.set_grad_enabled(False)
    rec = load(a.checkpoint)
    copy = a.out / "lora.safetensors"
    copy.unlink(missing_ok=True)
    if a.lora:
        add(rec.model, a.lora.read_bytes(), *identity(a.checkpoint))
        a.out.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(a.lora.read_bytes())
    words = [line.strip() for line in a.words.read_text(encoding="utf-8").splitlines() if line.strip()]
    clips, every = [], []
    for path in a.audio:
        samples = read_wave(path, rec.config.audio.sample_rate)
        arrays = {"audio": samples, **{k: v.numpy() for k, v in stages(rec, samples).items()}}
        found = list(results(rec, samples, words))
        dump.write(a.out / path.stem, sha, arrays, {"lora": bool(a.lora), "words": words, "results": found})
        clips.append((samples * 32768).astype("<i2"))
        every.append(found)
        print(path.stem, f"{len(samples) / rec.config.audio.sample_rate:.1f} s", found[-1]["text"], flush=True)
    np.concatenate(clips).tofile(a.out / "audio.bin")
    bench = {"off": [0, *np.cumsum([len(c) for c in clips]).tolist()], "words": words, "results": every}
    (a.out / "audio.json").write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
