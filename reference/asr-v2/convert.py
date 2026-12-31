"""A chibi-asr-v2 checkpoint -> one GGUF file of layout 2.

    uv run python convert.py <checkpoint folder> <out.gguf> [--weights f32|f16|q8|q4] [--pinned]

A checkpoint that pins.py names has its files checked against it; any other, such as a fine-tuned one, is converted
as its config.json describes it, which the pinned reference package must read. --pinned refuses those, as
tools/catalog.mjs stage does for the files of a release.

Every constant of config.json becomes a typed key under `chibi-asr-v2.`, named by its path in config.json. A field of
the lists network.stacks and decoding.searches becomes an array with a value for each entry, feedforward's three sizes
one stack after another, and a word_score of null NaN. Every tensor keeps its checkpoint name. Matrices keep [outputs,
inputs]; the inputs of encoder_embed's convolutions over all channels and of encoder_embed.out are put in the order the
runtime builds its patches, (time, band, channel) and (band, channel). Matrices whose inputs are a multiple of 32 are
stored as --weights says; the depthwise and the predictor's convolutions and every other tensor stay float32.
"""
import argparse
import math

from chibi_asr_v2 import config as C
from chibi_reference import checkpoint, identity
from chibi_reference.gguf import Writer
from chibi_reference.quant import BLOCK
from pins import CHECKPOINTS

ARCH = "chibi-asr-v2"
# Each config.json constant with its GGUF type: f64 where the runtime computes in double precision.
KEYS = {
    "audio": {"sample_rate": "u32", "n_fft": "u32", "hop": "u32", "window": "u32", "n_mels": "u32", "f_min": "f64",
              "f_max": "f64", "log_floor": "f64"},
    "network": {"embed_channels": "[u32]", "convnext_hidden": "u32", "convnext_kernel": "u32", "query_head_dim": "u32",
                "value_head_dim": "u32", "pos_head_dim": "u32", "pos_dim": "u32", "output_downsample": "u32",
                "predictor_dim": "u32", "predictor_context": "u32", "predictor_group": "u32", "joiner_dim": "u32"},
    "network.swoosh_l": {"shift": "f32", "slope": "f32", "offset": "f32"},
    "network.swoosh_r": {"shift": "f32", "slope": "f32", "offset": "f32"},
    "stream": {"chunk": "u32", "left": "u32"},
    "decoding": {"tail": "u32", "padding": "u32", "beam": "u32", "write_fillers": "bool"},
}
STACK = ("dim", "downsample", "layers", "heads", "nonlin_attention", "kernel")


def at(config, path):
    for name in path.split("."):
        config = config[name]
    return config


def keys(config):
    """Every key after the identity: (name, type, value)."""
    for section, fields in KEYS.items():
        for field, kind in fields.items():
            yield f"{section}.{field}", kind, at(config, section)[field]
    stacks, searches = config["network"]["stacks"], config["decoding"]["searches"]
    for field in STACK:
        yield f"network.stacks.{field}", "[u32]", [s[field] for s in stacks]
    yield "network.stacks.feedforward", "[u32]", [size for s in stacks for size in s["feedforward"]]
    yield "decoding.searches.beam", "[u32]", [s["beam"] for s in searches]
    for mode in ("stream", "full"):
        yield f"decoding.searches.blank_penalty.{mode}", "[f32]", [s["blank_penalty"][mode] for s in searches]
    yield "decoding.searches.word_score", "[f64]", [math.nan if s["word_score"] is None else s["word_score"] for s in searches]
    yield "fillers", "[str]", config["fillers"]
    yield "filler_before", "str", config["filler_before"]
    yield "tokens", "[str]", config["tokens"]


def stored(name, array, channels):
    """The tensor as layout 2 stores it. `channels` are those of encoder_embed.out's input."""
    if name.startswith("encoder_embed.conv.") and array.ndim == 4:      # [out, in, 3, 3] -> [out, (time, band, in)]
        return array.transpose(0, 2, 3, 1).reshape(len(array), -1)
    if name == "encoder_embed.convnext.depthwise_conv.weight":          # [channels, 1, 7, 7] -> [channels, taps]
        return array.reshape(len(array), -1)
    if name.startswith("encoder_embed.convnext.pointwise_conv") and array.ndim == 4:
        return array[:, :, 0, 0]
    if name == "encoder_embed.out.weight":                              # [d, (channel, band)] -> [d, (band, channel)]
        return array.reshape(len(array), channels, -1).transpose(0, 2, 1).reshape(len(array), -1)
    if name.endswith(("causal_conv.weight", "chunkwise_conv.weight")):  # [channels, 1, taps] -> [channels, taps]
        return array[:, 0]
    return array


def is_matrix(name, array):
    depthwise = "depthwise_conv" in name
    return array.ndim == 2 and not depthwise and array.shape[-1] % BLOCK == 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--weights", choices=["f32", "f16", "q8", "q4"], default="q8")
    p.add_argument("--pinned", action="store_true", help="refuse a checkpoint pins.py does not name")
    a = p.parse_args(argv)
    name, sha, pins = checkpoint.identify(a.checkpoint, CHECKPOINTS, pinned_only=a.pinned)
    config, tensors = checkpoint.load(a.checkpoint, pins)
    C.from_dict(config)                                                 # refuses a config.json it does not read
    w = Writer()
    identity.write(w, ARCH, config, sha, a.weights)
    for key, kind, value in keys(config):
        w.key(f"{ARCH}.{key}", kind, value)
    for tensor, array in tensors.items():
        array = stored(tensor, array, config["network"]["embed_channels"][-1])
        w.tensor(tensor, array, a.weights if is_matrix(tensor, array) else "f32")
    w.write(a.out)
    print(f"{a.out}: {name or config['name'] + ', not pinned'}, {len(tensors)} tensors, {a.weights}")


if __name__ == "__main__":
    main()
