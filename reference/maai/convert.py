"""MaAI's v3 small models for turns, backchannels and nods, with the encoder they share -> one GGUF file of layout 2.

    uv run python fetch.py out/checkpoints
    uv run python convert.py out/checkpoints <out.gguf> [--weights f32|f16|q8] [--pinned]

The folder holds one checkpoint of each `format`, maai_v3, maai_v3_bc_type and maai_v3_nod, whatever its file's name, and
the encoder's. --pinned refuses any but those pins.py names, as tools/catalog.mjs stage does for the files of a release.

Every tensor the runtime computes with keeps its checkpoint name after its model's: vap., bc_type., nod. or cpc. UNUSED
names the outputs that are left out; the ALiBi slopes and the weight of an encoder's one layer are checked and left out too.
A convolution's kernel [out, in, taps] is stored as [out, (tap, in)], the order of the frames it reads. Matrices whose
inputs are a multiple of 32 are stored as --weights says, except that q8 keeps the encoder's in float16. Over 266 s of
conversation (2027-01-01), with the encoder in int8 too, each output was on average 4 to 12 times as far from the float32
model's, and the backchannel at most 0.095 away instead of 0.007; any one part of the encoder in int8 already moved some
output by 0.03 to 0.11. int4 is not offered: with the encoder in float16 it still moved outputs by up to 0.25.
"""
import argparse
import json
from importlib.metadata import distribution

from chibi_reference import identity
from chibi_reference.gguf import Writer
from chibi_reference.quant import BLOCK
from pins import CHECKPOINTS
from source import Checkpoints

ARCH = "maai"
KEYS = ("dim", "heads", "ch_layers", "cross_layers", "dff_k", "window")
# What the runtime has built in: the one encoder, the norm on what a cross-attention reads, and the spans of the next 2.4 s
# whose activity vap_head tells, of which Frame's documentation gives the bounds.
FIXED = {"encoders": ["cpc12"], "cross_norm": True, "vap_bins": [0.24, 0.48, 0.72, 0.96]}
UNUSED = {
    "vap": (),
    # Turn-taking as before the backchannels were trained, a backchannel heard now, and its 48 values.
    "bc_type": ("va_classifier.", "vap_head.", "bc_detect_head.", "bc_emb_head."),
    "nod": ("va_classifier.", "vap_head.", "bc_head."),
}


def tensors(found):
    """Every tensor of the file: (name, array)."""
    for name, w in found.cpc.items():
        yield f"cpc.{name}", stored(name, w)
    for model, checkpoint in found.models.items():
        heads = checkpoint["config"]["heads"]
        for name, w in checkpoint["state_dict"].items():
            if name.endswith((".mha.m", ".mha_cross.m")):
                if w.tolist() != [2.0 ** (-8 * (h + 1) / heads) for h in range(heads)]:
                    raise ValueError(f"{model}: {name} is {w.tolist()}, not ALiBi's slopes for {heads} heads")
            elif name == "layer_logits.cpc12":
                if w.numel() != 1:
                    raise ValueError(f"{model}: the encoder gives {w.numel()} layers, not one")
            elif not name.startswith(UNUSED[model]):
                yield f"{model}.{name}", stored(name, w)


def stored(name, w):
    if w.ndim == 3 and "Norm" in name:              # [1, channels, 1]
        w = w[0, :, 0]
    elif w.ndim == 3:                               # [out, in, taps] -> [out, (tap, in)]
        w = w.permute(0, 2, 1).reshape(len(w), -1)
    return w.numpy()


def kind_of(name, array, weights):
    if array.ndim != 2 or array.shape[-1] % BLOCK:
        return "f32"
    return "f16" if weights == "q8" and name.startswith("cpc.") else weights


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", help="the folder with the four checkpoints")
    p.add_argument("out")
    p.add_argument("--weights", choices=["f32", "f16", "q8"], default="q8")
    p.add_argument("--pinned", action="store_true", help="refuse checkpoints pins.py does not name")
    a = p.parse_args(argv)
    found = Checkpoints(a.checkpoint, pinned_only=a.pinned)
    w = Writer()
    identity.write(w, ARCH, {
        "model": ARCH, "name": "MaAI v3 small: " + ", ".join(c["name"] for c in found.models.values()), "version": "v3",
        "license": "mit" if found.pinned else "unknown",
        "source": {"repository": "https://github.com/MaAI-Kyoto/MaAI", "commit": commit()},
    }, found.sha256, a.weights)
    w.key(f"{ARCH}.checkpoints.file", "[str]", list(found.files.values()))
    w.key(f"{ARCH}.checkpoints.sha256", "[str]", list(found.hashes.values()))
    if found.pinned:
        w.key("general.base_model.count", "u32", len(CHECKPOINTS))
        for i, (name, pin) in enumerate(CHECKPOINTS.items()):
            of = ("CPC_audio", "Facebook, Inc. and its affiliates", "https://github.com/facebookresearch/CPC_audio") if name == "cpc" else \
                 (pin.file.removesuffix(".pt"), "MaAI Development Team", pin.url.split("/resolve/")[0])
            for field, value in zip(("name", "organization", "repo_url"), of):
                w.key(f"general.base_model.{i}.{field}", "str", value)
    for model, checkpoint in found.models.items():
        config = checkpoint["config"]
        for key, want in FIXED.items():
            if config[key] != want:
                raise ValueError(f"{model}: {key} is {config[key]}, not the {want} the runtime computes with")
        for key in KEYS:
            w.key(f"{ARCH}.{model}.{key}", "u32", config[key])
    types = found.models["bc_type"]["config"]["bc_type"]
    if types["dual_stream_bc_head"] != 1:
        raise ValueError("bc_type: the kinds are not told from both speakers' states")
    for key in ("num_clusters", "bc_head_hidden"):
        w.key(f"{ARCH}.bc_type.bc_type.{key}", "u32", types[key])
    for name, array in tensors(found):
        w.tensor(name, array, kind_of(name, array, a.weights))
    w.write(a.out)
    print(f"{a.out}: {', '.join(found.files.values())}{'' if found.pinned else ', not pinned'}, {len(w.tensors)} tensors, {a.weights}")


def commit():
    """The commit of MaAI that uv installed."""
    return json.loads(distribution("maai").read_text("direct_url.json"))["vcs_info"]["commit_id"]


if __name__ == "__main__":
    main()
