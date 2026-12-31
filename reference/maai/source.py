"""A folder with the checkpoints of MaAI's three v3 small models and their encoder's, and MaAI's own code to run them."""
import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import torch

from chibi_reference.checkpoint import sha256
from pins import CHECKPOINTS

# The `format` of each model's checkpoint: who speaks next, the listener's backchannels, and its nods.
FORMATS = {"maai_v3": "vap", "maai_v3_bc_type": "bc_type", "maai_v3_nod": "nod"}
ENCODER = "encoders.cpc12.enc.encoder."


class Checkpoints:
    """`models` holds {model: checkpoint}, `cpc` the encoder's weights, `files` and `hashes` those of vap, bc_type, nod and
    cpc in this order, `sha256` the hash of the four hashes a line each, and `pinned` whether pins.py names all four."""

    def __init__(self, folder, pinned_only=False):
        folder = Path(folder)
        encoder = folder / CHECKPOINTS["cpc"].file
        if sha256(encoder) != CHECKPOINTS["cpc"].sha256:
            raise ValueError(f"{encoder} is not the encoder these models were trained on")
        self.cpc = torch.load(encoder, map_location="cpu", weights_only=False)["weights"]
        self.models, files = {}, {}
        for path in sorted(folder.glob("*.pt")):
            if path == encoder:
                continue
            found = torch.load(path, map_location="cpu", weights_only=True)
            model = FORMATS.get(found.get("format"))
            if model is None or model in self.models:
                raise ValueError(f"{path} is {'a second ' + model if model else 'none of ' + ', '.join(FORMATS)}")
            self.models[model], files[model] = found, path
        missing = [m for m in FORMATS.values() if m not in self.models]
        if missing:
            raise ValueError(f"{folder} has no checkpoint for {', '.join(missing)}")
        files["cpc"] = encoder
        self.files = {name: files[name].name for name in CHECKPOINTS}
        self.hashes = {name: sha256(files[name]) for name in CHECKPOINTS}
        self.sha256 = hashlib.sha256("".join(h + "\n" for h in self.hashes.values()).encode()).hexdigest()
        self.pinned = all(self.hashes[name] == pin.sha256 for name, pin in CHECKPOINTS.items())
        if pinned_only and not self.pinned:
            raise ValueError(f"{folder} does not hold the pinned checkpoints; it has {self.hashes}")

    def load(self):
        """{model: MaAI's module}, each with the encoder's weights in the place MaAI's loader gives them."""
        load_v3 = package("maai.models.vap_v3").load_v3
        encoder = {ENCODER + name: w for name, w in self.cpc.items()}
        return {name: load_v3(found | {"state_dict": found["state_dict"] | encoder}) for name, found in self.models.items()}


def package(name):
    """A module of MaAI. The package's __init__ imports its microphones, windows and server, which pyproject.toml leaves
    out, so an empty package with the same path stands in for it."""
    if "maai" not in sys.modules:
        bare = types.ModuleType("maai")
        bare.__path__ = list(importlib.util.find_spec("maai").submodule_search_locations)
        sys.modules["maai"] = bare
    return importlib.import_module(name)
