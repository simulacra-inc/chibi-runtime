"""Downloads the four pinned checkpoints into one folder, as convert.py and dump.py read them.

    uv run python fetch.py <folder>
"""
import sys
import urllib.request
from pathlib import Path

from chibi_reference.checkpoint import sha256
from pins import CHECKPOINTS


def main(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for pin in CHECKPOINTS.values():
        path = folder / pin.file
        if not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(pin.url, part)
            part.rename(path)
        if sha256(path) != pin.sha256:
            raise SystemExit(f"{path} is not the pinned file; its sha256 is {sha256(path)}")
        print(path)


if __name__ == "__main__":
    main(*sys.argv[1:])
