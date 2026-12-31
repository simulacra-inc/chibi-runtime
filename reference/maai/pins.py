"""The checkpoints this converter reads, by the sha256 of each file, and where fetch.py gets them.

The three of MaAI (github.com/MaAI-Kyoto/MaAI, MIT) are tagged MIT on Hugging Face. They leave out the frozen encoder they
share, which is CPC_audio's (github.com/facebookresearch/CPC_audio, MIT). It is a pickle that torch.load(weights_only=True)
cannot read, so a file with another hash is never opened."""
from collections import namedtuple

Pin = namedtuple("Pin", "file sha256 url")


def hub(repository, revision, file, sha256):
    return Pin(file, sha256, f"https://huggingface.co/{repository}/resolve/{revision}/{file}")


CHECKPOINTS = {
    "vap": hub("maai-kyoto/vap_jp_kyoto", "0a81610bd83cb6d286bd6a66ae7a46f3e48daca3", "vap_v3_small_mc_jp_kyoto.pt",
               "157ff8bf8c852715b484b2b3a66cb9d59d25b6650564b2891cb31962db4c0561"),
    "bc_type": hub("maai-kyoto/vap_bc_type_jp", "9f68c4545f23ce06bc67ce54d799933e7d25720f", "vap_bc_type_v3_small_jp.pt",
                   "ea871874dc54d4d9903cfc1356439005080b12f59157e4ceb0514cc82687e28b"),
    "nod": hub("maai-kyoto/vap_nod_jp", "66de075bc6049acb4cd759a5ddce7862d5742c8a", "vap_nod_v3_small_mc_jp.pt",
               "5541c89b1d22babde023a7fe53db3c010ae0d14b4c9de6a66e614e4f6de9701f"),
    "cpc": Pin("60k_epoch4-d0f474de.pt", "d0f474de968c7243c20f43dee1626681618f2f150d3e638e82b79e22563b17f1",
               "https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt"),
}
