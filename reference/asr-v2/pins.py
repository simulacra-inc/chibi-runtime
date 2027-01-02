"""The chibi-asr-v2 checkpoints this converter reads, by the sha256 of each file."""
CHECKPOINTS = {
    # The 0.2.0 folder that simulacra-inc/chibi-asr-v2 converted at 88bed00, config.json of format 1, whose predictor
    # sees four tokens.
    "chibi-asr-v2": {
        "model.safetensors": "219088aad8b256ccb89938b31d468effb6c8bb5c3d954edd7d9ab29ec54c393a",
        "config.json": "6806052aecabf92d91cf970e0e14d972be17d0eeb97e07a6cd7eb05bd87051ea",
    },
}
