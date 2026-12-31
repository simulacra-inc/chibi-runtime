# The reference

The model repositories, [chibi-asr](https://github.com/simulacra-inc/chibi-asr),
[chibi-asr-v2](https://github.com/simulacra-inc/chibi-asr-v2), [chibi-tts](https://github.com/simulacra-inc/chibi-tts),
[chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) and [chibi-llm](https://github.com/simulacra-inc/chibi-llm),
give the checkpoints and the Python package that is the reference for what each model computes. `<model>/` pins that
package by commit. Its `convert.py` writes a checkpoint as this repository's GGUF file, and its `dump.py` writes what the
reference computes on fixed inputs, which a check compares the runtime with:

```sh
cd reference/asr
uv run python convert.py ~/chibi-asr/runs/base out/chibi-asr-int8.gguf --weights q8
uv run python dump.py ~/chibi-asr/runs/base out/clips clips/*.wav
cd ../..
cargo run --release -p chibi-asr --example check-asr -- reference/asr/out/chibi-asr-int8.gguf reference/asr/out/clips
node tools/bench/browser.mjs asr --file model=<model.gguf> --file audio=<audio.bin> --file meta=<audio.json>
```

`maai/` is for models that are not ours: the three v3 small models of [MaAI](https://github.com/MaAI-Kyoto/MaAI) and the
encoder they share. Its `fetch.py` downloads the four checkpoints that `pins.py` names, MaAI's package is the reference, and
`huggingface/` holds the card and the licenses of the repository with the converted file. A dump needs a recording of each
side of a conversation; the figures of the README are of `jpn_inoue_16k.wav` and `jpn_sumida_16k.wav` in MaAI's
`example/wav_sample/`:

```sh
cd reference/maai
uv run python fetch.py out/checkpoints
uv run python convert.py out/checkpoints out/maai-q8.gguf --weights q8
uv run python dump.py out/checkpoints out/dump <user.wav> <system.wav>
cd ../..
cargo run --release -p chibi-maai --example check-maai -- reference/maai/out/maai-q8.gguf reference/maai/out/dump
node tools/bench/browser.mjs maai --file model=reference/maai/out/maai-q8.gguf --file audio=reference/maai/out/dump/audio.bin --file frames=reference/maai/out/dump/frames.bin
```
