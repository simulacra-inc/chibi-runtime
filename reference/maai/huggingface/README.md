---
license: mit
language:
- ja
base_model:
- maai-kyoto/vap_jp_kyoto
- maai-kyoto/vap_bc_type_jp
- maai-kyoto/vap_nod_jp
base_model_relation: quantized
tags:
- chibi-runtime
- gguf
- turn-taking
- voice-activity-projection
- backchannel
- spoken-dialogue
---

# MaAI v3 small (Japanese) for chibi-runtime

Three models of [MaAI](https://github.com/MaAI-Kyoto/MaAI), by the MaAI Development Team of Kyoto University, in one file
that [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) runs in the browser. They listen to a conversation
between a user and a system and say every 80 ms whose turn it is, when the system would say a backchannel such as うん and
of which kind, and when it would nod.

This is an unofficial conversion. The models were trained by MaAI's team, and nothing was trained for this repository.

## Files

| File | What it is |
|---|---|
| `chibi-runtime/maai-int8.gguf` | The three models and their encoder, int8 with the encoder in float16 (17.3 MB) |
| `LICENSE` | The licenses of MaAI and of CPC_audio |

It is converted from these checkpoints:

| Part | Checkpoint | License |
|---|---|---|
| Turns | `vap_v3_small_mc_jp_kyoto.pt` of [maai-kyoto/vap_jp_kyoto](https://huggingface.co/maai-kyoto/vap_jp_kyoto) | MIT |
| Backchannels | `vap_bc_type_v3_small_jp.pt` of [maai-kyoto/vap_bc_type_jp](https://huggingface.co/maai-kyoto/vap_bc_type_jp) | MIT |
| Nods | `vap_nod_v3_small_mc_jp.pt` of [maai-kyoto/vap_nod_jp](https://huggingface.co/maai-kyoto/vap_nod_jp) | MIT |
| The encoder of all three | `60k_epoch4-d0f474de.pt` of [facebookresearch/CPC_audio](https://github.com/facebookresearch/CPC_audio) | MIT |

The file is a GGUF of chibi-runtime's own layout, which other GGUF programs do not run.
[reference/maai](https://github.com/simulacra-inc/chibi-runtime/tree/main/reference/maai) makes it from the checkpoints and
compares the runtime with MaAI's own package.

## Use

With chibi-runtime 0.8.0 or later, which fetches the file:

```js
import { load, STEP } from "chibi-runtime/maai";

const maai = await load("maai");
const frame = maai.step(user, system);   // STEP samples (80 ms) of each: Float32Array, 16 kHz, in -1..1
frame.now.system;                        // the system's share of the speech expected over the next 0.72 s
frame.backchannel;                       // the probability that the system says a backchannel in half a second
frame.nods.short;                        // the probability that it nods, by the kind of nod
```

MaAI's model card of the backchannels describes [the eight kinds](https://huggingface.co/maai-kyoto/vap_bc_type_jp).

## Difference from the original

On 266 s of a Japanese conversation, the values of MaAI's package in float32 and those of this file differ by:

| Output | Largest | Mean |
|---|---|---|
| `now`, `future`, `ends`, `speaks` | 0.020 | 0.0014 |
| `voice` | 0.015 | 0.0004 |
| `backchannel` | 0.007 | 0.0006 |
| `kinds` | 0.006 | 0.0006 |
| `nods` | 0.008 | 0.0006 |

## Citation

The papers MaAI asks to cite:

- Koji Inoue, Bing'er Jiang, Erik Ekstedt, Tatsuya Kawahara, Gabriel Skantze. [Real-time and Continuous Turn-taking
  Prediction Using Voice Activity Projection](https://arxiv.org/abs/2401.04868). IWSDS 2024.
- Koji Inoue, Yuki Okafuji, Jun Baba, Yoshiki Ohira, Katsuya Hyodo, Tatsuya Kawahara. [A Noise-Robust Turn-Taking System
  for Real-World Dialogue Robots: A Field Experiment](https://www.arxiv.org/abs/2503.06241). 2025.
- Koji Inoue, Divesh Lala, Gabriel Skantze, Tatsuya Kawahara. [Yeah, Un, Oh: Continuous and Real-time Backchannel
  Prediction with Fine-tuning of Voice Activity Projection](https://aclanthology.org/2025.naacl-long.367/). NAACL 2025.

The encoder is that of Morgane Rivière, Armand Joulin, Pierre-Emmanuel Mazaré, Emmanuel Dupoux. [Unsupervised pretraining
transfers well across languages](https://arxiv.org/abs/2002.02848). ICASSP 2020.

## License

MIT, as the originals: Copyright (c) 2025 MaAI Development Team, and Copyright (c) Facebook, Inc. and its affiliates. The
notices are in [LICENSE](LICENSE).
