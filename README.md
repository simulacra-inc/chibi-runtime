<p align="center"><img src="assets/banner.png" alt="chibi-runtime" width="768"></p>

<p align="center">The chibi speech and language models, and MaAI's turn-taking, in the browser, as small WebAssembly modules written in Rust.</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#your-own-model">Your own model</a> · <a href="#another-reader">Another reader</a> · <a href="#development">Development</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Models: asr, asr-v2, tts, yomi, llm and maai" src="assets/badges/models.svg">
  <img alt="WebAssembly: 162 to 323 KB per model" src="assets/badges/wasm.svg">
  <img alt="SIMD on one thread" src="assets/badges/simd.svg">
  <img alt="Rust 2024 edition" src="assets/badges/rust.svg">
</p>

Each npm release pins the Hugging Face revision, size and SHA-256 of every model and dictionary in its catalog.

## Benchmarks

Each model in Chrome on an Apple M5, on one thread: chibi-asr on 500 sentences of JSUT, chibi-asr-v2 streaming the 19
clips (199 s) of its reference dump with beam search of 8, chibi-tts reading sentences with chibi-yomi, chibi-llm
replying to 60 prompts, and MaAI hearing 266 s of a conversation. The SIMD column is for browsers without relaxed SIMD.

<table><tr>
<td><img src="assets/benchmarks-speed.png" alt="Times faster than real time in the browser" width="420"></td>
<td><img src="assets/benchmarks-memory.png" alt="WebAssembly memory and model file size" width="420"></td>
</tr></table>

| Model | Weights | Relaxed SIMD | SIMD | Memory | Model file | Module |
|---|---|---|---|---|---|---|
| chibi-asr | int8 | 29.7× real time | 20.6× real time | 61.3 MB | 30.0 MB | 302 KB |
| chibi-asr-v2 | int8 | 52.9× real time | 27.6× real time | 40.0 MB | 29.3 MB | 335 KB |
| chibi-tts with chibi-yomi | int4 | 103.2× real time | 47.2× real time | 10.3 MB | 3.1 MB | 180 KB |
| chibi-yomi | int4 | 4.4 ms per sentence | 14.2 ms | 11.1 MB | 6.8 MB | 241 KB |
| chibi-llm | int8 | 16.1 ms per token | 16.3 ms | 88.9 MB | 71.3 MB | 199 KB |
| MaAI v3 small | int8 | 3.3 ms per 80 ms | 5.5 ms | 46.4 MB | 17.3 MB | 162 KB |

Times faster than real time is the length of the audio divided by the time it took. chibi-asr's includes the half second
of silence it reads on each side of an utterance, and chibi-llm reads a prompt at 1.16 ms per token (1.87 ms with SIMD).
A step of MaAI takes 2.3 ms (3.7 ms with SIMD) while one side is muted.

## Architecture

<p align="center"><img src="assets/architecture.png" alt="How chibi-runtime runs the models in a page" width="900"></p>

Each model is a WebAssembly module that runs one model file on one thread, with relaxed SIMD where the browser has it
and SIMD elsewhere; chibi-tts reads its text with chibi-yomi's module. The modules share chibi-core, which reads GGUF
files and multiplies matrices with weights in float32, float16, int8 or int4. Nothing is sent to a server.

## Install

```sh
npm install chibi-runtime
```

The package holds the six modules (3.1 MB in all). In the browser it needs WebAssembly SIMD; Node.js 22 or later also
runs it.

## Quick start

Each model has its own entry, so that a bundler takes only the modules a page uses. `load` fetches the model file from
Hugging Face by name and keeps it in the browser's cache. It checks the size and SHA-256 on every load. If a cached
file fails either check, the loader discards it and tries the download once more.

```js
import { load as loadAsr } from "chibi-runtime/asr";
import { load as loadTts } from "chibi-runtime/tts";
import { load as loadLlm } from "chibi-runtime/llm";

const recognizer = await loadAsr("chibi-asr");               // int8; "chibi-asr:int4" for the smaller file
const result = JSON.parse(recognizer.recognize(samples));    // samples: an Int16Array at 16 kHz
console.log(result.sel, result.kana);                        // the text, and its reading in katakana

const speaker = await loadTts("chibi-tts");                  // reads the text with chibi-yomi
const { audio, sampleRate } = speaker.speak("今日はいい天気ですね。", { voice: "mio" });

const chat = await loadLlm("chibi-llm");
const reply = chat.reply(card, [{ role: "user", content: "ただいま、今日めっちゃ疲れた。" }]);   // card: the character
```

A name alone means int8 for chibi-asr, chibi-asr-v2 and chibi-llm and int4 for chibi-tts and chibi-yomi; `:int8` or
`:int4` picks the other. `chibi-runtime/yomi` gives chibi-yomi's Reader on its own. Run each model in a Web Worker, as
`web/*.worker.mjs` does, so that the page stays responsive.

`recognize` reads one utterance of up to 20 s. For a microphone, a `Listener` takes the recording as it arrives and gives
each utterance's final text where the speaker pauses:

```js
const listener = recognizer.listen();
const { utterances, partial } = JSON.parse(listener.push(samples));   // for each piece of audio, of any length
const rest = JSON.parse(listener.finish()).utterances;                // when the recording stops
listener.free();
```

`partial` is the text so far of the utterance being spoken. `js/asr.d.ts` says what an utterance holds, and
`web/asr.worker.mjs` and `web/mic.worklet.js` show a microphone feeding one.

chibi-asr-v2 writes the display text alone, while it is spoken: a `Stream` gives the text so far after every 0.32 s of
audio, with no need of pauses; in the benchmark above a chunk took about 6 ms:

```js
import { load as loadAsrV2 } from "chibi-runtime/asr-v2";

const recognizer = await loadAsrV2("chibi-asr-v2");            // int8, 29.3 MB; ":int4", 18.7 MB, is less accurate
const options = { beam: 8, words: ["逆瀬川"], fillers: false };   // all optional: 1 is greedy; words to prefer; no えー、
const stream = recognizer.stream(options);
for (const text of stream.accept(samples)) show(text);           // samples: any number, Int16Array or Float32Array
const text = stream.finish();                                    // when the audio ends
const whole = recognizer.recognize(recording, options).text;     // a whole recording at once, more accurately
```

`recognize` needs memory that grows with the square of the recording's length, 0.1 GB for 45 s and 1.5 GB for 180 s. A
`Stream` takes a recording of any length in 40 MB. Give `recognize` speech, such as the stretches a voice activity detector
finds: of 240 stretches of 0.5 to 8 s without any, digital silence, white noise and recordings of rooms and streets at
−50 to −20 dBFS, beam search of 8 wrote a short text on 12, greedy search on 6 and a `Stream` on 14, all on recordings at
−35 dBFS or louder.

A LoRA trained for a user's words, low-rank matrices beside some of the model's matrices, makes chibi-asr-v2 write them.
`load` adds it into the model file before reading it, so recognition runs as fast as without one, and
`chibi-runtime/asr-v2/tune` trains one in the page's workers from utterances and what they say:

```js
import { Tuning } from "chibi-runtime/asr-v2/tune";

const tuning = await Tuning.start("chibi-asr-v2");                  // the int8 file, in min(4, cores - 1) workers
await tuning.add(withWords);                                        // [{samples, text}]: speech that holds the words
await tuning.add(others, { group: 1 });                             // other people's speech, so that they are still heard
await tuning.run({ steps: 80, shares: [5, 3] }, (step) => show(step.loss));
const lora = await tuning.lora(["逆瀬川"]);                          // the LoRA file, 1.3 MB, and the words it was for
tuning.close();

const tuned = await loadAsrV2("chibi-asr-v2", { lora });
const stream = tuned.stream({ beam: 4, words: tuned.words });
```

The speech with the words need not be the user's own: on 0.1.0, a LoRA trained on chibi-tts reading sentences that hold
them wrote them as often as one trained on the user's recordings as well, and one trained without other people's speech
raised the error rate on Common Voice by 5 points. In the benchmark's browser four workers learnt utterances of up to 6 s
72 times as fast as real time, each in 74 MB. A LoRA goes with the version it was trained on, in int8, float16 or
float32, and `js/asr-v2-tune.d.ts` gives the settings.

`chibi-runtime/maai` runs three models of Kyoto University's [MaAI](https://github.com/MaAI-Kyoto/MaAI) that listen to a
conversation in Japanese between a user and a system, such as a character that chibi-tts speaks for. Every 80 ms they say
whose turn it is, when the system would say a backchannel such as うん and of which kind, and when it would nod:

```js
import { load as loadMaai, STEP } from "chibi-runtime/maai";

const maai = await loadMaai("maai");                 // int8, 17.3 MB
const frame = maai.step(user, system);               // STEP samples (80 ms at 16 kHz) of each, Float32Array in -1..1
if (frame.now.system > 0.5) speak();                 // the system's share of the speech expected in the next 0.72 s
if (frame.backchannel > 0.3) sayUn();                // that a backchannel fits in half a second
maai.reset();                                        // the next conversation
```

The models look back over 30 s, so every 80 ms goes through `step`, with zeros for whoever is silent or muted. The
thresholds are the app's to tune. `js/maai.d.ts` says what each value of a frame is, and
[MaAI's card](https://huggingface.co/maai-kyoto/vap_bc_type_jp) describes the eight kinds of backchannel.

Hugging Face refuses requests from pages on `*.workers.dev`, Cloudflare's preview addresses among them
([its staff's reply](https://discuss.huggingface.co/t/cannot-access-from-workers-dev-subdomains/172959)), so `load` fails
to fetch there. A page on such a host serves the files itself.

To serve the files from your own server, download them in the layout of the Hugging Face repositories, at the revision
`catalog` gives for each, and pass the folder as `base`. Every file a model needs then comes from there, chibi-yomi's
dictionary included, and is checked all the same:

```sh
hf download simulacra-inc/chibi-tts chibi-runtime/chibi-tts-int4.gguf --revision <revision> --local-dir models/chibi-tts
hf download simulacra-inc/chibi-yomi chibi-runtime/chibi-yomi-int4.gguf words.tsv --revision <revision> --local-dir models/chibi-yomi
```

```js
const speaker = await loadTts("chibi-tts", { base: "/models" });
```

`hub` names a mirror of Hugging Face with the same paths and API instead. An app that serves one file at an address of its
own passes that as `url`, and `resolve(name).file` of the package's root gives the size and SHA-256 it must have.

## Your own words

Names and other words that chibi-yomi misreads can be given their readings, with or without the accent:

```js
speaker.reader.add_word("深津", "フカ'ツ");                    // one word
speaker.reader.add_dictionary(tsv);                          // a file of them, on top of chibi-yomi's dictionary
speaker.speak(text, { words: [["東雲", "シノ'ノメ"], ["市場", "イチバ"]] });   // for this text alone, before the others
```

A reading is katakana, with ー for a long vowel. `'` comes after the mora the pitch falls after: `フカ'ツ`, `サクラ'` (after
the word) or `'サクラ` (it does not fall). Without `'` chibi-yomi decides the accent, unlike in `layer1` below, where a
phrase without it is flat. A dictionary file has the line `chibi-yomi-words 3`, then a word, a tab and its reading a line.

The longest word at each place is taken, wherever it is written: 京都 is also found in 東京都, so add 東京都 too. English
words of four or more letters are found in any case, and shorter ones and those with digits, such as GPT and iPhone15, as
they are written.

An app that speaks an LLM's replies can have the LLM write the readings of its names and pass them with each text it
speaks. A word that cannot be used throws before any audio is made; `word_error` finds it first:

```js
const words = written.filter(([word, reading]) => !speaker.reader.word_error(word, reading));
```

## Timing

`speed` changes a whole text. `durations` changes single sounds: it gets the symbols of each utterance with the frames that
chibi-tts chose for them, and returns the frames to speak with. A laugh that sounds read out, for one, gets closer to a
laugh when its beats are even:

```js
speaker.speak("あはは、それはいいですね。", {
  durations({ symbols, frames }) {                 // <bos> a h a h a _ s o r e ... _ <eos>, a number of frames for each
    const pause = symbols.indexOf("_");
    return frames.map((n, i) => (i > 0 && i < pause ? (symbols[i] === "h" ? 4 : Math.min(n, 12)) : n));
  },
});
```

Shortening every sound alike can lose one: a consonant is often 2 frames long, and at 1 frame えへへ is heard as えへ.

A frame is `speaker.frameMs` long, 10.7 ms. What to shorten or lengthen, and by how much, depends on the voice, so it is
left to the app, as are any tags such as `<laugh>` in an LLM's reply. `js/tts.d.ts` says what `durations` gets and may
return.

## Your own model

A model you trained or fine-tuned with chibi-asr, chibi-tts (`add-voice` too), chibi-yomi or chibi-llm runs the same
way. Convert its checkpoint with the model's converter in `reference/` of a clone of this repository (uv sets up its
environment), upload the file to a repository on the Hub under `chibi-runtime/`, as the catalog's repositories have it,
and load the repository by its ID:

```sh
cd reference/tts
uv run python convert.py <your checkpoint> chibi-tts-int4.gguf --weights q4
hf upload you/your-chibi-tts chibi-tts-int4.gguf chibi-runtime/chibi-tts-int4.gguf
```

```js
const speaker = await loadTts("you/your-chibi-tts");          // main; { revision } for a branch, tag or commit
```

The converter takes any checkpoint whose config.json the pinned reference package reads, and refuses the others; for
chibi-llm, convert what `chibi-llm vocab` writes. For a repository ID, `load` gets the size and hash from the Hub
(SHA-256 for LFS files, Git blob ID otherwise). Use a trusted Hub and repository and set `revision` to a full commit
ID to keep the model fixed. A chibi-yomi repository may hold its own `words.tsv`; without
one, the Reader uses chibi-yomi's dictionary. To try a file before uploading it, pass its bytes, as in
`loadTts(new Uint8Array(await file.arrayBuffer()))`. Verify any bytes you pass directly before calling `load`.
Writing `base_model: simulacra-inc/chibi-tts` and the tag
`chibi-runtime` in the repository's card lets others find it.

## Another reader

chibi-tts speaks what a reader gives it for each sentence, and the reader need not be chibi-yomi: `load` takes any object
with `read_layer1(sentence)` as `reader`, and then does not fetch chibi-yomi. `layer1` makes what `read_layer1` returns
from a reading written in kana, with `'` after the mora where the pitch falls in its accent phrase, `/` between accent
phrases and `_` at a pause:

```js
import { load, layer1 } from "chibi-runtime/tts";

const reader = {
  read_layer1(sentence) {
    const reading = g2p(sentence);               // yours: 箸を持って、橋を渡る。 -> ハ'シヲ/モ'ッテ_ハシ'ヲ/ワタル
    return layer1(reading, { sentence });        // the sentence gives the final mark: 。 ？ or ！
  },
};
const speaker = await load("chibi-tts", { reader });
```

A phrase without `'` is flat, and `'` at a phrase's end is a fall after its last mora. Write a long vowel with ー
(トーキョー); トウキョウ is spoken as it is written. `read_layer1` is called for one sentence at a time, in NFKC, and
returns at once, not a promise. `js/tts.d.ts` describes what it returns, for a reader that makes it without `layer1`.
A reader that also has `read_layer1_with_words(sentence, words)` takes the `words` given to `speak`; with any other,
`words` throws. Of the readers below, only chibi-yomi takes them.

Two packages are such readers, each used as `load("chibi-tts", { reader: await loadMecari() })`:

| Reader | Package | Download | A sentence | Memory |
| --- | --- | --- | --- | --- |
| chibi-yomi, the default | chibi-runtime | 7.0 MB | 8.1 ms | 11 MB |
| [Mecari](https://github.com/google/mecari), Google's | [chibi-runtime-mecari](mecari/), `loadMecari` | 25.3 MB | 3.3 ms | 139 MB |
| [LexiBit-Yomi](https://github.com/sizumita/lexibit-yomi), sizumita's | [chibi-runtime-lexibit](https://www.npmjs.com/package/chibi-runtime-lexibit), `loadLexiBit` | 2.7 MB | 2.9 ms | 37 MB |

chibi-runtime-lexibit is maintained by its author, and its model and dictionary are under CC BY-SA 4.0.
[examples/readers/](examples/readers/) is a page that speaks a text with each reader, side by side, and says how these were
measured.

## Development

```sh
git clone https://github.com/simulacra-inc/chibi-runtime.git
cd chibi-runtime
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
node tools/build.mjs        # dist/<model>/web/<simd|relaxed>/
node tools/mecari.mjs       # mecari/google/, the files of Google's that chibi-runtime-mecari runs
npm install --prefix mecari # chibi-runtime, linked, for mecari/'s tests
node --test                # model downloads, cache checks and readings
node tools/serve.mjs        # http://127.0.0.1:8800/, a page that tries the models
```

The page lists the model files written in `models.local.json`, which stays out of Git:

```json
[{ "id": "tts-small", "family": "tts", "label": "int4", "path": "~/models/chibi-tts-int4.gguf" }]
```

The build of a release's tag gives the same bytes as its npm package, from 0.3.0 on: `diff -r` its `dist/` with the
package's to check. [reference/](reference/) converts the checkpoints of the model repositories and compares the runtimes
with their Python packages. With float32 files the runtimes give the same texts, readings, durations and replies, and
MaAI's values to within 0.0001; its int8 file is within 0.02 of them.

## Acknowledgements

- [MaAI](https://github.com/MaAI-Kyoto/MaAI) (MIT), whose models of turn-taking, backchannels and nods `chibi-runtime/maai`
  runs, and the encoder they share, of [CPC_audio](https://github.com/facebookresearch/CPC_audio) (MIT). MaAI's README
  names the papers to cite.
- The model files use the [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) format of ggml (MIT) and its
  Q8_0 and Q4_1 blocks.
- [wasm-bindgen](https://github.com/wasm-bindgen/wasm-bindgen) and [serde_json](https://github.com/serde-rs/json) (MIT or
  Apache-2.0).
- The page uses [M PLUS Rounded 1c](https://fonts.google.com/specimen/M+PLUS+Rounded+1c) (SIL Open Font License).
- The benchmarks use [JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut) basic5000.

## License

The code is under the Apache License 2.0 ([LICENSE](LICENSE)). Each model's weights have the license of its repository;
MaAI's and its encoder's are under the MIT License.
