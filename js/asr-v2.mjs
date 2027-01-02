// chibi-asr-v2 from the npm package: its build for this browser, a model file, and a Recognizer that gives the text of a
// whole recording, or of one as it arrives.
import { modelFile } from "./fetch.mjs";
import { initialised, place, relaxed } from "./load.mjs";

/** chibi-asr-v2's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export const runtime = async () => relaxed
  ? initialised(await import("../dist/asr-v2/web/relaxed/chibi_asr_v2.js"), new URL("../dist/asr-v2/web/relaxed/chibi_asr_v2_bg.wasm", import.meta.url))
  : initialised(await import("../dist/asr-v2/web/simd/chibi_asr_v2.js"), new URL("../dist/asr-v2/web/simd/chibi_asr_v2_bg.wasm", import.meta.url));

// 16-bit samples taken for floats would be 32768 times too loud, and an ordinary array does not say which it holds.
function floats(samples) {
  if (samples instanceof Float32Array) return samples;
  if (samples instanceof Int16Array) return Float32Array.from(samples, (s) => s / 32768);
  throw new TypeError("the samples are a Float32Array in -1..1 or an Int16Array, 16 kHz mono");
}

// The runtime would take 2.5 or -1 hypotheses for another number, and a string of words for its characters.
function settings({ beam, blankPenalty, words = [], wordScore, fillers }) {
  if (beam !== undefined && !(Number.isInteger(beam) && beam > 0)) throw new RangeError(`beam is a whole number from 1, not ${beam}`);
  if (!Array.isArray(words) || !words.every((word) => typeof word === "string")) throw new TypeError("words is an array of strings");
  return [beam, blankPenalty, words, wordScore, fillers];
}

/** Audio recognized as it arrives. */
export class Stream {
  /** `stream` is the runtime's Stream. */
  constructor(stream) {
    this.stream = stream;
  }

  /** The next samples, any number of them -> the text so far after each 0.32 s that they complete, an array. */
  accept(samples) {
    return this.stream.accept(floats(samples));
  }

  /** The end of the audio -> its text. The Stream then takes no more. */
  finish() {
    return this.stream.finish();
  }

  /** The text so far. */
  get text() {
    return this.stream.text();
  }

  /** Frees its memory now rather than when it is collected. */
  free() {
    this.stream.free();
  }
}

export class Recognizer {
  /** `recognizer` is the runtime's Recognizer, and `words` those its LoRA was trained for. */
  constructor(recognizer, words = []) {
    this.recognizer = recognizer;
    this.trained = words;
  }

  /**
   * A whole recording -> {text, tokens, time}. `options` replace the model file's settings: `beam`, the hypotheses kept (1
   * is greedy search); `words`, those to prefer, as they are written, with `wordScore` for each of their characters;
   * `fillers`, whether えー、 and the like are written; `blankPenalty`, which a beam width the file does not name needs.
   * Give it speech: on recordings of rooms and streets without any, at -35 dBFS or louder, it may write a short text.
   */
  recognize(samples, options = {}) {
    return JSON.parse(this.recognizer.recognize(floats(samples), ...settings(options)));
  }

  /** A Stream with the same `options`, for one recording. */
  stream(options = {}) {
    return new Stream(this.recognizer.stream(...settings(options)));
  }

  /** The words its LoRA was trained for, to give as `words` with a beam; none without a LoRA. */
  get words() {
    return [...this.trained];
  }
}

/**
 * A LoRA file, safetensors of float16 matrices with text metadata, as the runtime's from_reserved_with_lora takes it:
 * [matrices, sizes, values, scale, base_version, base_checkpoint], and the words it was trained for.
 */
export function loraParts(file) {
  const bytes = file instanceof ArrayBuffer ? new Uint8Array(file) : file;
  if (!(bytes instanceof Uint8Array)) throw new TypeError("lora is the bytes of a LoRA file");
  const size = bytes.length >= 8 ? Number(new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true)) : Infinity;
  if (8 + size > bytes.length) throw new Error("the LoRA file is cut short");
  const { __metadata__: about, ...tensors } = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + size)));
  if (about?.model !== "chibi-asr-v2") throw new Error(`the LoRA is for ${about?.model}, not chibi-asr-v2`);
  const data = bytes.subarray(8 + size);
  const matrices = Object.keys(tensors).filter((k) => k.endsWith(".lora_down")).map((k) => k.slice(0, -".lora_down".length)).sort();
  if (Object.keys(tensors).length !== 2 * matrices.length || !matrices.every((m) => `${m}.lora_up` in tensors)) {
    throw new Error("the LoRA's tensors are not pairs of a lora_down and a lora_up");
  }
  const sizes = [], parts = [];
  for (const m of matrices) {
    const [down, up] = [tensors[`${m}.lora_down`], tensors[`${m}.lora_up`]];
    for (const t of [down, up]) {
      const [from, to] = t.data_offsets ?? [];
      if (t.dtype !== "F16" || t.shape?.length !== 2 || to - from !== 2 * t.shape[0] * t.shape[1] || from < 0 || to > data.length) {
        throw new Error(`the LoRA's ${m} is not float16 matrices within the file`);
      }
      parts.push(new Uint16Array(data.slice(from, to).buffer));
    }
    if (up.shape[1] !== down.shape[0]) throw new Error(`the LoRA's ${m}.lora_up does not go with its lora_down`);
    sizes.push(down.shape[0], down.shape[1], up.shape[0]);
  }
  const values = new Uint16Array(parts.reduce((n, p) => n + p.length, 0));
  parts.reduce((at, p) => (values.set(p, at), at + p.length), 0);
  const words = JSON.parse(about.words ?? "null");
  if (!Array.isArray(words) || !words.every((w) => typeof w?.written === "string")) throw new Error("the LoRA's words are not {written, readings}");
  const scale = Number(about.scale);
  if (!Number.isFinite(scale) || typeof about.base_version !== "string" || typeof about.base_checkpoint !== "string") {
    throw new Error("the LoRA names no scale, or not the model file it was trained on");
  }
  return { parts: [matrices, Uint32Array.from(sizes), values, scale, about.base_version, about.base_checkpoint], words: words.map((w) => w.written) };
}

/**
 * A Recognizer of `model`: "chibi-asr-v2" or "chibi-asr-v2:int4", a repository on the Hub laid out as chibi-asr-v2's, or
 * the file's bytes; `options` say where the file comes from, and `lora`, the bytes of a LoRA file trained on that model
 * file, is added into its weights.
 */
export async function load(model = "chibi-asr-v2", { lora, ...options } = {}) {
  const read = lora === undefined ? undefined : loraParts(lora);
  const asr = await runtime();
  place(asr, await modelFile("chibi-asr-v2", model, options));
  if (!read) return new Recognizer(asr.Recognizer.from_reserved());
  return new Recognizer(asr.Recognizer.from_reserved_with_lora(...read.parts), read.words);
}
