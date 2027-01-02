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
  /** `recognizer` is the runtime's Recognizer. */
  constructor(recognizer) {
    this.recognizer = recognizer;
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
}

/**
 * A Recognizer of `model`: "chibi-asr-v2" or "chibi-asr-v2:int4", a repository on the Hub laid out as chibi-asr-v2's, or
 * the file's bytes; `options` say where the file comes from.
 */
export async function load(model = "chibi-asr-v2", options = {}) {
  const asr = await runtime();
  place(asr, await modelFile("chibi-asr-v2", model, options));
  return new Recognizer(asr.Recognizer.from_reserved());
}
