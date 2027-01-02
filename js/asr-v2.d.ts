import type { FetchOptions, Model } from "./index.js";
import type * as Asr from "../dist/asr-v2/web/simd/chibi_asr_v2.js";

/** 16 kHz mono audio: floats in -1..1, or 16-bit integers. */
export type Samples = Float32Array | Int16Array;

/** The model file gives what is left out. */
export interface RecognizeOptions {
  /** The hypotheses kept; 1 is greedy search. */
  beam?: number;
  /** Taken from the blank's score at every step. A beam width the model file does not name needs it. */
  blankPenalty?: number;
  /** Words to prefer, as they are written. A character the model cannot write throws. */
  words?: string[];
  /** The bonus for each character of a word. A beam width the model file names none for needs it when words are given. */
  wordScore?: number;
  /**
   * Whether fillers, えー、 and the like, are written. With false, one that the model spells in ordinary characters is left
   * out too, where it opens the text or follows one of 、。？！ or another filler. One right after a word stays, such as the
   * えっと、 of 資料はえっと、.
   */
  fillers?: boolean;
}

export interface Recognized {
  text: string;
  /** The ids of the tokens, the fillers' included. */
  tokens: number[];
  /** The milliseconds of each stage. */
  time: { frontend: number; encoder: number; search: number };
}

export declare class Stream {
  constructor(stream: Asr.Stream);
  readonly stream: Asr.Stream;
  /**
   * The next samples, any number of them: the text so far after each 0.32 s that they complete. A beam may still change its
   * last characters. Greedy search only adds to the text, except that with `fillers` false a spelled filler goes once its 、
   * comes.
   */
  accept(samples: Samples): string[];
  /** The end of the audio: its text. The Stream then takes no more. */
  finish(): string;
  /** The text so far. */
  readonly text: string;
  /** Frees its memory now rather than when it is collected. */
  free(): void;
}

export declare class Recognizer {
  constructor(recognizer: Asr.Recognizer, words?: string[]);
  readonly recognizer: Asr.Recognizer;
  /**
   * The text of a whole recording. Its attention sees all of it at once, in memory that grows with the square of its
   * length: 0.1 GB for 45 s, 1.5 GB for 180 s. A recording too long for the memory throws; it goes through a Stream, whose
   * memory does not grow.
   *
   * The recording should hold speech, such as the stretches a voice activity detector finds. On digital silence and faint
   * noise it writes nothing, and on recordings of rooms and streets without speech, at -35 dBFS or louder, it may write a
   * short text.
   */
  recognize(samples: Samples, options?: RecognizeOptions): Recognized;
  /** A Stream for one recording. */
  stream(options?: RecognizeOptions): Stream;
  /** The words its LoRA was trained for, to give as `words` with a beam; none without a LoRA. */
  readonly words: string[];
}

/**
 * A LoRA file as the runtime's from_reserved_with_lora takes it, [matrices, sizes, values, scale, base version, base
 * checkpoint], and the words it was trained for. A file of another model, or of other types, throws.
 */
export declare function loraParts(file: Uint8Array | ArrayBuffer): {
  parts: [string[], Uint32Array, Uint16Array, number, string, string];
  words: string[];
};
/** chibi-asr-v2's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export declare function runtime(): Promise<typeof Asr>;
/**
 * A Recognizer of `model`, "chibi-asr-v2" by default. `lora`, the bytes of a LoRA file trained on that model file, is added
 * into its weights; one trained on another version or file, or an int4 file, throws.
 */
export declare function load(model?: Model, options?: FetchOptions & { lora?: Uint8Array | ArrayBuffer }): Promise<Recognizer>;
