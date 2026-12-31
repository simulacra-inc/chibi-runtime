import type { FetchOptions, Model } from "./index.js";
import type * as Runtime from "../dist/maai/web/simd/chibi_maai.js";

export interface Pair { user: number; system: number }

/** What the models say after the 80 ms just heard. Every value is in 0..1. */
export interface Frame {
  /** Each one's share of the speech expected over the next 0.72 s, and from then to 2.4 s. The two add up to 1. */
  now: Pair;
  future: Pair;
  /** The probability that each one's turn ends, and that each speaks, from 0.72 to 2.4 s from now. */
  ends: Pair;
  speaks: Pair;
  /** The probability that each is speaking. */
  voice: Pair;
  /** The probability that the system says a backchannel, such as うん, in half a second. */
  backchannel: number;
  /** The share of each of MaAI's eight kinds of backchannel, C1 to C8, in that. */
  kinds: Float32Array;
  /** The probability that the system nods: a small nod, a large one, and a large one after raising the head. */
  nods: { short: number; long: number; raised: number };
}

export declare class Maai {
  constructor(maai: Runtime.Maai, module: typeof Runtime);
  readonly maai: Runtime.Maai;
  readonly module: typeof Runtime;
  /**
   * The next STEP samples of what each said, 16 kHz mono in -1..1, zeros for one who is muted. The models look back over
   * the last 30 s, so every 80 ms of a conversation goes through a step, silence too.
   */
  step(user: Float32Array, system: Float32Array): Frame;
  /** Forgets the conversation, for the next one. */
  reset(): void;
  /** Frees the models and the conversation. The Maai then takes no more. */
  free(): void;
  /** The memory of the WebAssembly module, which every Maai of a page shares, in MB. */
  readonly memoryMB: number;
}

/** The samples of a step, 80 ms at 16 kHz. */
export declare const STEP: 1280;
/** MaAI's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export declare function runtime(): Promise<typeof Runtime>;
/** A Maai of `model`, "maai" by default. */
export declare function load(model?: Model, options?: FetchOptions): Promise<Maai>;
