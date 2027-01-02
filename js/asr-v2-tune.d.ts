import type { FetchOptions, Model } from "./index.js";
import type { Samples } from "./asr-v2.js";

export interface TuningOptions extends FetchOptions {
  /** The workers that share every batch; min(4, hardwareConcurrency - 1) by default. */
  workers?: number;
  /** The rank of the low-rank matrices; 8 by default. */
  rank?: number;
  /** What their product is multiplied by; 1 by default. */
  scale?: number;
  /** The first of the encoder's stacks with low-rank matrices beside its matrices, counted from 0; 3 by default. */
  from?: number;
  /** The bytes of a LoRA file trained on the same model file with the same settings, to go on from. */
  lora?: Uint8Array | ArrayBuffer;
}

/** What an utterance says, as the model writes it, and its audio. */
export interface Utterance {
  samples: Samples;
  text: string;
}

export interface RunOptions {
  /** 80 by default. */
  steps?: number;
  /** The utterances of each group, as `add` numbered the groups, in every batch; [8] by default. */
  shares?: number[];
  /** The learning rate after the first tenth of the steps; 2e-3 by default. */
  rate?: number;
  /** How much faster or slower an utterance is read at most, as a fraction; 0.1 by default. */
  speeds?: number;
  /** What the order of the utterances, their speeds and masks follow; 0 by default. */
  seed?: number;
  /** Stops the run after the step it is in. */
  signal?: AbortSignal;
}

export interface Step {
  step: number;
  steps: number;
  /** The loss per label of the batch. */
  loss: number;
  /** The seconds of audio in the batch. */
  seconds: number;
  /** The milliseconds the step took. */
  ms: number;
}

/** A word a LoRA was trained for: how it is written, and the readings it was spoken in. */
export type Word = string | { written: string; readings?: string[] };

/** A LoRA of chibi-asr-v2 trained in workers of this page, for a browser; Node has no workers of the kind. */
export declare class Tuning {
  /** A LoRA of `model`, "chibi-asr-v2" (its int8 file) by default, beside the joiner's matrices and those of the stacks from `from` on. */
  static start(model?: Model, options?: TuningOptions): Promise<Tuning>;
  /**
   * Utterances whose group takes its share of every batch, 0 by default: the user's own words or voice in one, and other
   * people's speech, which keeps the model recognizing everyone else, in another.
   */
  add(utterances: Utterance[], options?: { group?: number }): Promise<void>;
  /** The steps, calling `told` after each. */
  run(options?: RunOptions, told?: (step: Step) => void): Promise<void>;
  /** The LoRA file of what has been learnt, which chibi-runtime/asr-v2's `load` takes as `lora`. */
  lora(words?: Word[]): Promise<Uint8Array>;
  /** Ends the workers, and with them the memory the model took in each. */
  close(): void;
}
