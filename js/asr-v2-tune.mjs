// A LoRA of chibi-asr-v2 trained in the browser for a user's words, in several workers: each computes the gradients of its
// share of a batch, and all take one step on their sum, so that only the gradients, 2.5 MB at rank 8, pass between them.
// The samples stay on the page, and each worker gets those of its share.
import { modelFile } from "./fetch.mjs";

/** One worker and the calls waiting for its answers. */
class Hand {
  constructor() {
    this.worker = new Worker(new URL("./asr-v2-tune.worker.mjs", import.meta.url), { type: "module" });
    this.waiting = new Map();
    this.next = 0;
    this.worker.onmessage = ({ data: { id, value, error } }) => {
      const call = this.waiting.get(id);
      this.waiting.delete(id);
      error === undefined ? call.done(value) : call.fail(new Error(error));
    };
    this.worker.onerror = (e) => this.drop(new Error(e.message ?? "a worker of the Tuning stopped"));
  }

  call(name, args = {}, transfer = []) {
    const id = this.next++;
    return new Promise((done, fail) => {
      this.waiting.set(id, { done, fail });
      this.worker.postMessage({ id, name, args }, transfer);
    });
  }

  close() {
    this.worker.terminate();
    this.drop(new Error("the Tuning was closed"));
  }

  drop(error) {
    for (const { fail } of this.waiting.values()) fail(error);
    this.waiting.clear();
  }
}

// Mulberry32, so that a seed gives the same batches, speeds and masks again.
function random(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

// 16-bit samples as the workers take them, from floats in -1..1 as recognition scales them.
function whole(samples) {
  if (samples instanceof Int16Array) return samples;
  if (samples instanceof Float32Array) return Int16Array.from(samples, (v) => Math.max(-32768, Math.min(32767, Math.round(v * 32768))));
  throw new TypeError("an utterance's samples are a Float32Array in -1..1 or an Int16Array, 16 kHz mono");
}

const whole_number = (n, least) => Number.isInteger(n) && n >= least;

export class Tuning {
  /**
   * A LoRA of `model`, "chibi-asr-v2" (its int8 file) by default, of `rank` beside the joiner's matrices and those of the
   * encoder's stacks from `from` on, trained in `workers` workers, min(4, hardwareConcurrency - 1) by default; `lora`, the
   * bytes of a LoRA file trained on the same file with the same settings, is where it starts. The other options say where
   * the model file comes from, as `load`'s do.
   */
  static async start(model = "chibi-asr-v2", { workers, rank = 8, scale = 1, from = 3, lora, ...options } = {}) {
    const count = workers ?? Math.max(1, Math.min(4, (globalThis.navigator?.hardwareConcurrency ?? 2) - 1));
    if (!whole_number(count, 1) || !whole_number(rank, 1) || !whole_number(from, 0) || !(scale > 0)) {
      throw new RangeError("workers and rank are whole numbers from 1, from one from 0, and scale is above 0");
    }
    if (lora !== undefined && !(lora instanceof Uint8Array || lora instanceof ArrayBuffer)) throw new TypeError("lora is the bytes of a LoRA file");
    const bytes = await modelFile("chibi-asr-v2", model, options);
    const tuning = new Tuning();
    tuning.hands = Array.from({ length: count }, () => new Hand());
    tuning.utterances = [];
    try {
      await Promise.all(tuning.hands.map((hand) => hand.call("start", { bytes, rank, scale, from, lora: lora && new Uint8Array(lora) })));
    } catch (error) {
      tuning.close();
      throw error;
    }
    return tuning;
  }

  /**
   * Adds utterances, {samples, text}: 16 kHz mono as an Int16Array or as floats in -1..1, and what they say as the model
   * writes it. Those of `group` take the group's share of every batch, so that the user's own recordings and other
   * people's speech, which keeps the model recognizing everyone else, can be mixed in a fixed proportion.
   */
  async add(utterances, { group = 0 } = {}) {
    if (!whole_number(group, 0)) throw new RangeError("group is a whole number from 0");
    const added = utterances.map(({ samples, text }) => {
      if (typeof text !== "string" || text.length === 0) throw new TypeError("an utterance's text is a string that is not empty");
      const clip = whole(samples);
      if (clip.length === 0) throw new RangeError("an utterance has samples");
      return { group, samples: clip, text, bands: [undefined, undefined] };
    });
    await Promise.all(this.hands.map((hand) => hand.call("add", { texts: added.map((u) => u.text) })));
    this.utterances.push(...added);
  }

  /**
   * `steps` steps, each on `shares[g]` utterances of each group g, heard whole or as a stream at random, `speeds` faster
   * or slower and masked, in an order that `seed` gives. The learning rate rises to `rate` over the first tenth of the
   * steps and falls along a cosine to a twentieth of it. After each step `told` gets {step, steps, loss, seconds, ms}: the
   * loss per label, the seconds of audio and the milliseconds the step took. An aborted `signal` stops it after a step.
   */
  async run({ steps = 80, shares = [8], rate = 2e-3, speeds = 0.1, seed = 0, signal } = {}, told = () => {}) {
    if (!whole_number(steps, 1) || !Array.isArray(shares) || !shares.every((s) => whole_number(s, 0)) || !shares.some((s) => s > 0)) {
      throw new RangeError("steps is a whole number from 1, and shares whole numbers from 0, one of them above 0");
    }
    const groups = shares.map((share, group) => this.utterances.flatMap((u, n) => (u.group === group ? [n] : [])));
    const missing = shares.findIndex((share, group) => share > 0 && groups[group].length === 0);
    if (missing >= 0) throw new Error(`group ${missing} has a share of every batch and no utterances`);
    const chance = random(seed);
    const orders = groups.map(() => []);
    const batch = shares.reduce((a, b) => a + b);
    for (let step = 1; step <= steps && !signal?.aborted; step++) {
      const clock = performance.now();
      const picks = [];
      for (const [group, share] of shares.entries()) {
        for (let i = 0; i < share; i++) {
          if (orders[group].length === 0) orders[group] = shuffled(groups[group], chance);
          const number = orders[group].pop(), stream = chance() < 0.5;
          picks.push({ number, samples: this.utterances[number].samples, stream, speed: 1 + speeds * (2 * chance() - 1),
                       seed: Math.floor(chance() * 2 ** 32), band: this.utterances[number].bands[+stream] });
        }
      }
      // The longest first, each to the worker with the least audio so far.
      const loads = this.hands.map(() => ({ length: 0, picks: [] }));
      for (const pick of [...picks].sort((a, b) => b.samples.length - a.samples.length || a.number - b.number)) {
        const load = loads.reduce((a, b) => (b.length < a.length ? b : a));
        load.picks.push(pick);
        load.length += pick.samples.length;
      }
      const results = await Promise.all(this.hands.map((hand, k) => hand.call("learn", { picks: loads[k].picks })));
      results.forEach(({ bands }, k) => bands.forEach((band, i) => {
        const { number, stream } = loads[k].picks[i];
        this.utterances[number].bands[+stream] = band;
      }));
      const gradients = results[0].gradients;
      for (const r of results.slice(1)) for (let i = 0; i < gradients.length; i++) gradients[i] += r.gradients[i];
      const now = rate * Math.min(1, step / (steps * 0.1)) * (0.05 + 0.95 * (0.5 + 0.5 * Math.cos(Math.PI * step / steps)));
      await Promise.all(this.hands.map((hand) => hand.call("step", { gradients, count: batch, rate: now })));
      const sum = (key) => results.reduce((s, r) => s + r[key], 0);
      told({ step, steps, loss: sum("loss") / sum("labels"), seconds: sum("seconds"), ms: performance.now() - clock });
    }
  }

  /**
   * The LoRA file of what has been learnt, for `words`: each a string, how it is written, or {written, readings}. Give it
   * as `lora` to chibi-runtime/asr-v2's load, and its words to a beam as `words`.
   */
  async lora(words = []) {
    const listed = words.map((w) => (typeof w === "string" ? { written: w, readings: [] } : { written: w.written, readings: w.readings ?? [] }));
    if (!listed.every((w) => typeof w.written === "string" && w.written && Array.isArray(w.readings) && w.readings.every((r) => typeof r === "string"))) {
      throw new TypeError("a word is a string or {written, readings}, readings an array of strings");
    }
    return this.hands[0].call("lora", { words: listed });
  }

  /** Ends the workers, and with them the memory the model took in each. */
  close() {
    this.hands.forEach((hand) => hand.close());
  }
}

function shuffled(list, chance) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(chance() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
