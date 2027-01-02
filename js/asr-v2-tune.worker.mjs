// One copy of chibi-asr-v2's trainer, which a Tuning of asr-v2-tune.mjs starts and hands its share of every batch.
import { initialised, place, relaxed } from "./load.mjs";

const runtime = async () => relaxed
  ? initialised(await import("../dist/asr-v2-tune/web/relaxed/chibi_asr_v2_tune.js"), new URL("../dist/asr-v2-tune/web/relaxed/chibi_asr_v2_tune_bg.wasm", import.meta.url))
  : initialised(await import("../dist/asr-v2-tune/web/simd/chibi_asr_v2_tune.js"), new URL("../dist/asr-v2-tune/web/simd/chibi_asr_v2_tune_bg.wasm", import.meta.url));

let tuner;

const calls = {
  async start({ bytes, rank, scale, from, lora }) {
    const wasm = await runtime();
    place(wasm, bytes);
    tuner = wasm.Tuner.from_reserved(rank, scale, from);
    if (lora) tuner.put(lora);
  },
  add({ texts }) {
    for (const text of texts) tuner.add(text);
  },
  learn({ picks }) {
    const sums = { loss: 0, labels: 0, seconds: 0, bands: [] };
    for (const { number, samples, stream, speed, seed, band } of picks) {
      const [loss, labels, seconds] = tuner.learn(number, samples, stream, speed, seed, band ?? new Uint32Array());
      sums.loss += loss;
      sums.labels += labels;
      sums.seconds += seconds;
      sums.bands.push(tuner.band());
    }
    const gradients = tuner.gradients();
    return [{ ...sums, gradients }, [gradients.buffer]];
  },
  step: ({ gradients, count, rate }) => tuner.step(gradients, count, rate),
  lora({ words }) {
    const bytes = tuner.lora(JSON.stringify(words));
    return [bytes, [bytes.buffer]];
  },
};

// An answer [value, [buffer, ...]] hands the buffers over instead of copying them.
self.onmessage = async ({ data: { id, name, args } }) => {
  try {
    const out = await calls[name](args);
    if (Array.isArray(out) && out[1]?.[0] instanceof ArrayBuffer) self.postMessage({ id, value: out[0] }, out[1]);
    else self.postMessage({ id, value: out });
  } catch (error) {
    self.postMessage({ id, error: String(error?.message ?? error) });
  }
};
