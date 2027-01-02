import assert from "node:assert/strict";
import test from "node:test";

// Workers that answer as the trainer's would, keeping what they were handed: a worker's gradients are the number of
// utterances it learnt and a 1.
const workers = [];
globalThis.Worker = class {
  constructor() {
    this.calls = [];
    workers.push(this);
  }

  postMessage({ id, name, args }) {
    this.calls.push({ name, args: structuredClone(args) });
    const value = name === "learn"
      ? { loss: 1, labels: 1, seconds: 1, bands: args.picks.map(() => new Uint32Array()), gradients: Float32Array.of(args.picks.length, 1) }
      : undefined;
    queueMicrotask(() => this.onmessage({ data: { id, value } }));
  }

  terminate() {}
};
const { Tuning } = await import("../js/asr-v2-tune.mjs");

const model = new Uint8Array(8);
const utterances = (count) => Array.from({ length: count }, (_, n) => ({ samples: new Int16Array(100 + n), text: "あ" }));
const calls = (name) => workers.map((w) => w.calls.filter((c) => c.name === name).map((c) => c.args));

async function started(options = {}) {
  workers.length = 0;
  return Tuning.start(model, { workers: 3, ...options });
}

test("every worker takes the same step, on the sum of all the workers' gradients", async () => {
  const tuning = await started();
  await tuning.add(utterances(7));
  await tuning.run({ steps: 2, shares: [5] });
  for (const steps of calls("step")) {
    assert.deepEqual(steps.map((s) => [Array.from(s.gradients), s.count]), [[[5, 3], 5], [[5, 3], 5]]);
  }
});

test("a seed gives the same batches, speeds and masks again", async () => {
  const picks = async (seed) => {
    const tuning = await started();
    await tuning.add(utterances(7));
    await tuning.run({ steps: 3, shares: [4], seed });
    return calls("learn").map((learns) => learns.map((l) => l.picks.map(({ number, stream, speed, seed }) => [number, stream, speed, seed])));
  };
  assert.deepEqual(await picks(7), await picks(7));
  assert.notDeepEqual(await picks(7), await picks(8));
});

test("floats reach the workers as 16-bit samples, scaled as recognition scales them", async () => {
  const tuning = await started({ workers: 1 });
  await tuning.add([{ samples: Float32Array.of(-1, 0.5, 1), text: "あ" }]);
  await tuning.run({ steps: 1, shares: [1] });
  assert.deepEqual(Array.from(calls("learn")[0][0].picks[0].samples), [-32768, 16384, 32767]);
});

test("a group with a share of every batch and no utterances is refused before any step", async () => {
  const tuning = await started();
  await tuning.add(utterances(2));
  await assert.rejects(tuning.run({ steps: 1, shares: [1, 1] }));
  assert.deepEqual(calls("learn").flat(), []);
});

test("an utterance without samples or text, or with samples of no known scale, is refused", async () => {
  const tuning = await started();
  for (const u of [{ samples: new Int16Array(0), text: "あ" }, { samples: [0.1, 0.2], text: "あ" }, { samples: new Int16Array(3), text: "" }]) {
    await assert.rejects(tuning.add([u]));
  }
  assert.deepEqual(calls("add").flat(), []);
});

test("an aborted signal stops the run after the step it is in", async () => {
  const tuning = await started();
  await tuning.add(utterances(3));
  const stop = new AbortController();
  const told = [];
  await tuning.run({ steps: 5, shares: [2], signal: stop.signal }, ({ step }) => {
    told.push(step);
    stop.abort();
  });
  assert.deepEqual(told, [1]);
});
