import assert from "node:assert/strict";
import test from "node:test";
import { Maai, STEP } from "../js/maai.mjs";

// A runtime whose 22 values are their own places.
const maai = new Maai({ step: () => Float32Array.from({ length: 22 }, (_, i) => i) });
const silence = new Float32Array(STEP);

test("the runtime's values reach the fields of a Frame in their order, the user's first", () => {
  const frame = maai.step(silence, silence);
  const pairs = [frame.now, frame.future, frame.ends, frame.speaks, frame.voice].flatMap((p) => [p.user, p.system]);
  const values = [...pairs, frame.backchannel, ...frame.kinds, frame.nods.short, frame.nods.long, frame.nods.raised];
  assert.deepEqual(values, Array.from({ length: 22 }, (_, i) => i));
});

test("samples whose scale is unknown are refused on either side", () => {
  for (const samples of [new Int16Array(STEP), new Float64Array(STEP), Array(STEP).fill(0), new ArrayBuffer(4 * STEP), undefined]) {
    assert.throws(() => maai.step(samples, silence), TypeError);
    assert.throws(() => maai.step(silence, samples), TypeError);
  }
});
