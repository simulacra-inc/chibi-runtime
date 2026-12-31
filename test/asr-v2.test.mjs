import assert from "node:assert/strict";
import test from "node:test";
import { Recognizer } from "../js/asr-v2.mjs";

// A runtime that writes the samples it was given.
const recognizer = new Recognizer({
  recognize: (samples, ...settings) => JSON.stringify({ text: Array.from(samples).join(" "), tokens: [], time: {}, settings }),
  stream: () => ({ accept: (samples) => [Array.from(samples).join(" ")] }),
});

test("16-bit samples reach the runtime in -1..1, and floats as they are", () => {
  const whole = Int16Array.of(-32768, 0, 16384);
  assert.equal(recognizer.recognize(whole).text, "-1 0 0.5");
  assert.deepEqual(recognizer.stream().accept(whole), ["-1 0 0.5"]);
  assert.equal(recognizer.recognize(Float32Array.of(-1, 0, 0.5)).text, "-1 0 0.5");
});

test("samples whose scale is unknown are refused", () => {
  for (const samples of [[1, 2], Float64Array.of(0.5), Uint8Array.of(1), new ArrayBuffer(4), undefined]) {
    assert.throws(() => recognizer.recognize(samples), TypeError);
    assert.throws(() => recognizer.stream().accept(samples), TypeError);
  }
});

test("settings the runtime would take for others are refused", () => {
  for (const options of [{ beam: 2.5 }, { beam: 0 }, { beam: -1 }, { beam: "8" }, { words: "逆瀬川" }, { words: [1] }, { words: null }]) {
    assert.throws(() => recognizer.recognize(new Float32Array(1), options));
    assert.throws(() => recognizer.stream(options));
  }
});
