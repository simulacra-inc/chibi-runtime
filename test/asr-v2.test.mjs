import assert from "node:assert/strict";
import test from "node:test";
import { Recognizer, load, loraParts } from "../js/asr-v2.mjs";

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

// A LoRA file of one pair, lora_down [1, 2] and lora_up [3, 1], with `header` changed as `change` says.
function loraFile(change = (h) => h) {
  const header = change({
    __metadata__: { model: "chibi-asr-v2", base_version: "0.2.0", base_checkpoint: "ab", scale: "0.5", words: '[{"written":"逆瀬川","readings":[]}]' },
    "joiner.output_linear.lora_down": { dtype: "F16", shape: [1, 2], data_offsets: [0, 4] },
    "joiner.output_linear.lora_up": { dtype: "F16", shape: [3, 1], data_offsets: [4, 10] },
  });
  const head = new TextEncoder().encode(JSON.stringify(header));
  const file = new Uint8Array(8 + head.length + 10);
  new DataView(file.buffer).setBigUint64(0, BigInt(head.length), true);
  file.set(head, 8);
  file.set(new Uint8Array(Uint16Array.of(0x3c00, 0x4000, 0x3800, 0xbc00, 0).buffer), 8 + head.length);
  return file;
}

test("a LoRA file reaches the runtime as its matrices, its values one pair after another, and its words", () => {
  const { parts, words } = loraParts(loraFile());
  assert.deepEqual([parts[0], Array.from(parts[1]), Array.from(parts[2]), ...parts.slice(3)],
                   [["joiner.output_linear"], [1, 2, 3], [0x3c00, 0x4000, 0x3800, 0xbc00, 0], 0.5, "0.2.0", "ab"]);
  assert.deepEqual(words, ["逆瀬川"]);
});

test("a LoRA file of another model, of other types or of matrices that do not pair is refused", () => {
  const broken = [
    (h) => ({ ...h, __metadata__: { ...h.__metadata__, model: "chibi-asr" } }),
    (h) => ({ ...h, "joiner.output_linear.lora_up": { ...h["joiner.output_linear.lora_up"], dtype: "F32" } }),
    (h) => ({ ...h, "joiner.output_linear.lora_up": { ...h["joiner.output_linear.lora_up"], shape: [3, 2] } }),
    (h) => ({ ...h, "joiner.output_linear.lora_up": { ...h["joiner.output_linear.lora_up"], data_offsets: [4, 12] } }),
    (h) => ({ __metadata__: h.__metadata__, "joiner.output_linear.lora_down": h["joiner.output_linear.lora_down"] }),
  ];
  for (const change of broken) assert.throws(() => loraParts(loraFile(change)));
  assert.throws(() => loraParts(loraFile().subarray(0, 20)));
});

test("a LoRA given as anything but its bytes is refused before the model is fetched", async () => {
  for (const lora of ["lora.safetensors", [1, 2], null, new Blob([])]) {
    await assert.rejects(load(new Uint8Array(4), { lora }), TypeError);
  }
});
