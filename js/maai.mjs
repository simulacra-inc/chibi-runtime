// MaAI's v3 small models from the npm package: their build for this browser, the model file, and a Maai that hears one
// conversation 80 ms at a time.
import { modelFile } from "./fetch.mjs";
import { initialised, memoryMB, place, relaxed } from "./load.mjs";

/** MaAI's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export const runtime = async () => relaxed
  ? initialised(await import("../dist/maai/web/relaxed/chibi_maai.js"), new URL("../dist/maai/web/relaxed/chibi_maai_bg.wasm", import.meta.url))
  : initialised(await import("../dist/maai/web/simd/chibi_maai.js"), new URL("../dist/maai/web/simd/chibi_maai_bg.wasm", import.meta.url));

/** The samples of a step, 80 ms at 16 kHz. */
export const STEP = 1280;

// wasm-bindgen would copy 16-bit samples or an ordinary array as they are, 32768 times too loud.
function floats(samples) {
  if (!(samples instanceof Float32Array)) throw new TypeError("the samples of a step are a Float32Array in -1..1, 16 kHz mono");
  return samples;
}

/** One conversation between a user and a system, the side the backchannels and the nods are for. */
export class Maai {
  /** `maai` is the runtime's Maai, and `module` the runtime. */
  constructor(maai, module) {
    this.maai = maai;
    this.module = module;
  }

  /** The next STEP samples of what each said, zeros for one who is muted -> a Frame. */
  step(user, system) {
    const v = this.maai.step(floats(user), floats(system));
    const pair = (at) => ({ user: v[at], system: v[at + 1] });
    return {
      now: pair(0), future: pair(2), ends: pair(4), speaks: pair(6), voice: pair(8),
      backchannel: v[10], kinds: v.slice(11, 19), nods: { short: v[19], long: v[20], raised: v[21] },
    };
  }

  /** Forgets the conversation, for the next one. */
  reset() {
    this.maai.reset();
  }

  /** Frees the models and the conversation. The Maai then takes no more. */
  free() {
    this.maai.free();
  }

  /** The memory of the WebAssembly module, which every Maai of a page shares. */
  get memoryMB() {
    return memoryMB(this.module);
  }
}

/**
 * A Maai of `model`: "maai", a repository on the Hub laid out as the catalog's, or the file's bytes; `options` say where the
 * file comes from.
 */
export async function load(model = "maai", options = {}) {
  const module = await runtime();
  place(module, await modelFile("maai", model, options));
  return new Maai(module.Maai.from_reserved(), module);
}
