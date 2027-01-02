//! Compares the native build with the dumps of reference/asr-v2/dump.py: each stage with full context and streaming, then
//! the tokens, the texts and what a stream shows after each chunk, for both modes, every beam width of the model, with and
//! without the words, and with and without the fillers. A stage's difference is the root mean square of the differences over
//! that of PyTorch's values. A dump made with a LoRA holds it as lora.safetensors, which is added into the model file first.
//!
//!   cargo run --release -p chibi-asr-v2 --example check-asr-v2 -- <model.gguf> <dump dir> [--tolerance T] [--speed]
//!
//! With --tolerance it fails when a stage of some utterance is further than T from PyTorch's or a result is not the same.
//! --speed also times recognition, three times over all utterances after one to warm up.
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use chibi_asr_v2::recognize::{Mode, Model, Options};
use chibi_core::npy;
use serde_json::Value;

const RATE: f64 = 16000.0;
/// Samples given to a stream at a time.
const BLOCK: usize = 1600;

/// The worst of a stage over the utterances: the difference as above, and the largest |difference|.
#[derive(Default)]
struct Stage {
    relative: f64,
    most: f64,
    shapes: usize,
}

impl Stage {
    fn add(&mut self, got: &[f32], want: &npy::Array) {
        if got.len() != want.values.len() {
            self.shapes += 1;
            return;
        }
        let (mut difference, mut size) = (0f64, 0f64);
        for (g, w) in got.iter().zip(&want.values) {
            let d = f64::from(*g) - w;
            difference += d * d;
            size += w * w;
            self.most = self.most.max(d.abs());
        }
        self.relative = self.relative.max((difference / size).sqrt());
    }
}

// The words of a dump are written as the vocabulary writes them.
fn as_written(c: &str) -> String {
    c.to_owned()
}

fn options(result: &Value, words: &[String]) -> Options {
    Options {
        beam: result["beam"].as_u64().map(|b| b as usize),
        words: if result["words"] == true { words.to_vec() } else { Vec::new() },
        word_score: result["word_score"].as_f64(),
        fillers: Some(true),
        ..Options::default()
    }
}

/// The tokens of a mode and settings, and what a stream showed after each chunk that its samples completed.
fn run(model: &Rc<Model<'static>>, audio: &[f32], block: usize, mode: Mode, options: &Options) -> (Vec<u32>, Vec<String>) {
    let search = model.search(mode, options, &as_written).unwrap();
    if mode == Mode::Full {
        return (model.recognize(audio, search, &|| 0.0, &mut |_, _| ()).unwrap().0, Vec::new());
    }
    let mut stream = model.stream(search, options.fillers);
    let partial = audio.chunks(block).flat_map(|block| stream.accept(block, &mut |_, _| ()).unwrap()).collect();
    stream.finish(&mut |_, _| ()).unwrap();
    (stream.tokens().to_vec(), partial)
}

fn stages(model: &Rc<Model<'static>>, folder: &Path, audio: &[f32], worst: &mut BTreeMap<String, Stage>) {
    let read = |name: &str| npy::read(&folder.join(format!("{name}.npy"))).unwrap();
    let mut compare = |name: &str, got: &[f32]| worst.entry(name.to_owned()).or_default().add(got, &read(name));
    let greedy = Options { beam: Some(1), ..Options::default() };
    let mut encoded = Vec::new();
    model.recognize(audio, model.search(Mode::Full, &greedy, &as_written).unwrap(), &|| 0.0, &mut |stage, x| {
        compare(stage, x);
        if stage == "encoded" {
            encoded = x.to_vec();
        }
    }).unwrap();
    let mut chunks: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut stream = model.stream(model.search(Mode::Stream, &greedy, &as_written).unwrap(), None);
    let mut see = |stage: &str, x: &[f32]| chunks.entry(format!("stream_{stage}")).or_default().extend(x);
    for block in audio.chunks(BLOCK) {
        stream.accept(block, &mut see).unwrap();
    }
    stream.finish(&mut see).unwrap();
    chunks.iter().for_each(|(name, x)| compare(name, x));
    // The predictor before each token of PyTorch's greedy result, and the joiner on this runtime's frames with those.
    let t = &model.transducer;
    let meta = meta(folder);
    let want = meta["results"].as_array().unwrap().iter().find(|r| r["mode"] == "full" && r["beam"] == 1 && r["words"] == false).unwrap();
    let tokens = tokens(want);
    let predicted: Vec<Vec<f32>> = (0..=tokens.len()).map(|n| t.predict(&t.history(&tokens[..n]))).collect();
    compare("predicted", &predicted.concat());
    let joined = read("joined");
    let frames = t.project_frames(&encoded);
    let logits: Vec<f32> = frames.chunks_exact(t.width()).take(joined.shape[0]).enumerate()
        .flat_map(|(i, frame)| t.join(frame, &t.project_predicted(&predicted[i % predicted.len()]))).collect();
    compare("joined", &logits);
}

fn meta(folder: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(folder.join("meta.json")).unwrap()).unwrap()
}

fn tokens(result: &Value) -> Vec<u32> {
    result["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
}

fn speed(model: &Rc<Model<'static>>, audio: &[Vec<f32>]) {
    let seconds: f64 = audio.iter().map(|a| a.len() as f64 / RATE).sum();
    for (name, mode) in [("full", Mode::Full), ("stream", Mode::Stream)] {
        for beam in model.config.searches.iter().map(|s| s.beam) {
            let mut times: Vec<f64> = (0..4).map(|_| {
                let start = Instant::now();
                audio.iter().for_each(|a| { run(model, a, BLOCK, mode, &Options { beam: Some(beam), ..Options::default() }); });
                start.elapsed().as_secs_f64()
            }).skip(1).collect();
            times.sort_by(f64::total_cmp);
            println!("  {name}, beam {beam}: RTF {:.4}, {:.1} times real time", times[1] / seconds, seconds / times[1]);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tolerance = args.iter().position(|a| a == "--tolerance").map(|i| args[i + 1].parse::<f64>().expect("a number"));
    let bytes = chibi_core::memory::leak_aligned(&std::fs::read(&args[1]).expect("read the GGUF"));
    let lora = Path::new(&args[2]).join("lora.safetensors");
    if lora.exists() {
        let lora = chibi_asr_v2::lora::Lora::read(&std::fs::read(&lora).unwrap()).expect("read the LoRA");
        let start = Instant::now();
        chibi_asr_v2::lora::apply(bytes, &lora).expect("add the LoRA");
        println!("the dump's LoRA added in {:.2} s", start.elapsed().as_secs_f64());
    }
    let file = chibi_core::gguf::read(bytes).expect("read the GGUF");
    let model = Rc::new(Model::new(&file).expect("load the model"));
    let sha = file.str("chibi.checkpoint.sha256").expect("the file's checkpoint");
    let mut folders: Vec<_> = std::fs::read_dir(&args[2]).expect("read the dump dir").map(|e| e.unwrap().path())
        .filter(|p| p.join("meta.json").exists()).collect();
    folders.sort();
    println!("kinds {:?}", model.kinds);

    let mut worst = BTreeMap::new();
    // For each settings, the results with PyTorch's tokens, those also with its texts, and all.
    let mut same: BTreeMap<(String, u64, bool), [usize; 3]> = BTreeMap::new();
    let mut audio = Vec::new();
    for folder in &folders {
        let meta = meta(folder);
        if meta["checkpoint"]["sha256"] != sha {
            panic!("{} was dumped from checkpoint {}, and {} converted from {sha}", folder.display(), meta["checkpoint"]["sha256"], args[1]);
        }
        assert_eq!(meta["lora"] == true, lora.exists(), "{} and the dump's lora.safetensors disagree on a LoRA", folder.display());
        let samples = npy::read(&folder.join("audio.npy")).unwrap().f32s();
        stages(&model, folder, &samples, &mut worst);
        let words: Vec<String> = serde_json::from_value(meta["words"].clone()).unwrap();
        for want in meta["results"].as_array().unwrap() {
            let mode = if want["mode"] == "full" { Mode::Full } else { Mode::Stream };
            let options = options(want, &words);
            let (got, partial) = run(&model, &samples, BLOCK, mode, &options);
            if mode == Mode::Stream && want["beam"] == 1 && options.words.is_empty() {
                for block in [997, samples.len()] {
                    let same = run(&model, &samples, block, mode, &options) == (got.clone(), partial.clone());
                    assert!(same, "{} gives another text when its samples come {block} at a time", folder.display());
                }
            }
            let tokens_agree = got == tokens(want);
            let partials_agree = || {
                let without = Options { fillers: Some(false), ..options.clone() };
                want["partial"] == serde_json::json!(partial)
                    && want["partial_without_fillers"] == serde_json::json!(run(&model, &samples, BLOCK, mode, &without).1)
            };
            let texts_agree = want["text"] == model.text(&got, Some(true)) && want["without_fillers"] == model.text(&got, Some(false))
                && (mode == Mode::Full || partials_agree());
            let count = same.entry((want["mode"].as_str().unwrap().to_owned(), want["beam"].as_u64().unwrap(), want["words"] == true)).or_default();
            for (n, yes) in count.iter_mut().zip([tokens_agree, tokens_agree && texts_agree, true]) {
                *n += usize::from(yes);
            }
            if !tokens_agree {
                println!("{} {} beam {} words {}\n  PyTorch {}\n  here    {}", folder.file_name().unwrap().display(), want["mode"], want["beam"],
                         want["words"], want["text"].as_str().unwrap(), model.text(&got, Some(true)));
            }
        }
        audio.push(samples);
    }
    println!("{} utterances, the worst of each stage: relative difference, largest |difference|", folders.len());
    for (name, s) in &worst {
        let shapes = if s.shapes > 0 { format!(", {} of another shape", s.shapes) } else { String::new() };
        println!("  {name:16} {:.2e} {:.2e}{shapes}", s.relative, s.most);
    }
    println!("the same tokens as PyTorch, and the same texts, each partial one included:");
    let mut sum = [0; 3];
    for ((mode, beam, words), n) in &same {
        println!("  {mode}, beam {beam}{}: {} and {} / {}", if *words { ", words" } else { "" }, n[0], n[1], n[2]);
        sum.iter_mut().zip(n).for_each(|(s, n)| *s += n);
    }
    println!("  all: {} and {} / {}", sum[0], sum[1], sum[2]);
    if args.iter().any(|a| a == "--speed") {
        println!("native speed, the median of three rounds over {:.0} s of audio:", audio.iter().map(Vec::len).sum::<usize>() as f64 / RATE);
        speed(&model, &audio);
    }
    if let Some(tolerance) = tolerance {
        let far = worst.values().filter(|s| s.shapes > 0 || s.relative.is_nan() || s.relative > tolerance).count();
        assert!(far == 0 && sum[1] == sum[2], "{far} stages are further than {tolerance} from PyTorch's, and {} results differ", sum[2] - sum[1]);
    }
}
