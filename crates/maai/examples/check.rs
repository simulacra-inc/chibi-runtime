//! Compares the native build with the dumps of reference/maai/dump.py, step by step: each stage, then every value of the
//! frames, of the conversation as spoken and with the stretches of silence. A stage's difference is the root mean square of
//! the differences over that of PyTorch's values.
//!
//!   cargo run --release -p chibi-maai --example check-maai -- <model.gguf> <dump dir> [--tolerance T] [--speed]
//!
//! With --tolerance it fails when a value of a frame is further than T from PyTorch's. --speed also times the steps, without
//! looking at the stages.
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use chibi_core::npy;
use chibi_maai::encoder::{FRAMES, STEP, WIDTH};
use chibi_maai::{Frame, Model};
use serde_json::Value;

/// The values of a Frame by the names of its fields.
const VALUES: [&str; 22] = ["now.user", "now.system", "future.user", "future.system", "ends.user", "ends.system", "speaks.user",
    "speaks.system", "voice.user", "voice.system", "backchannel", "kinds.0", "kinds.1", "kinds.2", "kinds.3", "kinds.4", "kinds.5",
    "kinds.6", "kinds.7", "nods.short", "nods.long", "nods.raised"];

fn relative(got: &[f32], want: &[f32], name: &str) -> (f64, f32) {
    assert_eq!(got.len(), want.len(), "{name} has another number of values");
    let square = |v: f32| f64::from(v) * f64::from(v);
    let difference: f64 = got.iter().zip(want).map(|(g, w)| square(g - w)).sum();
    let size: f64 = want.iter().map(|w| square(*w)).sum();
    ((difference / size).sqrt(), got.iter().zip(want).fold(0f32, |m, (g, w)| m.max((g - w).abs())))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tolerance = args.iter().position(|a| a == "--tolerance").map(|i| args[i + 1].parse::<f32>().expect("a number"));
    let bytes = chibi_core::memory::leak_aligned(&std::fs::read(&args[1]).expect("read the GGUF"));
    let file = chibi_core::gguf::read(bytes).expect("read the GGUF");
    let model = Model::read(&file).expect("load the model");
    let sha = file.str("chibi.checkpoint.sha256").expect("the file's checkpoint");
    let mut worst = 0f32;
    for part in ["spoken", "muted"] {
        let folder = Path::new(&args[2]).join(part);
        let read = |name: &str| npy::read(&folder.join(format!("{name}.npy"))).unwrap().f32s();
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(folder.join("meta.json")).unwrap()).unwrap();
        if meta["checkpoint"]["sha256"] != sha {
            panic!("{} was dumped from checkpoint {}, and {} converted from {sha}", folder.display(), meta["checkpoint"]["sha256"], args[1]);
        }
        let (user, system) = (read("user"), read("system"));
        let steps = || user.chunks_exact(STEP).zip(system.chunks_exact(STEP));
        let mut state = model.state();
        let mut stages: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let frames: Vec<Frame> = steps().enumerate().map(|(t, (u, s))| {
            model.step_seen(&mut state, u, s, &mut |stage, x| {
                // A model reads some of the encoder's frames again; the first step's are zeros up to its 7.
                let new = if !stage.starts_with("states") { 0 } else if t == 0 { FRAMES - 7 } else { FRAMES - 8 };
                stages.entry(stage.to_owned()).or_default().extend(&x[new * WIDTH..]);
            })
        }).collect();
        println!("{part}, {} steps; of each stage the relative difference and the largest |difference|", frames.len());
        for (name, got) in &stages {
            let (relative, most) = relative(got, &read(name), name);
            println!("  {name:14} {relative:.2e} {most:.2e}");
        }
        println!("  of each value the largest |difference| and the mean");
        let want = read("frames");
        for (i, name) in VALUES.iter().enumerate() {
            let differences: Vec<f32> = frames.iter().zip(want.chunks_exact(VALUES.len())).map(|(f, w)| (f.values()[i] - w[i]).abs()).collect();
            // A NaN must not pass as no difference.
            let most = differences.iter().fold(0f32, |m, d| if d.is_nan() || *d > m { *d } else { m });
            println!("  {name:14} {most:.6} {:.6}", differences.iter().sum::<f32>() / differences.len() as f32);
            worst = if most.is_nan() { most } else { worst.max(most) };
        }
        // A stream that starts again after another gives the same, bit for bit.
        state.reset();
        let again: Vec<Frame> = steps().take(400).map(|(u, s)| model.step(&mut state, u, s)).collect();
        assert!(again[..] == frames[..again.len()], "after a reset the frames are others");
        if args.iter().any(|a| a == "--speed") {
            state.reset();
            let mut times: Vec<f64> = steps().map(|(u, s)| {
                let start = Instant::now();
                std::hint::black_box(model.step(&mut state, u, s));
                start.elapsed().as_secs_f64() * 1e3
            }).collect();
            times.sort_by(f64::total_cmp);
            println!("  native, ms a step: median {:.2}, p99 {:.2}, most {:.2}", times[times.len() / 2], times[times.len() * 99 / 100], times[times.len() - 1]);
        }
    }
    println!("the largest |difference| of a value: {worst:.6}");
    if let Some(tolerance) = tolerance {
        assert!(worst <= tolerance, "that is over {tolerance}");
    }
}
