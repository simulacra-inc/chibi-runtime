//! Compares the trainer with reference/asr-v2/gradients.py: for each utterance heard whole and as a stream, the loss and
//! the gradients of the LoRA's matrices, the trainer computing every node of the lattice (no band, `least` 0) on the
//! samples as they were read, with no change of speed and no mask. A tensor's difference is the root mean square of the
//! differences over that of PyTorch's values.
//!
//!   cargo run --release -p chibi-asr-v2-tune --example check-asr-v2-tune -- <model.gguf> <gradients dir> [--tolerance T]
//!
//! With --tolerance it fails when a loss or a tensor of some utterance is further than T from PyTorch's.
use std::path::Path;

use chibi_asr_v2::lora::{self, Lora};
use chibi_asr_v2_tune::trainer::Trainer;
use chibi_core::npy;

fn relative(got: &[f32], want: &[f64]) -> f64 {
    let (d, size) = got.iter().zip(want).fold((0f64, 0f64), |(d, s), (g, w)| (d + (f64::from(*g) - w).powi(2), s + w * w));
    (d / size).sqrt()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tolerance = args.iter().position(|a| a == "--tolerance").map(|i| args[i + 1].parse::<f64>().expect("a number"));
    let bytes = chibi_core::memory::leak_aligned(&std::fs::read(&args[1]).expect("read the GGUF"));
    let g = chibi_core::gguf::read(bytes).expect("read the GGUF");
    let dir = Path::new(&args[2]);
    let lora = Lora::read(&std::fs::read(dir.join("lora.safetensors")).expect("read the LoRA")).expect("read the LoRA");
    assert_eq!(lora::identity(&g), (lora.base_version.clone(), lora.base_checkpoint.clone()), "the LoRA is of another model file");
    let stacks = chibi_asr_v2::config::Config::read(&g).unwrap().network.stacks.len();
    let from = lora.pairs.iter().filter_map(|p| p.matrix.strip_prefix("encoder.encoders.")?.split('.').next()?.parse().ok()).min().unwrap_or(stacks);
    let mut trainer = Trainer::new(&g, lora.pairs[0].rank, lora.scale, from).expect("load the model");
    trainer.store.put(&lora.pairs).expect("put the LoRA's values");
    trainer.transducer.least = 0.0;

    let mut folders: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.join("loss.npy").exists()).collect();
    folders.sort();
    let mut worst = 0f64;
    println!("utterance: loss of PyTorch and here, the encoder's output's difference, and the largest of all with what it is");
    for folder in &folders {
        let read = |name: &str| npy::read(&folder.join(format!("{name}.npy"))).unwrap();
        let stream = folder.to_string_lossy().ends_with("-stream");
        let samples = read("samples").f32s();
        let labels = read("labels").u32s();
        let feats = trainer.listen(&samples, stream);
        let heard = trainer.hear(&feats, stream);
        let encoded = read("encoded").values;
        let got = trainer.encoded(&heard);
        assert_eq!(got.len(), encoded.len(), "the encoder's output has {} values here and {} in PyTorch's", got.len(), encoded.len());
        let mut far = (relative(&got, &encoded), "the encoder's output".to_owned());
        let loss = trainer.learn(&heard, &labels, None).expect("learn");
        let want = read("loss").values[0];
        if ((loss.value - want) / want).abs() > far.0 {
            far = (((loss.value - want) / want).abs(), "the loss".to_owned());
        }
        let gradients = trainer.store.take_gradients();
        let mut at = 0;
        for p in trainer.store.lows() {
            let got = &gradients[at..at + p.g.len()];
            at += p.g.len();
            let want = read(&p.name).values;
            assert_eq!(got.len(), want.len(), "{} has {} values here and {} in PyTorch's", p.name, got.len(), want.len());
            let relative = relative(got, &want);
            if !(relative <= far.0) {
                far = (relative, p.name.clone());
            }
        }
        println!("  {}: {want:.5} {:.5}, {:.2e}, {:.2e} {}", folder.file_name().unwrap().display(), loss.value, relative(&got, &encoded), far.0, far.1);
        worst = if far.0.is_nan() { f64::NAN } else { worst.max(far.0) };
    }
    println!("{} utterances, the worst difference {worst:.2e}", folders.len());
    if let Some(tolerance) = tolerance {
        assert!(worst <= tolerance, "a loss or a gradient is further than {tolerance} from PyTorch's");
    }
}
