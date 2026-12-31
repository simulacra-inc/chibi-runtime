//! MaAI's v3 small models (github.com/MaAI-Kyoto/MaAI, MIT) of a conversation between a user and a system, every 80 ms:
//! whose turn it is, when a listener says a backchannel such as うん and of which kind, and when the listener nods. The three
//! share a frozen encoder, which runs once for all of them.
mod attention;
pub mod encoder;
pub mod layout;
mod packed;
pub mod trunk;
#[cfg(target_arch = "wasm32")]
mod web;

use chibi_core::fastmath;
use chibi_core::gguf::Gguf;
use chibi_core::layer::Linear;
use chibi_core::ops;

use encoder::{Encoder, STEP, WIDTH};
use layout::KINDS;
use trunk::{Norm, Trunk};

/// The spans of time ahead whose activity the turn model gives: 0-0.24, 0.24-0.72, 0.72-1.44 and 1.44-2.4 s.
const SPANS: usize = 4;

/// The values of one step, of the user first and then of the system where there are two.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frame {
    /// Each one's share of the speech over the next 0.72 s, and from then to 2.4 s.
    pub now: [f32; 2],
    pub future: [f32; 2],
    /// That each one's turn ends, and that each speaks, from 0.72 to 2.4 s from now.
    pub ends: [f32; 2],
    pub speaks: [f32; 2],
    /// That each speaks at present.
    pub voice: [f32; 2],
    /// That the system says a backchannel in 0.5 s, and the share of each kind.
    pub backchannel: f32,
    pub kinds: [f32; KINDS],
    /// That the system nods: small, large, and large after raising the head.
    pub nods: [f32; 3],
}

impl Frame {
    /// The fields one after another.
    pub fn values(&self) -> Vec<f32> {
        [&self.now[..], &self.future, &self.ends, &self.speaks, &self.voice, &[self.backchannel], &self.kinds, &self.nods].concat()
    }
}

pub struct Model<'a> {
    encoder: Encoder<'a>,
    turns: Trunk<'a>,
    states: Linear<'a>,
    voice: Linear<'a>,
    backchannels: Trunk<'a>,
    timing: Linear<'a>,
    kind: (Norm<'a>, Linear<'a>, Linear<'a>),
    nods: Trunk<'a>,
    nod: Linear<'a>,
}

pub struct State {
    encoder: encoder::State,
    trunks: [trunk::State; 3],
}

impl State {
    /// Forgets the conversation.
    pub fn reset(&mut self) {
        self.encoder = encoder::State::new();
        self.trunks.iter_mut().for_each(trunk::State::reset);
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + fastmath::exp(-v))
}

impl<'a> Model<'a> {
    pub fn read(g: &Gguf<'a>) -> Result<Self, String> {
        g.require_layout(layout::ARCH, layout::LAYOUT)?;
        let names = ["vap", "bc_type", "nod"];
        let [vap, bc_type, nod] = names.map(|model| layout::sizes(g, model));
        let sizes = [vap?, bc_type?, nod?];
        let hidden = layout::check(g, std::array::from_fn(|i| (names[i], &sizes[i])))?;
        let trunk = |i: usize| Trunk::read(g, names[i], &sizes[i]);
        Ok(Model {
            encoder: Encoder::read(g)?,
            turns: trunk(0)?,
            states: Linear::read(g, "vap.vap_head", WIDTH, 1 << (2 * SPANS))?,
            voice: Linear::read(g, "vap.va_classifier", WIDTH, 1)?,
            backchannels: trunk(1)?,
            timing: Linear::read(g, "bc_type.bc_head", WIDTH, 1)?,
            kind: (Norm::read(g, "bc_type.bc_cluster_head.0", 3 * WIDTH)?, Linear::read(g, "bc_type.bc_cluster_head.1", 3 * WIDTH, hidden)?,
                   Linear::read(g, "bc_type.bc_cluster_head.4", hidden, KINDS)?),
            nods: trunk(2)?,
            nod: Linear::read(g, "nod.nod_head", WIDTH, 4)?,
        })
    }

    pub fn state(&self) -> State {
        State { encoder: encoder::State::new(), trunks: [self.turns.state(), self.backchannels.state(), self.nods.state()] }
    }

    /// STEP samples of what the user and the system said, 16 kHz.
    pub fn step(&self, state: &mut State, user: &[f32], system: &[f32]) -> Frame {
        self.step_seen(state, user, system, &mut |_, _| ())
    }

    /// `step`, which shows each stage of reference/maai/dump.py to `see`.
    pub fn step_seen(&self, state: &mut State, user: &[f32], system: &[f32], see: &mut impl FnMut(&str, &[f32])) -> Frame {
        assert!(user.len() == STEP && system.len() == STEP);
        let [user, system] = self.encoder.step(&mut state.encoder, [user, system]);
        see("states.user", &user);
        see("states.system", &system);
        let [turns, backchannels, nods] = &mut state.trunks;
        let mut run = |trunk: &Trunk, state: &mut trunk::State, frames: [&[f32]; 2], stages: [&str; 3]| {
            let input = trunk.input(frames);
            see(stages[0], &input);
            let out = trunk.step(state, input);
            see(stages[1], &out.each);
            see(stages[2], &out.both);
            out
        };
        let mut frame = Frame::default();

        let out = run(&self.turns, turns, [&user, &system], ["vap.input", "vap.each", "vap.both"]);
        let mut states = self.states.apply(&out.both);
        ops::softmax(&mut states, 1.0);
        turn(&states, &mut frame);
        let voice = self.voice.apply(&out.each);
        frame.voice = [sigmoid(voice[0]), sigmoid(voice[1])];

        // These two were trained with the one who listens first.
        let out = run(&self.backchannels, backchannels, [&system, &user], ["bc_type.input", "bc_type.each", "bc_type.both"]);
        frame.backchannel = sigmoid(self.timing.apply(&out.both)[0]);
        let (norm, up, kind) = &self.kind;
        let mut z = up.apply(&norm.of(&[out.both, out.each].concat()));
        ops::gelu(&mut z);
        let mut kinds = kind.apply(&z);
        ops::softmax(&mut kinds, 1.0);
        frame.kinds.copy_from_slice(&kinds);

        let out = run(&self.nods, nods, [&system, &user], ["nod.input", "nod.each", "nod.both"]);
        let mut kinds = self.nod.apply(&out.both);
        ops::softmax(&mut kinds, 1.0);
        // The first is that of no nod.
        frame.nods.copy_from_slice(&kinds[1..]);
        frame
    }
}

/// `now`, `future`, `ends` and `speaks` from the probabilities of the states. A state's bits say whether each speaks in each
/// span, the user's in the low bits.
fn turn(states: &[f32], frame: &mut Frame) {
    let mut alone = [0f32; 2];
    for (state, p) in states.iter().enumerate() {
        let speaks = |who: usize, span: usize| (state >> (SPANS * who + span) & 1) as f32;
        for (who, alone) in alone.iter_mut().enumerate() {
            frame.now[who] += p * (speaks(who, 0) + speaks(who, 1));
            frame.future[who] += p * (speaks(who, 2) + speaks(who, 3));
            *alone += p * (2..4).map(|s| speaks(who, s) * (1.0 - speaks(1 - who, s))).sum::<f32>();
        }
    }
    let share = |v: [f32; 2]| v.map(|x| x / (v[0] + v[1] + 1e-5));
    frame.speaks = frame.future.map(|v| v / 2.0);
    frame.now = share(frame.now);
    frame.future = share(frame.future);
    // A turn ends as the other comes to speak alone.
    let [user, system] = share(alone);
    frame.ends = [system, user];
}
