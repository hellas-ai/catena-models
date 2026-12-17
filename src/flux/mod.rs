//! FLUX.2 Klein: text encoding, denoising and VAE decoding, as one plan over
//! a program of the image's shape.
pub mod config;
pub mod debug;
pub mod graph;
pub mod preparation;
pub mod text;
pub mod transformer;
pub mod vae;

mod kernels;

use crate::{
    harness::{
        self, Arg, Buffer, Call, Data, Error, Output, Paint, Picture, Plan, Program, Tensor,
        Tensors,
    },
    spec::ModelConfig,
    weights::preparation::Binding,
};
use anyhow::{Context, ensure};
use config::{TransformerConfig, VaeConfig};
use preparation::{Setup, Stage, ordered};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// What a program of the family is built for: the image size and the number
/// of denoising steps, which the schedule fixes at build time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Shape {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
}
impl Shape {
    fn of(request: &Paint<'_>) -> Self {
        Self {
            width: request.width,
            height: request.height,
            steps: request.steps,
        }
    }
    /// Only the shapes in [`SHAPES`] are built.
    fn validate(self) -> harness::Result<()> {
        if SHAPES.contains(&self) {
            return Ok(());
        }
        let Self {
            width,
            height,
            steps,
        } = self;
        Err(Error::ImageShape {
            width,
            height,
            steps,
        })
    }
    /// Latent rows: one per 16x16 pixel patch.
    fn rows(self) -> usize {
        self.width / 16 * (self.height / 16)
    }
}

/// The family: square images of 512, 768 and 1024 pixels at the 4 steps
/// Klein is distilled for. Every executor builds only these.
pub const SHAPES: [Shape; 3] = [square(512), square(768), square(1024)];
const fn square(side: usize) -> Shape {
    Shape {
        width: side,
        height: side,
        steps: 4,
    }
}

/// The plan output holding the decoded image.
pub const OUTPUT: &str = "image";

/// An intermediate tensor a debug plan also returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capture {
    pub name: String,
    pub shape: Vec<usize>,
    pub bf16: bool,
}

/// Each stage's single checkpoint file. A `.index.json` beside it names shards.
const FILES: [&str; 3] = [
    "text_encoder/model.safetensors",
    "transformer/diffusion_pytorch_model.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
];
const ENTRIES: [&str; 3] = ["flux.encode-text", "flux.denoise", "flux.decode-image"];
const RESULTS: [&str; 3] = ["conditioning", "latents", OUTPUT];

pub struct Flux {
    dir: PathBuf,
    text: ModelConfig,
    transformer: TransformerConfig,
    vae: VaeConfig,
    /// Setup and weight arguments of the text, denoise and VAE entries.
    stages: [Setup<Tensor>; 3],
    debug: bool,
}

impl Flux {
    /// Read the snapshot in `dir`; `tensors` describes its weights. With
    /// `debug`, plans also return the intermediate tensors of [`Flux::captures`].
    pub fn open(dir: &Path, tensors: &impl Tensors, debug: bool) -> harness::Result<Self> {
        Ok(Self::build(dir, tensors, debug)?)
    }
    fn build(dir: &Path, tensors: &impl Tensors, debug: bool) -> anyhow::Result<Self> {
        check_snapshot(dir)?;
        let text =
            config::read::<config::TextConfig>(dir.join("text_encoder/config.json"))?.qwen()?;
        let transformer: TransformerConfig = config::read(dir.join("transformer/config.json"))?;
        let vae: VaeConfig = config::read(dir.join("vae/config.json"))?;
        // Argument order does not depend on the shape.
        let denoise = graph::transformer(&transformer, 16, 16, 1, false)?;
        let decode = graph::vae(&vae, 16, 16, false)?;
        let shapes = [
            text::weight_shapes(&text),
            ordered(&denoise.weights, transformer::weight_shapes(&transformer))?,
            ordered(&decode.weights, vae::weight_shapes())?,
        ];
        let mut stages = Vec::new();
        for ((stage, file), shapes) in [Stage::Text, Stage::Denoise, Stage::Vae]
            .into_iter()
            .zip(FILES)
            .zip(shapes)
        {
            let files = Shards::read(dir, file)?;
            stages.push(stage.setup(shapes, |name, shape| {
                let file = files.file(name);
                let dtype = tensors.tensor(file, name, shape)?;
                let tensor = Tensor {
                    file: file.to_owned(),
                    name: name.to_owned(),
                };
                Ok((dtype, tensor))
            })?);
        }
        text::tokenize(dir, "check tokenizer")?;
        Ok(Self {
            dir: dir.to_owned(),
            text,
            transformer,
            vae,
            stages: stages.try_into().ok().expect("three stages"),
            debug,
        })
    }

    /// The family member for `shape`: all three stages and their setup
    /// entries in one program.
    pub fn program(&self, shape: Shape) -> harness::Result<Program> {
        shape.validate()?;
        let Shape {
            width,
            height,
            steps,
        } = shape;
        let text = text::generated_source_with_debug(&self.text, self.debug)?;
        let denoise = graph::transformer(&self.transformer, height, width, steps, self.debug)?;
        let decode = graph::vae(&self.vae, height, width, self.debug)?;
        let source = bundle_stages(
            [text.as_str(), &denoise.source, &decode.source]
                .into_iter()
                .chain(self.stages.iter().map(|s| s.source.as_str())),
        )?;
        Ok(Program {
            source,
            setup: Vec::new(),
        })
    }

    /// One image: each stage's setup (if its weights need casting) runs just
    /// before it, and stages pass results through slots.
    pub fn plan(&self, request: Paint<'_>) -> harness::Result<Plan> {
        let shape = Shape::of(&request);
        shape.validate()?;
        let tokens = text::tokenize(&self.dir, request.prompt)?;
        if tokens.valid == 0 {
            return Err(Error::Usage("empty tokenized prompt"));
        }
        if let Some(&id) = tokens
            .ids
            .iter()
            .find(|&&id| id >= self.text.vocabulary_size as u64)
        {
            return Err(Error::UnknownToken(id));
        }
        let captures = self.stage_captures(shape)?;
        let input = |name: &str| Arg::Input(name.into());
        let slot = |name: &str| Arg::Slot(name.into());
        let stage_args = [
            vec![input("tokens"), Arg::U64(tokens.valid as u64)],
            vec![input("noise"), slot(RESULTS[0])],
            vec![slot(RESULTS[1])],
        ];
        let mut plan = Plan {
            inputs: vec![
                Buffer {
                    name: "noise".into(),
                    data: Data::F32(noise(request.seed, shape)),
                },
                Buffer {
                    name: "tokens".into(),
                    data: Data::U64(tokens.ids),
                },
            ],
            outputs: vec![Output {
                slot: OUTPUT.into(),
                max_bytes: (shape.width * shape.height * 12) as u64,
            }],
            ..Plan::default()
        };
        for (i, (mut args, setup)) in stage_args.into_iter().zip(&self.stages).enumerate() {
            let prepared = |n: usize| format!("{}-{n}", setup.entry);
            if !setup.inputs.is_empty() {
                plan.calls.push(Call {
                    entry: setup.entry.into(),
                    args: setup.inputs.iter().cloned().map(Arg::Tensor).collect(),
                    bind: (0..setup.inputs.len()).map(|n| Some(prepared(n))).collect(),
                });
            }
            args.extend(setup.bindings.iter().map(|binding| match binding {
                Binding::Asset(tensor) => Arg::Tensor(tensor.clone()),
                Binding::Prepared(n) => slot(&prepared(*n)),
            }));
            let mut bind = vec![Some(RESULTS[i].to_owned())];
            bind.extend(captures[i].iter().map(|c| Some(c.name.clone())));
            plan.calls.push(Call {
                entry: ENTRIES[i].into(),
                args,
                bind,
            });
        }
        plan.outputs
            .extend(self.captures(shape)?.into_iter().map(|capture| Output {
                max_bytes: capture.shape.iter().product::<usize>() as u64
                    * if capture.bf16 { 2 } else { 4 },
                slot: capture.name,
            }));
        Ok(plan)
    }

    /// The intermediate tensors a debug plan returns besides the image:
    /// the conditioning, then each stage's captures. None without debug.
    pub fn captures(&self, shape: Shape) -> harness::Result<Vec<Capture>> {
        if !self.debug {
            return Ok(Vec::new());
        }
        let hidden = self.text.hidden_size;
        let mut captures = vec![Capture {
            name: RESULTS[0].into(),
            shape: vec![1, text::SEQUENCE, hidden * text::CAPTURES.len()],
            bf16: true,
        }];
        captures.extend(self.stage_captures(shape)?.into_iter().flatten());
        Ok(captures)
    }
    fn stage_captures(&self, shape: Shape) -> anyhow::Result<[Vec<Capture>; 3]> {
        if !self.debug {
            return Ok(Default::default());
        }
        let Shape {
            width,
            height,
            steps,
        } = shape;
        let program = |p: graph::Program| {
            p.captures
                .into_iter()
                .map(|(name, shape, bf16)| Capture { name, shape, bf16 })
                .collect()
        };
        let text = text::CAPTURES
            .iter()
            .map(|n| Capture {
                name: format!("text_{n}"),
                shape: vec![1, text::SEQUENCE, self.text.hidden_size],
                bf16: true,
            })
            .collect();
        Ok([
            text,
            program(graph::transformer(
                &self.transformer,
                height,
                width,
                steps,
                true,
            )?),
            program(graph::vae(&self.vae, height, width, true)?),
        ])
    }

    /// The image of a plan's outputs.
    pub fn decode(&self, outputs: &[(&str, &[u8])]) -> harness::Result<Picture> {
        let bytes = harness::output(outputs, OUTPUT)?;
        if bytes.is_empty() || !bytes.len().is_multiple_of(12) {
            return Err(Error::InvalidOutput("invalid RGB image"));
        }
        let rgb: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        if !rgb.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidOutput("image contains non-finite pixels"));
        }
        Ok(Picture { rgb })
    }
}

/// The seeded standard-normal latent noise of a `shape` image.
pub fn noise(seed: u64, shape: Shape) -> Vec<f32> {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    (0..shape.rows() * 128)
        .map(|_| StandardNormal.sample(&mut rng))
        .collect()
}

/// Only a distilled Klein pipeline with the Euler flow-matching scheduler that
/// [`schedule`] implements is supported.
fn check_snapshot(dir: &Path) -> anyhow::Result<()> {
    let index: serde_json::Value = config::read(dir.join("model_index.json"))?;
    ensure!(
        index["_class_name"] == "Flux2KleinPipeline" && index["is_distilled"] == true,
        "expected distilled Flux2 Klein snapshot"
    );
    let scheduler: serde_json::Value = config::read(dir.join("scheduler/scheduler_config.json"))?;
    ensure!(
        scheduler["_class_name"] == "FlowMatchEulerDiscreteScheduler"
            && scheduler["use_dynamic_shifting"] == true
            && scheduler["time_shift_type"] == "exponential"
            && scheduler["invert_sigmas"] == false
            && scheduler["shift_terminal"].is_null()
            && scheduler["stochastic_sampling"] == false,
        "unsupported scheduler configuration"
    );
    for key in [
        "use_beta_sigmas",
        "use_exponential_sigmas",
        "use_karras_sigmas",
    ] {
        ensure!(scheduler[key] == false, "unsupported scheduler {key}");
    }
    Ok(())
}

/// Where a component's tensors are stored: its shards, if an index names
/// them, else its single file.
struct Shards {
    single: &'static str,
    index: BTreeMap<String, String>,
}
impl Shards {
    fn read(dir: &Path, single: &'static str) -> anyhow::Result<Self> {
        let index = format!("{single}.index.json");
        if !dir.join(&index).is_file() {
            return Ok(Self {
                single,
                index: BTreeMap::new(),
            });
        }
        let component = single.rsplit_once('/').context("component file")?.0;
        let index: crate::hfhub::SafetensorsIndex = config::read(dir.join(index))?;
        index.shards()?;
        Ok(Self {
            single,
            index: index
                .weight_map
                .into_iter()
                .map(|(name, shard)| (name, format!("{component}/{shard}")))
                .collect(),
        })
    }
    fn file<'a>(&'a self, name: &str) -> &'a str {
        self.index.get(name).map_or(self.single, String::as_str)
    }
}

/// Bundle stage sources into one program. Stages each carry their WMMA
/// helpers: keep one definition, but refuse a stage that gives a shared name
/// a different meaning.
fn bundle_stages<'a>(stages: impl IntoIterator<Item = &'a str>) -> anyhow::Result<String> {
    let mut raw = metacat::theory::RawTheorySet::from_texts(stages)?;
    let mut shared = BTreeMap::new();
    for extension in &mut raw.extensions {
        for (name, arrow) in std::mem::take(&mut extension.arrows) {
            let definition = (arrow.type_maps.clone(), arrow.definition.clone());
            if let Some(previous) =
                shared.insert((extension.theory.clone(), name.clone()), definition.clone())
            {
                ensure!(previous == definition, "conflicting Flux definition {name}");
            } else {
                extension.arrows.insert(name, arrow);
            }
        }
    }
    Ok(graph::bundle(&raw.to_hexpr_text()))
}

/// Diffusers v0.37 Flux2 empirical shift + FlowMatch Euler exponential time shift.
pub fn schedule(image_seq_len: usize, steps: usize) -> Vec<f32> {
    let n = image_seq_len as f64;
    let m200 = 0.00016927 * n + 0.45666666;
    let mu = if image_seq_len > 4300 {
        m200
    } else {
        let m10 = 8.73809524e-5 * n + 1.89833333;
        let a = (m200 - m10) / 190.;
        a * steps as f64 + m200 - 200. * a
    };
    let e = mu.exp();
    let mut sigmas = (0..steps)
        .map(|i| {
            let s = 1. - i as f64 / steps as f64;
            (e / (e + (1. / s - 1.))) as f32
        })
        .collect::<Vec<_>>();
    sigmas.push(0.);
    sigmas
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_is_monotone_and_ends_at_zero() {
        for rows in [256, 1024, 4096, 5000] {
            for steps in [1, 4, 20] {
                let s = schedule(rows, steps);
                assert_eq!(s.len(), steps + 1);
                assert_eq!(s[0], 1.);
                assert_eq!(s[steps], 0.);
                assert!(s.windows(2).all(|w| w[0] > w[1]));
            }
        }
    }

    #[test]
    fn only_declared_shapes_are_built() {
        let shape = |width, height, steps| Shape {
            width,
            height,
            steps,
        };
        assert!(SHAPES.iter().all(|s| s.validate().is_ok()));
        for bad in [shape(512, 512, 8), shape(512, 768, 4), shape(16, 16, 1)] {
            assert!(matches!(
                bad.validate(),
                Err(Error::ImageShape { width, .. }) if width == bad.width
            ));
        }
        assert_eq!(noise(7, shape(32, 48, 1)).len(), 6 * 128);
    }

    /// Every tensor of the fixture is stored as BF16.
    struct Bf16;
    impl Tensors for Bf16 {
        fn tensor(&self, _: &str, _: &str, _: &[usize]) -> anyhow::Result<safetensors::Dtype> {
            Ok(safetensors::Dtype::BF16)
        }
        fn stored(&self, _: &str, _: &str) -> anyhow::Result<crate::harness::Stored> {
            anyhow::bail!("only shapes are known")
        }
    }
    fn fixture(debug: bool) -> Flux {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/flux-klein");
        Flux::open(&dir, &Bf16, debug).unwrap()
    }
    fn paint() -> Paint<'static> {
        Paint {
            prompt: "hi there",
            seed: 42,
            width: 512,
            height: 512,
            steps: 4,
        }
    }

    #[test]
    fn plan_casts_before_each_stage_and_passes_results_in_slots() {
        let flux = fixture(false);
        let plan = flux.plan(paint()).unwrap();
        let entries: Vec<_> = plan.calls.iter().map(|c| c.entry.as_str()).collect();
        assert_eq!(
            entries,
            [
                "flux.setup-text",
                "flux.encode-text",
                "flux.denoise",
                "flux.setup-vae",
                "flux.decode-image"
            ]
        );
        let tensor = |arg: &Arg, file: &str| matches!(arg, Arg::Tensor(t) if t.file == file);
        for (setup, count, file) in [(0, 108, FILES[0]), (3, 142, FILES[2])] {
            let call = &plan.calls[setup];
            assert_eq!((call.args.len(), call.bind.len()), (count, count));
            assert!(call.args.iter().all(|a| tensor(a, file)));
        }
        let [text, denoise, vae] = [1, 2, 4].map(|i| &plan.calls[i]);
        assert_eq!([text, denoise, vae].map(|c| c.args.len()), [300, 171, 143]);
        assert!(tensor(&text.args[2], FILES[0]));
        assert_eq!(text.args[3], Arg::Slot("flux.setup-text-0".into()));
        assert_eq!(denoise.args[1], Arg::Slot("conditioning".into()));
        assert!(denoise.args[2..].iter().all(|a| tensor(a, FILES[1])));
        assert_eq!(vae.args[0], Arg::Slot("latents".into()));
        assert_eq!(vae.bind, [Some(OUTPUT.into())]);
        assert_eq!(
            plan.outputs,
            [Output {
                slot: OUTPUT.into(),
                max_bytes: 512 * 512 * 12
            }]
        );
        assert_eq!(
            plan.inputs[0].data,
            Data::F32(noise(42, Shape::of(&paint())))
        );
        let reseeded = flux
            .plan(Paint {
                seed: 43,
                ..paint()
            })
            .unwrap();
        assert_ne!(plan.inputs[0], reseeded.inputs[0]);
        assert_eq!(plan.calls, reseeded.calls, "the seed is only an input");
        assert!(matches!(
            flux.plan(Paint {
                width: 768,
                ..paint()
            }),
            Err(Error::ImageShape { width: 768, .. })
        ));
    }

    #[test]
    fn debug_plans_return_every_capture() {
        let flux = fixture(true);
        let shape = Shape::of(&paint());
        let plan = flux.plan(paint()).unwrap();
        let captures = flux.captures(shape).unwrap();
        assert_eq!(captures[0].name, "conditioning");
        assert_eq!(&captures[1].name, "text_9");
        let slots: Vec<_> = plan.outputs.iter().map(|o| o.slot.as_str()).collect();
        assert_eq!(slots[0], OUTPUT);
        assert!(
            captures
                .iter()
                .map(|c| c.name.as_str())
                .eq(slots[1..].iter().copied())
        );
        let bound: Vec<_> = plan
            .calls
            .iter()
            .flat_map(|c| c.bind.iter().flatten())
            .collect();
        assert!(captures.iter().all(|c| bound.contains(&&c.name)));
        assert!(fixture(false).captures(shape).unwrap().is_empty());
    }

    #[test]
    fn program_family_builds_each_published_shape() {
        let flux = fixture(false);
        let program = flux.program(SHAPES[0]).unwrap();
        assert!(program.setup.is_empty());
        for entry in ENTRIES.iter().chain(&["flux.setup-text", "flux.setup-vae"]) {
            assert!(program.source.contains(&format!("(def program {entry} :")));
        }
        assert_ne!(program.source, flux.program(SHAPES[1]).unwrap().source);
        assert!(matches!(
            flux.program(Shape {
                steps: 8,
                ..SHAPES[0]
            }),
            Err(Error::ImageShape { steps: 8, .. })
        ));
    }

    #[test]
    fn decode_refuses_malformed_images() {
        let flux = fixture(false);
        let pixel: Vec<u8> = [0.5f32, 0., 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let picture = flux.decode(&[(OUTPUT, &pixel)]).unwrap();
        assert_eq!(picture.rgb, [0.5, 0., 1.]);
        let nan: Vec<u8> = [f32::NAN, 0., 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        for bytes in [&pixel[..8], &nan[..], &[]] {
            assert!(matches!(
                flux.decode(&[(OUTPUT, bytes)]),
                Err(Error::InvalidOutput(_))
            ));
        }
    }

    #[test]
    fn stages_share_identical_definitions_only() {
        let helper = "(def program flux.shared : unit -> unit = identity)";
        assert!(bundle_stages([helper, helper]).is_ok());
        for conflict in [
            "(def program flux.shared : unit -> unit = different)",
            "(def program flux.shared : unit -> other = identity)",
        ] {
            assert!(bundle_stages([helper, conflict]).is_err());
        }
    }
}
