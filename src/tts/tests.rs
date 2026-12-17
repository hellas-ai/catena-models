use super::*;
use crate::harness::Tensors;
use std::io::Cursor;

/// Every tensor is F32 at an aligned offset.
struct F32;
impl Tensors for F32 {
    fn tensor(&self, file: &str, _: &str, _: &[usize]) -> anyhow::Result<safetensors::Dtype> {
        assert_eq!(file, WEIGHTS);
        Ok(safetensors::Dtype::F32)
    }
    /// MMS reads only the offset; the shape is not known here.
    fn stored(&self, _: &str, _: &str) -> anyhow::Result<crate::harness::Stored> {
        Ok(crate::harness::Stored {
            dtype: safetensors::Dtype::F32,
            shape: Vec::new(),
            offset: 512,
        })
    }
}
fn open(debug: bool) -> Mms {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mms-eng");
    Mms::open(&dir, &F32, Sampling::default(), debug).unwrap()
}
fn speak(text: &str) -> Speak<'_> {
    Speak {
        text,
        voice: "default",
        speed: 1.,
    }
}

#[test]
fn setup_prepares_every_weight_once_for_all_utterances() {
    let mms = open(false);
    let [setup] = mms.program().setup.as_slice() else {
        panic!("one setup call")
    };
    assert_eq!(setup.entry, preparation::SETUP_ENTRY);
    assert_eq!(setup.args.len(), 492);
    assert_eq!(setup.bind.len(), bindings().len());
    assert!(
        setup
            .args
            .iter()
            .all(|a| matches!(a, Arg::Tensor(t) if t.file == WEIGHTS))
    );
    let plan = mms.plan(speak("Hello")).unwrap();
    let [synth] = plan.calls.as_slice() else {
        panic!("one synthesis call")
    };
    assert_eq!(synth.entry, "tts.synthesize");
    assert_eq!(synth.args.len(), 7 + setup.bind.len());
    assert!(synth.args[7..].iter().all(|a| matches!(a, Arg::Slot(_))));
    assert_eq!(synth.args[6], Arg::F32Bits(1f32.to_bits()));
    assert_eq!(plan.inputs[0].data, Data::U64(mms.tokens("Hello").unwrap()));
    assert_eq!(plan.outputs.len(), 2);
    let other = mms.plan(speak("Goodbye")).unwrap();
    assert_eq!(plan.calls[0].args[7..], other.calls[0].args[7..]);
    assert_ne!(plan.inputs, other.inputs);
    for request in [
        Speak {
            voice: "other",
            ..speak("Hello")
        },
        Speak {
            speed: f32::NAN,
            ..speak("Hello")
        },
    ] {
        assert!(matches!(mms.plan(request), Err(Error::Usage(_))));
    }
}

#[test]
fn debug_plans_return_the_captures() {
    let plan = open(true).plan(speak("Hello")).unwrap();
    assert_eq!(plan.calls[0].entry, "tts.synthesize-debug");
    let slots: Vec<_> = plan.outputs.iter().map(|o| o.slot.as_str()).collect();
    assert_eq!(slots[2..], CAPTURES.map(|(name, _)| name));
    assert_eq!(plan.calls[0].bind.len(), 2 + CAPTURES.len());
}

fn outputs(samples: &[f32], count: u64, status: u64) -> [Vec<u8>; 2] {
    let mut waveform = vec![0u8; MAX_SAMPLES * 4];
    for (slot, sample) in waveform.as_chunks_mut::<4>().0.iter_mut().zip(samples) {
        slot.copy_from_slice(&sample.to_le_bytes());
    }
    [
        [count.to_le_bytes(), status.to_le_bytes()].concat(),
        waveform,
    ]
}
fn decode(mms: &Mms, [result, waveform]: &[Vec<u8>; 2]) -> harness::Result<Audio> {
    mms.decode(&[(RESULT, result), (WAVEFORM, waveform)])
}

#[test]
fn only_valid_samples_enter_the_wav() {
    let mms = open(false);
    let audio = decode(&mms, &outputs(&[-2., 0., 0.5, 2.], 4, 0)).unwrap();
    let mut wav = hound::WavReader::new(Cursor::new(audio.wav_bytes().unwrap())).unwrap();
    assert_eq!((wav.spec().channels, wav.spec().sample_rate), (1, 16000));
    assert_eq!(
        wav.samples::<i16>().map(Result::unwrap).collect::<Vec<_>>(),
        [-32767, 0, 16384, 32767]
    );
    for invalid in [
        outputs(&[], 0, 0),
        outputs(&[], MAX_SAMPLES as u64 + 1, 0),
        outputs(&[0.], 1, 1),
        outputs(&[f32::NAN], 1, 0),
    ] {
        assert!(matches!(
            decode(&mms, &invalid),
            Err(Error::InvalidOutput(_))
        ));
    }
}
