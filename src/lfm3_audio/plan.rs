//! Plan construction shared by stateful local sessions and one-shot Compute jobs.
use super::*;

const PROGRESS_BYTES: u64 = 1024;
// Every step declares text, PCM and a single u64 control value.
const STEP_BYTES: u64 = stream::MAX_TEXT_BYTES + stream::MAX_PCM_BYTES + 8;

/// Largest mixed reply the worker can admit at this cadence. The caller
/// decides whether a shorter reply is acceptable before submitting the job.
pub fn reply_limit(max_steps: u64, max_output_bytes: u64, decode_every: u64) -> Option<u64> {
    if !(1..=stream::MAX_EVERY).contains(&decode_every) {
        return None;
    }
    let steps = max_steps.min(max_output_bytes.checked_sub(PROGRESS_BYTES)? / STEP_BYTES);
    // Invert stream_plan's flush steps and reserve the closing position.
    let available = steps.checked_sub(decode_every - 1)?;
    let positions = available.saturating_mul(SLOTS_PER_STEP).checked_sub(1)?;
    Some(positions.min(REPLY_BUDGET))
}

/// A fresh conversation, including all the text and tool history to retain.
/// The reply budget counts mixed generation positions (text and speech).
#[derive(Clone, Copy)]
pub struct ChatRequest<'a> {
    pub messages: &'a [Json],
    pub waveform: Option<&'a [f32]>,
    pub tools: &'a [Json],
    pub seed: u64,
    pub max_positions: u64,
    pub decode_every: u64,
}

impl Voice {
    /// Render one bounded streaming job, without a GPU or retained session state.
    /// Returns the number of input positions including encoded audio.
    pub fn plan_chat(&self, req: ChatRequest<'_>) -> Result<(Plan, u64)> {
        ensure!(
            (1..=REPLY_BUDGET).contains(&req.max_positions),
            "invalid reply budget"
        );
        ensure!(
            (1..=stream::MAX_EVERY).contains(&req.decode_every),
            "invalid decode interval"
        );
        ensure!(
            self.window.len() == 1280,
            "voice checkpoint needs inspection first"
        );
        let turn = TurnPlan {
            voice: self,
            position: 0,
            seed: req.seed,
            budget: req.max_positions,
            slots_per_call: SLOTS_PER_STEP,
        };
        let prompt = turn.chat_prompt(req.messages, req.waveform, req.tools)?;
        let Prefill {
            encode,
            plan,
            reply_start,
        } = turn.prepare(prompt, Task::Chat, None)?;
        let mut plan = turn.stream_plan(encode, plan, req.decode_every);
        plan.keep.clear();
        Ok((plan, reply_start))
    }
}

pub(super) struct Prefill {
    pub encode: Option<Plan>,
    pub plan: Plan,
    pub reply_start: u64,
}

pub(super) struct TurnPlan<'a> {
    pub voice: &'a Voice,
    pub position: u64,
    pub seed: u64,
    pub budget: u64,
    pub slots_per_call: u64,
}

impl TurnPlan<'_> {
    /// The slots kept between replies.
    pub(super) fn held(&self) -> Vec<String> {
        if self.position == 0 {
            Vec::new()
        } else {
            vec![CACHE.into(), HISTORY.into()]
        }
    }

    pub(super) fn chat_prompt<'p>(
        &self,
        messages: &[Json],
        waveform: Option<&'p [f32]>,
        tools: &[Json],
    ) -> Result<Prompt<'p>> {
        let voice = self.voice;
        let mut new = messages;
        if self.position > 0
            && let Some((first, rest)) = new.split_first()
            && first["role"] == "assistant"
        {
            new = rest;
        }
        ensure!(!new.is_empty(), "a turn needs a user or tool message");
        let first = self.position == 0;
        let mut system = json!({"role":"system","content":CHAT_SYSTEM});
        if first && new[0]["role"] == "system" {
            let instruction = new[0]["content"].as_str().context("expected system text")?;
            system["content"] = Json::String(format!("{CHAT_SYSTEM}\n{instruction}"));
            new = &new[1..];
        }
        ensure!(
            new.last()
                .is_some_and(|m| matches!(m["role"].as_str(), Some("user" | "tool"))),
            "a turn must end with a user or tool message"
        );
        for message in new {
            ensure!(
                matches!(message["role"].as_str(), Some("user" | "tool"))
                    || (first && message["role"] == "assistant"),
                "unexpected role in voice turn"
            );
        }
        let rendered = if first {
            let mut all = vec![system];
            all.extend_from_slice(new);
            render_prompt(&voice.tokenizer, &all, tools)?
        } else {
            let mut all = vec![
                system,
                user_audio(),
                json!({"role":"assistant","content":BOUNDARY}),
            ];
            all.extend_from_slice(new);
            let rendered = render_prompt(&voice.tokenizer, &all, tools)?;
            rendered
                .split_once(&format!("{BOUNDARY}<|im_end|>"))
                .context("chat template did not close the assistant turn")?
                .1
                .to_owned()
        };
        ensure!(
            rendered.matches("<|audio|>").count() == usize::from(waveform.is_some()),
            "a turn takes one audio part exactly when it has a waveform"
        );
        let (prefix, suffix) = match rendered.split_once("<|audio|>") {
            Some((front, end)) => (
                voice.encode(front)?,
                voice.encode(&format!("{end}<|mixed_start|>"))?,
            ),
            None => (
                voice.encode(&format!("{rendered}<|mixed_start|>"))?,
                Vec::new(),
            ),
        };
        let prompt = Prompt {
            prefix,
            suffix,
            waveform,
            images: Vec::new(),
        };
        Ok(prompt)
    }

    pub(super) fn prepare(
        &self,
        prompt: Prompt<'_>,
        task: Task,
        mut timings: Option<&mut ReplyTimings>,
    ) -> Result<Prefill> {
        let voice = self.voice;
        let frames = prompt
            .waveform
            .map_or(0, |wave| audio::mel_frame_count(wave.len()) as u64);
        let prompt_len =
            prompt.prefix.len() as u64 + frames.div_ceil(8) + prompt.suffix.len() as u64;
        ensure!(
            self.position + prompt_len + self.budget < CAPACITY,
            "prompt and reply budget exceed the context limit"
        );
        let mel_started = Instant::now();
        let mel = prompt.waveform.map(audio::log_mel).transpose()?;
        if let Some(timings) = timings.as_mut() {
            timings.log_mel = mel_started.elapsed();
        }
        let start = self.position;
        let reply_start = start + prompt_len;
        let images: Vec<String> = prompt.images.iter().map(|(slot, _)| slot.clone()).collect();

        // The audio encoder. A streamed turn runs it in its one plan.
        let mut encode = None;
        if let Some(mel) = mel {
            let mut args = vec![Arg::Input(MEL.into()), Arg::U64(frames)];
            args.extend(voice.weights.encode.iter().cloned());
            let mut keep = self.held();
            keep.extend(images.iter().cloned());
            keep.push(AUDIO.into());
            let plan = Plan {
                inputs: vec![Buffer {
                    name: MEL.into(),
                    data: Data::F32(mel),
                }],
                calls: vec![Call {
                    entry: "lfm3-audio.encode-input".into(),
                    args,
                    bind: vec![Some(AUDIO.into())],
                }],
                keep,
                ..Plan::default()
            };
            encode = Some(plan);
        }

        // The prompt rows and the backbone prefill.
        let table = voice.weights.backbone[0].clone();
        let mut inputs = vec![tokens(PREFIX_TOKENS, &prompt.prefix)];
        let mut calls = Vec::new();
        if start == 0 {
            calls.push(Call {
                entry: "qwen3.init".into(),
                args: vec![Arg::U64(CAPACITY)],
                bind: vec![Some(CACHE.into()), Some(HISTORY.into())],
            });
        }
        let embed = |input: &str, slot: &str| Call {
            entry: "lfm3-audio.prompt-text".into(),
            args: vec![Arg::Input(input.into()), table.clone()],
            bind: vec![Some(slot.into())],
        };
        if prompt.waveform.is_some() {
            inputs.push(tokens(SUFFIX_TOKENS, &prompt.suffix));
            calls.push(embed(PREFIX_TOKENS, PREFIX));
            calls.push(embed(SUFFIX_TOKENS, SUFFIX));
            calls.push(Call {
                entry: "lfm3-audio.prompt-audio".into(),
                args: [PREFIX, AUDIO, SUFFIX].map(|s| Arg::Slot(s.into())).into(),
                bind: vec![Some(PROMPT.into())],
            });
        } else {
            calls.push(embed(PREFIX_TOKENS, PROMPT));
        }
        for (slot, image_start) in &prompt.images {
            calls.push(Call {
                entry: "qwen3.mm-insert-image".into(),
                args: vec![
                    Arg::Slot(PROMPT.into()),
                    Arg::Slot(slot.clone()),
                    Arg::U64(*image_start as u64),
                    Arg::U64(2048),
                ],
                bind: vec![Some(PROMPT.into())],
            });
        }
        let mut args = vec![
            Arg::Slot(PROMPT.into()),
            Arg::Slot(CACHE.into()),
            Arg::Slot(HISTORY.into()),
            Arg::U64(start),
            Arg::U64(CAPACITY),
            Arg::U64(self.budget),
            Arg::U64(task as u64),
        ];
        args.extend(voice.weights.backbone.iter().cloned());
        let mut bind: Vec<_> = STATE.iter().map(|s| Some(s.to_string())).collect();
        bind.push(Some(REPLY_START.into()));
        calls.push(Call {
            entry: "lfm3-audio.prepare".into(),
            args,
            bind,
        });
        inputs.extend(voice.rope_input());
        let mut keep: Vec<String> = STATE.iter().map(|s| s.to_string()).collect();
        keep.push(REPLY_START.into());
        let plan = Plan {
            inputs,
            calls,
            keep,
            ..Plan::default()
        };
        Ok(Prefill {
            encode,
            plan,
            reply_start,
        })
    }

    pub(super) fn stream_plan(&self, encode: Option<Plan>, mut plan: Plan, every: u64) -> Plan {
        if let Some(encode) = encode {
            plan.inputs.splice(0..0, encode.inputs);
            plan.calls.splice(0..0, encode.calls);
        }
        let voice = self.voice;
        let mut args = vec![
            StepArg::Arg(Arg::Slot(REPLY_START.into())),
            StepArg::Arg(Arg::Counter(0)),
        ];
        args.extend(
            [self.slots_per_call, self.budget, CAPACITY, self.seed]
                .map(|n| StepArg::Arg(Arg::U64(n))),
        );
        args.extend(STATE.map(|s| StepArg::Arg(Arg::Slot(s.into()))));
        let weights = &voice.weights;
        args.extend(
            weights
                .backbone
                .iter()
                .chain(&weights.depth)
                .chain(&weights.turn)
                .cloned()
                .map(StepArg::Arg),
        );
        args.extend([
            StepArg::Arg(Arg::U64(every)),
            StepArg::FirstThen {
                first: Arg::Zeroed(32),
                then: Arg::Slot(stream::CURSOR.into()),
            },
            StepArg::Arg(Arg::Input(stream::WINDOW.into())),
        ]);
        args.extend(weights.decode.iter().cloned().map(StepArg::Arg));
        let mut bind: Vec<_> = STATE.iter().map(|s| Some(s.to_string())).collect();
        bind.extend(
            [
                stream::CURSOR,
                stream::TEXT_CHUNK,
                stream::TEXT_LEN,
                stream::PCM,
                stream::PCM_LEN,
                stream::CONTROL,
            ]
            .map(|s| Some(s.to_owned())),
        );
        plan.inputs.push(Buffer {
            name: stream::WINDOW.into(),
            data: Data::F32(voice.window.clone()),
        });
        // After the slots run out, steps only flush held-back samples.
        let max_steps = (self.budget + 1).div_ceil(self.slots_per_call) + every - 1;
        plan.step = Some(Step {
            entry: stream::STREAM.into(),
            args,
            bind,
            stop: Some(Stop {
                slot: stream::CONTROL.into(),
                any_of: vec![1],
            }),
            chunks: vec![
                Chunk {
                    slot: stream::TEXT_CHUNK.into(),
                    len: Some(stream::TEXT_LEN.into()),
                    name: "emitted".into(),
                    format: U64LE.into(),
                    max_bytes: stream::MAX_TEXT_BYTES,
                },
                Chunk {
                    slot: stream::PCM.into(),
                    len: Some(stream::PCM_LEN.into()),
                    name: "audio".into(),
                    format: stream::PCM_FORMAT.into(),
                    max_bytes: stream::MAX_PCM_BYTES,
                },
                Chunk::u64(stream::CONTROL, "control"),
            ],
            max_steps,
        });
        plan.outputs = vec![Output {
            slot: PROGRESS.into(),
            max_bytes: PROGRESS_BYTES,
        }];
        plan.keep = vec![CACHE.into(), HISTORY.into()];
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_reply_limit_accounts_for_flush_and_close() {
        assert_eq!(reply_limit(4096, 4 << 20, 2), Some(247));
        assert_eq!(reply_limit(4096, 17 << 20, 2), Some(REPLY_BUDGET));
        assert_eq!(reply_limit(1, u64::MAX, 1), Some(SLOTS_PER_STEP - 1));
        assert_eq!(reply_limit(1, u64::MAX, 2), None);
        assert_eq!(reply_limit(4096, PROGRESS_BYTES + STEP_BYTES - 1, 1), None);
        assert_eq!(reply_limit(4096, u64::MAX, 0), None);
        assert_eq!(reply_limit(4096, u64::MAX, stream::MAX_EVERY + 1), None);
    }
}
