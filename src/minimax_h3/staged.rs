use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use catena_lang::runtime::{Artifact, Runtime, Value};
use serde::Deserialize;

use super::Component;

#[derive(Deserialize)]
pub(super) struct Entry {
    pub program: String,
    pub group: Option<String>,
    // Bare inputs move out of their slot. '&' borrows memory or copies scalars.
    // '?slot' supplies a fallback buffer at the edges of a tiled graph.
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub outputs: Vec<String>,
    #[serde(default)]
    pub clear: Vec<String>,
    #[serde(default)]
    pub moves: Vec<[String; 2]>,
}

#[derive(Deserialize)]
pub(super) struct Graph {
    pub entries: Vec<Entry>,
    pub outputs: Vec<String>,
    #[serde(default)]
    pub resident_groups: Vec<String>,
}

type State = HashMap<String, Value<'static>>;

// Indexed slots hold tables or tiles. Hex supplies their indices as scalar
// state, just as it supplies the next entry and checkpoint instance.
fn slot(state: &State, descriptor: &str) -> Result<String> {
    if let Some((name, index)) = descriptor.split_once('/') {
        let Some(Value::U64(index)) = state.get(index) else {
            bail!("missing graph slot index {index}");
        };
        Ok(format!("{name}/{index}"))
    } else {
        Ok(descriptor.to_owned())
    }
}

impl Graph {
    pub(super) fn run(
        &self,
        artifact: &Artifact,
        component: &mut Component<'_>,
        runtime: &Runtime,
        inputs: impl IntoIterator<Item = (&'static str, Value<'static>)>,
        mut yield_batch: impl FnMut(Value<'static>) -> Result<()>,
    ) -> Result<Vec<Value<'static>>> {
        let mut state: State = inputs
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        let (mut next, mut instance) = (1, 0);
        while next != 0 {
            let entry = self
                .entries
                .get(next - 1)
                .context("invalid Hex continuation")?;
            state.insert("instance".into(), Value::U64(instance));
            let mut args = Vec::with_capacity(entry.inputs.len());
            // Extract owned inputs first so the remaining state can be borrowed.
            for input in &entry.inputs {
                if input.starts_with('&') {
                    args.push(None);
                } else {
                    let key = slot(&state, input)?;
                    let value = state
                        .remove(&key)
                        .with_context(|| format!("missing graph input {key}"))?;
                    args.push(Some(value));
                }
            }
            let args = entry
                .inputs
                .iter()
                .zip(args)
                .map(|(input, value)| {
                    if let Some(value) = value {
                        return Ok(value);
                    }
                    let input = &input[1..];
                    let (descriptor, fallback) = input.split_once('?').unwrap_or((input, ""));
                    let key = slot(&state, descriptor)?;
                    match state.get(&key).or_else(|| state.get(fallback)) {
                        Some(Value::MemOwn(buffer)) => Ok(buffer.as_ref().into()),
                        Some(Value::U64(n)) => Ok(Value::U64(*n)),
                        Some(Value::F32(n)) => Ok(Value::F32(*n)),
                        _ => bail!("missing graph input {key}"),
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let values = component.call(
                runtime,
                artifact,
                &entry.program,
                entry.group.as_deref().map(|group| (group, instance)),
                args,
            )?;
            let mut values = values.into_iter();
            let (Some(Value::U64(entry_id)), Some(Value::U64(weight_instance))) =
                (values.next(), values.next())
            else {
                bail!("{} did not return a Hex continuation", entry.program);
            };
            next = usize::try_from(entry_id)?;
            instance = weight_instance;
            ensure!(
                values.len() == entry.outputs.len(),
                "{} returned the wrong number of values",
                entry.program
            );
            let outputs = entry
                .outputs
                .iter()
                .map(|output| slot(&state, output))
                .collect::<Result<Vec<_>>>()?;
            for [source, target] in &entry.moves {
                let target = slot(&state, target)?;
                let value = state
                    .remove(source)
                    .with_context(|| format!("missing graph input {source}"))?;
                state.insert(target, value);
            }
            for key in &entry.clear {
                if let Some(prefix) = key.strip_suffix('/') {
                    state.retain(|name, _| {
                        name.split_once('/')
                            .is_none_or(|(group, _)| group != prefix)
                    });
                } else {
                    state.remove(key);
                }
            }
            for (key, value) in outputs.into_iter().zip(values) {
                if key == "yield" {
                    yield_batch(value)?;
                } else {
                    state.insert(key, value);
                }
            }
        }

        self.outputs
            .iter()
            .map(|key| {
                state
                    .remove(key)
                    .with_context(|| format!("missing graph output {key}"))
            })
            .collect()
    }
}
