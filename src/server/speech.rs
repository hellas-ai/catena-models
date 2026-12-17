//! Phonon speech synthesis through the shared GPU worker.
use super::{
    api::{self, ServerState},
    engine::{Failure, Job},
};
use axum::{
    Json,
    extract::{
        Path, State,
        rejection::{JsonRejection, PathRejection},
    },
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use catena_models::{
    harness::{
        self, Executor, Speak,
        local::{Loaded, Local},
    },
    phonon::{DEFAULT_MODEL, Layout, Phonon},
};
use serde::Deserialize;
use tokio::sync::oneshot;

pub(super) const MODELS: &[&str] = &[
    DEFAULT_MODEL,
    "gradium/phonon-40m-multilingual",
    "gradium/phonon-40m-en",
    "gradium/phonon-40m-fr",
    "gradium/phonon-40m-de",
    "gradium/phonon-40m-pt",
    "gradium/phonon-40m-es",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ConvertRequest {
    text: String,
    model_id: String,
}

pub(super) async fn convert(
    State(state): State<ServerState>,
    headers: HeaderMap,
    path: Result<Path<String>, PathRejection>,
    body: Result<Json<ConvertRequest>, JsonRejection>,
) -> Response {
    if let Err(status) = api::authorize(&state, &headers) {
        return api::error(
            status,
            "authentication_error",
            "invalid or missing bearer token",
        );
    }
    let Path(voice) = match path {
        Ok(path) => path,
        Err(err) => return api::failure(Failure::invalid(err.body_text())),
    };
    let Json(request) = match body {
        Ok(body) => body,
        Err(err) => return api::failure(Failure::invalid(err.body_text())),
    };
    let voice = voice.trim().to_owned();
    if voice.is_empty() || request.text.trim().is_empty() {
        return api::failure(Failure::invalid("text and voice must not be blank"));
    }
    if !MODELS.contains(&request.model_id.as_str()) {
        return api::failure(Failure::invalid("unknown Phonon model_id"));
    }
    let (output, rx) = oneshot::channel();
    let job = Job::Synthesize {
        text: request.text,
        model_id: request.model_id,
        voice,
        output,
    };
    if let Err(response) = api::try_enqueue(&state, job) {
        return *response;
    }
    match rx.await {
        Ok(Ok(wav)) => wav.into_response(),
        Ok(Err(error)) => api::failure(error),
        Err(_) => api::error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "inference worker is unavailable",
        ),
    }
}

/// The last requested model, loaded once for all of its voices.
#[derive(Default)]
pub(super) struct VoiceCache {
    active: Option<Active>,
}

struct Active {
    model_id: String,
    layout: Layout,
    local: Local,
    phonon: Phonon,
    program: Loaded,
}

impl Active {
    fn open(model_id: String) -> anyhow::Result<Self> {
        let layout = Layout::resolve(&model_id)?;
        let local = Local::new(
            layout.checkpoint(),
            catena_models::model::configured_gpu_dialect()?,
        )?;
        let phonon = Phonon::open(&layout, &local, 0)?;
        let program = local.load(phonon.program())?;
        // Every request passes these, so map them once rather than per request.
        local.prepare(phonon.weights())?;
        Ok(Self {
            model_id,
            layout,
            local,
            phonon,
            program,
        })
    }
}

impl VoiceCache {
    pub(super) fn synthesize(
        &mut self,
        model_id: String,
        voice: String,
        text: &str,
    ) -> Result<String, Failure> {
        if self
            .active
            .as_ref()
            .is_none_or(|active| active.model_id != model_id)
        {
            // Release the previous model's device buffers before loading its replacement.
            self.active = None;
            self.active = Some(Active::open(model_id).map_err(speech_failure)?);
        }
        let Active {
            layout,
            local,
            phonon,
            program,
            ..
        } = self.active.as_ref().expect("Phonon loaded");
        let file = phonon.voice(&voice).map_err(harness_failure)?;
        layout.fetch(file).map_err(speech_failure)?;
        let request = Speak {
            text,
            voice: &voice,
            speed: 1.,
        };
        let plan = phonon.plan(request, local).map_err(harness_failure)?;
        let outputs = local
            .run(
                program,
                &plan,
                &mut Default::default(),
                None,
                &mut |_, _| true,
            )
            .map_err(harness_failure)?;
        let outputs: Vec<_> = outputs
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect();
        let audio = phonon.decode(&outputs).map_err(harness_failure)?;
        Ok(STANDARD.encode(audio.wav_bytes().map_err(speech_failure)?))
    }
}

fn harness_failure(error: harness::Error) -> Failure {
    match error {
        harness::Error::UnknownVoice(_) => Failure::invalid(error.to_string()),
        error => speech_failure(error.into()),
    }
}

fn speech_failure(error: anyhow::Error) -> Failure {
    tracing::error!(error = %format_args!("{error:#}"), "Phonon synthesis failed");
    Failure::internal("Phonon synthesis failed")
}
