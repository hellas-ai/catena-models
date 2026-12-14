//! Runtime model configuration and GGUF tensor ABI.

use anyhow::{Context, Result, ensure};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArchitecture {
    Qwen3Dense,
    Lfm3,
    Qwen35Dense,
    Qwen35Moe,
    Qwen4Moe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    FullAttention,
    LinearAttention,
    Convolution,
    SlidingAttention,
}

/// Layer metadata specific to the LFM3 text operator stack.
#[derive(Debug, Clone, PartialEq)]
pub struct Lfm3Config {
    /// Full attention is bidirectional for d1; sliding attention stays causal.
    pub causal_attention: bool,
    pub kv_heads: Vec<usize>,
    pub sliding_layers: Vec<bool>,
    pub sliding_window: usize,
    pub sliding_rope_theta: f32,
    pub conv_kernel: usize,
}

/// Text-only Qwen4 metadata from the safetensors config.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct Qwen4Config {
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub split_ngram_parts: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub ngram_vocab_size_base: usize,
    #[serde(skip)]
    pub stop_token_ids: Vec<u64>,
}

impl Qwen4Config {
    pub(crate) fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub(crate) fn ple_layer(&self, layers: usize) -> Option<usize> {
        self.ple_layer_ids
            .first()
            .copied()
            .filter(|&id| id <= layers)
            .map(|id| id - 1)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub model_name: Option<String>,
    pub lfm3: Option<Lfm3Config>,
    pub qwen4: Option<Qwen4Config>,
    pub architecture: ModelArchitecture,
    pub vocabulary_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_nextn_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_dimension_count: usize,
    pub mrope_sections: [usize; 3],
    pub num_experts: usize,
    pub experts_per_token: usize,
    pub shared_expert_intermediate_size: Option<usize>,
    pub full_attention_interval: Option<usize>,
    pub linear_conv_kernel: Option<usize>,
    pub linear_state_size: Option<usize>,
    pub linear_group_count: Option<usize>,
    pub linear_time_step_rank: Option<usize>,
    pub linear_inner_size: Option<usize>,
    pub output_weight_tied: bool,
    pub eos_token_id: Option<u64>,
}

impl ModelConfig {
    pub fn is_qwen35(&self) -> bool {
        matches!(
            self.architecture,
            ModelArchitecture::Qwen35Dense | ModelArchitecture::Qwen35Moe
        )
    }

    pub fn is_dense(&self) -> bool {
        matches!(
            self.architecture,
            ModelArchitecture::Lfm3
                | ModelArchitecture::Qwen3Dense
                | ModelArchitecture::Qwen35Dense
        )
    }

    pub fn qwen3_0_6b() -> Self {
        Self {
            lfm3: None,
            qwen4: None,
            model_name: Some("Qwen3-0.6B".into()),
            architecture: ModelArchitecture::Qwen3Dense,
            vocabulary_size: 151_936,
            hidden_size: 1_024,
            intermediate_size: 3_072,
            num_layers: 28,
            num_nextn_layers: 0,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            max_position_embeddings: 40_960,
            rms_norm_eps: 1.0e-6,
            rope_theta: 1_000_000.0,
            rope_dimension_count: 128,
            mrope_sections: [0; 3],
            num_experts: 0,
            experts_per_token: 0,
            shared_expert_intermediate_size: None,
            full_attention_interval: None,
            linear_conv_kernel: None,
            linear_state_size: None,
            linear_group_count: None,
            linear_time_step_rank: None,
            linear_inner_size: None,
            output_weight_tied: true,
            eos_token_id: Some(151_643),
        }
    }

    pub fn qwen3_1_7b() -> Self {
        let mut config = Self::qwen3_0_6b();
        config.model_name = Some("Qwen3-1.7B".into());
        config.hidden_size = 2_048;
        config.intermediate_size = 6_144;
        config
    }

    pub fn qwen35_0_8b() -> Self {
        Self {
            lfm3: None,
            qwen4: None,
            model_name: Some("Qwen3.5-0.8B".into()),
            architecture: ModelArchitecture::Qwen35Dense,
            vocabulary_size: 248_320,
            hidden_size: 1_024,
            intermediate_size: 3_584,
            num_layers: 24,
            num_nextn_layers: 0,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 256,
            max_position_embeddings: 262_144,
            rms_norm_eps: 1.0e-6,
            rope_theta: 10_000_000.0,
            rope_dimension_count: 64,
            mrope_sections: [11, 11, 10],
            num_experts: 0,
            experts_per_token: 0,
            shared_expert_intermediate_size: None,
            full_attention_interval: Some(4),
            linear_conv_kernel: Some(4),
            linear_state_size: Some(128),
            linear_group_count: Some(16),
            linear_time_step_rank: Some(16),
            linear_inner_size: Some(2_048),
            output_weight_tied: true,
            eos_token_id: Some(248_044),
        }
    }

    pub fn qwen36_35b_a3b() -> Self {
        Self {
            lfm3: None,
            qwen4: None,
            model_name: Some("Qwen3.6-35B-A3B".into()),
            architecture: ModelArchitecture::Qwen35Moe,
            vocabulary_size: 248_320,
            hidden_size: 2_048,
            intermediate_size: 512,
            num_layers: 40,
            num_nextn_layers: 0,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            max_position_embeddings: 262_144,
            rms_norm_eps: 1.0e-6,
            rope_theta: 10_000_000.0,
            rope_dimension_count: 64,
            mrope_sections: [11, 11, 10],
            num_experts: 256,
            experts_per_token: 8,
            shared_expert_intermediate_size: Some(512),
            full_attention_interval: Some(4),
            linear_conv_kernel: Some(4),
            linear_state_size: Some(128),
            linear_group_count: Some(16),
            linear_time_step_rank: Some(32),
            linear_inner_size: Some(4_096),
            output_weight_tied: false,
            eos_token_id: Some(248_044),
        }
    }

    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("vocabulary size", self.vocabulary_size),
            ("hidden size", self.hidden_size),
            ("intermediate size", self.intermediate_size),
            ("layer count", self.num_layers),
            ("attention heads", self.num_attention_heads),
            ("KV heads", self.num_key_value_heads),
            ("head dimension", self.head_dim),
            ("context length", self.max_position_embeddings),
        ] {
            ensure!(value > 0, "GGUF {name} must be non-zero");
        }
        ensure!(
            self.num_attention_heads
                .is_multiple_of(self.num_key_value_heads),
            "attention head count must be divisible by KV head count"
        );
        match self.architecture {
            ModelArchitecture::Lfm3
            | ModelArchitecture::Qwen3Dense
            | ModelArchitecture::Qwen35Dense => ensure!(
                self.num_experts == 0 && self.experts_per_token == 0,
                "dense model metadata must not define routed experts"
            ),
            ModelArchitecture::Qwen35Moe | ModelArchitecture::Qwen4Moe => {
                ensure!(self.num_experts > 0, "GGUF expert count must be non-zero");
                ensure!(
                    self.experts_per_token > 0,
                    "GGUF experts used must be non-zero"
                );
                ensure!(
                    self.experts_per_token <= self.num_experts,
                    "experts used exceeds expert count"
                );
            }
        }
        ensure!(
            self.rope_dimension_count > 0 && self.rope_dimension_count <= self.head_dim,
            "rotary dimension must be within the attention head"
        );
        if self.architecture == ModelArchitecture::Lfm3 {
            let l = self
                .lfm3
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing LFM3 layer metadata"))?;
            ensure!(
                l.kv_heads.len() == self.num_layers && l.sliding_layers.len() == self.num_layers,
                "LFM3 layer metadata length mismatch"
            );
            ensure!(
                l.conv_kernel > 1
                    && l.sliding_window > 0
                    && l.sliding_rope_theta.is_finite()
                    && l.sliding_rope_theta > 0.0,
                "invalid LFM3 convolution/window/RoPE parameters"
            );
            for (&heads, &sliding) in l.kv_heads.iter().zip(&l.sliding_layers) {
                ensure!(
                    (heads == 0 && !sliding)
                        || (heads > 0 && self.num_attention_heads.is_multiple_of(heads)),
                    "invalid LFM3 attention layer"
                );
            }
        }
        if self.is_qwen35() || self.qwen4.is_some() {
            for (name, value) in [
                ("full-attention interval", self.full_attention_interval),
                ("linear convolution kernel", self.linear_conv_kernel),
                ("linear state size", self.linear_state_size),
                ("linear group count", self.linear_group_count),
                ("linear time-step rank", self.linear_time_step_rank),
                ("linear inner size", self.linear_inner_size),
            ] {
                ensure!(value.is_some_and(|v| v > 0), "GGUF is missing {name}");
            }
            if matches!(
                self.architecture,
                ModelArchitecture::Qwen35Moe | ModelArchitecture::Qwen4Moe
            ) {
                ensure!(
                    self.shared_expert_intermediate_size.is_some_and(|v| v > 0),
                    "GGUF is missing shared expert size"
                );
            }
            ensure!(
                self.linear_inner_size
                    .unwrap()
                    .is_multiple_of(self.linear_time_step_rank.unwrap()),
                "linear inner size must be divisible by the value-head count"
            );
        }
        ensure!(
            (self.architecture == ModelArchitecture::Qwen4Moe) == self.qwen4.is_some(),
            "Qwen4 model requires Qwen4 metadata"
        );
        if let Some(q) = &self.qwen4 {
            ensure!(
                self.full_attention_interval
                    .is_some_and(|interval| interval >= 2)
                    && self.linear_state_size == Some(128)
                    && self.linear_value_head_size() == Some(128),
                "unsupported Qwen4 hybrid attention layout"
            );
            ensure!(
                q.hc_count == 4
                    && q.hc_lowrank > 0
                    && q.hc_lowrank.is_multiple_of(16)
                    && q.indexer_n_heads > 0
                    && q.indexer_kv_heads == 1
                    && q.indexer_head_dim >= self.rope_dimension_count
                    && q.indexer_head_dim.is_multiple_of(16)
                    && q.indexer_budget > 0
                    && q.indexer_compress_ratio > 1
                    && q.indexer_budget.is_multiple_of(q.indexer_compress_ratio)
                    && q.indexer_budget / q.indexer_compress_ratio <= 65_536,
                "unsupported Qwen4 hyper-connection or indexer configuration"
            );
            ensure!(
                q.ple_layer_ids == [2]
                    && q.ngram_size == 3
                    && q.heads_per_ngram > 0
                    && q.ple_embed_dim > 0
                    && q.ple_embed_dim.is_multiple_of(q.ngram_heads())
                    && q.ple_embed_dim.is_multiple_of(16)
                    && q.ple_conv_kernel_size > 1
                    && q.split_ngram_parts > 0
                    && q.make_ngram_vocab_size_divisible_by > 0
                    && self
                        .eos_token_id
                        .is_some_and(|id| id < self.vocabulary_size as u64),
                "unsupported Qwen4 per-layer embedding configuration"
            );
        }
        Ok(())
    }

    pub fn layer_type(&self, layer: usize) -> LayerType {
        if let Some(l) = &self.lfm3 {
            return if l.kv_heads[layer] == 0 {
                LayerType::Convolution
            } else if l.sliding_layers[layer] {
                LayerType::SlidingAttention
            } else {
                LayerType::FullAttention
            };
        }
        match self.full_attention_interval {
            Some(n) if (layer + 1).is_multiple_of(n) => LayerType::FullAttention,
            Some(_) => LayerType::LinearAttention,
            None => LayerType::FullAttention,
        }
    }
    pub fn query_size(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
    pub fn key_value_size(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
    pub fn linear_key_size(&self) -> Option<usize> {
        self.linear_group_count?
            .checked_mul(self.linear_state_size?)
    }
    pub fn linear_value_head_size(&self) -> Option<usize> {
        Some(self.linear_inner_size? / self.linear_time_step_rank?)
    }
    pub fn linear_qkv_size(&self) -> Option<usize> {
        self.linear_key_size()?
            .checked_mul(2)?
            .checked_add(self.linear_inner_size?)
    }
    pub fn kv_cache_elements_per_token(&self) -> Result<usize> {
        let layers = if self.qwen4.is_some() {
            self.num_layers
                / self
                    .full_attention_interval
                    .context("missing Qwen4 attention interval")?
        } else {
            self.lfm3.as_ref().map_or(self.num_layers, |l| {
                l.kv_heads.iter().filter(|&&n| n > 0).count()
            })
        };
        layers
            .checked_mul(2)
            .and_then(|value| value.checked_mul(self.num_key_value_heads))
            .and_then(|value| value.checked_mul(self.head_dim))
            .ok_or_else(|| anyhow::anyhow!("KV cache stride overflowed"))
    }
    pub fn cache_elements(&self, capacity: usize) -> Result<usize> {
        let kv = capacity
            .checked_mul(self.kv_cache_elements_per_token()?)
            .ok_or_else(|| anyhow::anyhow!("KV cache element count overflowed"))?;
        if let Some(l) = &self.lfm3 {
            let conv_layers = l.kv_heads.iter().filter(|&&n| n == 0).count();
            return conv_layers
                .checked_mul(l.conv_kernel - 1)
                .and_then(|n| n.checked_mul(self.hidden_size))
                .and_then(|n| kv.checked_add(n))
                .ok_or_else(|| anyhow::anyhow!("LFM3 cache size overflowed"));
        }
        if let Some(q) = &self.qwen4 {
            let full_layers = self.num_layers
                / self
                    .full_attention_interval
                    .context("missing Qwen4 attention interval")?;
            let convolution = self
                .linear_qkv_size()
                .and_then(|width| width.checked_mul(self.linear_conv_kernel?.checked_sub(1)?))
                .and_then(|n| n.checked_mul(self.num_layers))
                .context("Qwen4 convolution cache overflowed")?;
            let ple = q.ple_layer(self.num_layers).map_or(0, |_| {
                (q.ple_conv_kernel_size - 1) * q.ngram_size * self.hidden_size * q.hc_count
            });
            let index = capacity
                .checked_add(capacity / q.indexer_compress_ratio)
                .and_then(|n| n.checked_mul(q.indexer_head_dim))
                .and_then(|n| n.checked_mul(full_layers))
                .context("Qwen4 indexer cache overflowed")?;
            return kv
                .checked_add(convolution)
                .and_then(|n| n.checked_add(ple))
                .and_then(|n| n.checked_add(index))
                .context("Qwen4 cache size overflowed");
        }
        if !self.is_qwen35() {
            return Ok(kv);
        }
        let conv_kernel = self
            .linear_conv_kernel
            .ok_or_else(|| anyhow::anyhow!("linear convolution kernel is missing"))?;
        let value_heads = self
            .linear_time_step_rank
            .ok_or_else(|| anyhow::anyhow!("linear value-head count is missing"))?;
        let key_dim = self
            .linear_state_size
            .ok_or_else(|| anyhow::anyhow!("linear key-head dimension is missing"))?;
        let conv = self
            .linear_qkv_size()
            .and_then(|value| value.checked_mul(conv_kernel - 1))
            .ok_or_else(|| anyhow::anyhow!("linear convolution cache size overflowed"))?;
        let recurrent = value_heads
            .checked_mul(key_dim)
            .and_then(|value| value.checked_mul(self.linear_value_head_size()?))
            .ok_or_else(|| anyhow::anyhow!("linear recurrent cache size overflowed"))?;
        let per_layer = conv
            .checked_add(recurrent)
            .ok_or_else(|| anyhow::anyhow!("linear layer cache size overflowed"))?;
        let linear = self
            .num_layers
            .checked_mul(per_layer)
            .ok_or_else(|| anyhow::anyhow!("linear model cache size overflowed"))?;
        kv.checked_add(linear)
            .ok_or_else(|| anyhow::anyhow!("hybrid cache size overflowed"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightDtype {
    F16,
    F32,
    Bf16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSource {
    pub name: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub gguf_name: String,
    pub dtype: WeightDtype,
    pub shape: Vec<usize>,
    pub sources: Vec<TensorSource>,
}

impl TensorSpec {
    pub fn element_count(&self) -> usize {
        self.shape.iter().product()
    }
    pub(crate) fn one(
        name: String,
        gguf_name: String,
        dtype: WeightDtype,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            sources: vec![TensorSource {
                name: name.clone(),
                shape: shape.clone(),
            }],
            name,
            gguf_name,
            dtype,
            shape,
        }
    }
    fn experts(
        c: &ModelConfig,
        layer: usize,
        projection: &str,
        gguf: &str,
        source_shape: Vec<usize>,
    ) -> Self {
        let sources = (0..c.num_experts)
            .map(|expert| TensorSource {
                name: format!("model.layers.{layer}.mlp.experts.{expert}.{projection}.weight"),
                shape: source_shape.clone(),
            })
            .collect();
        let mut shape = vec![c.num_experts];
        shape.extend(source_shape);
        Self {
            name: format!("model.layers.{layer}.mlp.experts.{projection}.weight"),
            gguf_name: format!("blk.{layer}.{gguf}.weight"),
            dtype: WeightDtype::Bf16,
            shape,
            sources,
        }
    }
}

fn layer_tensor(
    layer: usize,
    name: &str,
    gguf: &str,
    dtype: WeightDtype,
    shape: Vec<usize>,
) -> TensorSpec {
    TensorSpec::one(
        format!("model.layers.{layer}.{name}"),
        format!("blk.{layer}.{gguf}"),
        dtype,
        shape,
    )
}

pub fn weight_specs(c: &ModelConfig) -> Result<Vec<TensorSpec>> {
    c.validate()?;
    if c.architecture == ModelArchitecture::Lfm3 {
        return lfm3_weight_specs(c);
    }
    if c.qwen4.is_some() {
        return crate::qwen4_checkpoint::weight_specs(c);
    }
    let mut out = vec![TensorSpec::one(
        "model.embed_tokens.weight".into(),
        "token_embd.weight".into(),
        WeightDtype::Bf16,
        vec![c.vocabulary_size, c.hidden_size],
    )];
    for l in 0..c.num_layers {
        out.push(layer_tensor(
            l,
            "input_layernorm.weight",
            "attn_norm.weight",
            WeightDtype::F32,
            vec![c.hidden_size],
        ));
        match (c.architecture, c.layer_type(l)) {
            (ModelArchitecture::Lfm3 | ModelArchitecture::Qwen4Moe, _) => unreachable!(),
            (
                ModelArchitecture::Qwen35Dense | ModelArchitecture::Qwen35Moe,
                LayerType::Convolution | LayerType::SlidingAttention,
            ) => unreachable!("invalid Qwen layer type"),
            (ModelArchitecture::Qwen3Dense, _)
            | (ModelArchitecture::Qwen35Dense, LayerType::FullAttention)
            | (ModelArchitecture::Qwen35Moe, LayerType::FullAttention) => {
                let q = c.query_size() * if c.is_qwen35() { 2 } else { 1 };
                out.extend([
                    layer_tensor(
                        l,
                        "self_attn.q_proj.weight",
                        "attn_q.weight",
                        WeightDtype::Bf16,
                        vec![q, c.hidden_size],
                    ),
                    layer_tensor(
                        l,
                        "self_attn.k_proj.weight",
                        "attn_k.weight",
                        WeightDtype::Bf16,
                        vec![c.key_value_size(), c.hidden_size],
                    ),
                    layer_tensor(
                        l,
                        "self_attn.v_proj.weight",
                        "attn_v.weight",
                        WeightDtype::Bf16,
                        vec![c.key_value_size(), c.hidden_size],
                    ),
                    layer_tensor(
                        l,
                        "self_attn.o_proj.weight",
                        "attn_output.weight",
                        WeightDtype::Bf16,
                        vec![c.hidden_size, c.query_size()],
                    ),
                    layer_tensor(
                        l,
                        "self_attn.q_norm.weight",
                        "attn_q_norm.weight",
                        WeightDtype::F32,
                        vec![c.head_dim],
                    ),
                    layer_tensor(
                        l,
                        "self_attn.k_norm.weight",
                        "attn_k_norm.weight",
                        WeightDtype::F32,
                        vec![c.head_dim],
                    ),
                ]);
            }
            (
                ModelArchitecture::Qwen35Dense | ModelArchitecture::Qwen35Moe,
                LayerType::LinearAttention,
            ) => {
                let inner = c.linear_inner_size.unwrap();
                let rank = c.linear_time_step_rank.unwrap();
                let qkv = c.linear_qkv_size().unwrap();
                out.extend([
                    layer_tensor(
                        l,
                        "linear_attn.in_proj_qkv.weight",
                        "attn_qkv.weight",
                        WeightDtype::Bf16,
                        vec![qkv, c.hidden_size],
                    ),
                    layer_tensor(
                        l,
                        "linear_attn.in_proj_z.weight",
                        "attn_gate.weight",
                        WeightDtype::Bf16,
                        vec![inner, c.hidden_size],
                    ),
                    layer_tensor(
                        l,
                        "linear_attn.in_proj_a.weight",
                        "ssm_alpha.weight",
                        WeightDtype::Bf16,
                        vec![rank, c.hidden_size],
                    ),
                    layer_tensor(
                        l,
                        "linear_attn.in_proj_b.weight",
                        "ssm_beta.weight",
                        WeightDtype::Bf16,
                        vec![rank, c.hidden_size],
                    ),
                    layer_tensor(
                        l,
                        "linear_attn.dt_bias",
                        "ssm_dt.bias",
                        WeightDtype::F32,
                        vec![rank],
                    ),
                    layer_tensor(
                        l,
                        "linear_attn.A_log",
                        "ssm_a",
                        WeightDtype::F32,
                        vec![rank],
                    ),
                    layer_tensor(
                        l,
                        "linear_attn.norm.weight",
                        "ssm_norm.weight",
                        WeightDtype::F32,
                        vec![c.linear_value_head_size().unwrap()],
                    ),
                    layer_tensor(
                        l,
                        "linear_attn.out_proj.weight",
                        "ssm_out.weight",
                        WeightDtype::Bf16,
                        vec![c.hidden_size, inner],
                    ),
                    layer_tensor(
                        l,
                        "linear_attn.conv1d.weight",
                        "ssm_conv1d.weight",
                        WeightDtype::F32,
                        vec![qkv, c.linear_conv_kernel.unwrap()],
                    ),
                ]);
            }
        }
        let post_norm = if c.is_qwen35() {
            "post_attention_norm.weight"
        } else {
            "ffn_norm.weight"
        };
        out.push(layer_tensor(
            l,
            "post_attention_layernorm.weight",
            post_norm,
            WeightDtype::F32,
            vec![c.hidden_size],
        ));
        if c.is_dense() {
            out.extend([
                layer_tensor(
                    l,
                    "mlp.gate_proj.weight",
                    "ffn_gate.weight",
                    WeightDtype::Bf16,
                    vec![c.intermediate_size, c.hidden_size],
                ),
                layer_tensor(
                    l,
                    "mlp.up_proj.weight",
                    "ffn_up.weight",
                    WeightDtype::Bf16,
                    vec![c.intermediate_size, c.hidden_size],
                ),
                layer_tensor(
                    l,
                    "mlp.down_proj.weight",
                    "ffn_down.weight",
                    WeightDtype::Bf16,
                    vec![c.hidden_size, c.intermediate_size],
                ),
            ]);
        } else {
            out.push(layer_tensor(
                l,
                "mlp.gate.weight",
                "ffn_gate_inp.weight",
                WeightDtype::F32,
                vec![c.num_experts, c.hidden_size],
            ));
            out.extend([
                TensorSpec::experts(
                    c,
                    l,
                    "gate_proj",
                    "ffn_gate_exps",
                    vec![c.intermediate_size, c.hidden_size],
                ),
                TensorSpec::experts(
                    c,
                    l,
                    "up_proj",
                    "ffn_up_exps",
                    vec![c.intermediate_size, c.hidden_size],
                ),
                TensorSpec::experts(
                    c,
                    l,
                    "down_proj",
                    "ffn_down_exps",
                    vec![c.hidden_size, c.intermediate_size],
                ),
            ]);
        }
        if let Some(shared) = c.shared_expert_intermediate_size {
            out.extend([
                layer_tensor(
                    l,
                    "mlp.shared_expert_gate.weight",
                    "ffn_gate_inp_shexp.weight",
                    WeightDtype::F32,
                    vec![1, c.hidden_size],
                ),
                layer_tensor(
                    l,
                    "mlp.shared_expert.gate_proj.weight",
                    "ffn_gate_shexp.weight",
                    WeightDtype::Bf16,
                    vec![shared, c.hidden_size],
                ),
                layer_tensor(
                    l,
                    "mlp.shared_expert.up_proj.weight",
                    "ffn_up_shexp.weight",
                    WeightDtype::Bf16,
                    vec![shared, c.hidden_size],
                ),
                layer_tensor(
                    l,
                    "mlp.shared_expert.down_proj.weight",
                    "ffn_down_shexp.weight",
                    WeightDtype::Bf16,
                    vec![c.hidden_size, shared],
                ),
            ]);
        }
    }
    out.extend([
        TensorSpec::one(
            "model.norm.weight".into(),
            "output_norm.weight".into(),
            WeightDtype::F32,
            vec![c.hidden_size],
        ),
        TensorSpec::one(
            "lm_head.weight".into(),
            if c.output_weight_tied {
                "token_embd.weight"
            } else {
                "output.weight"
            }
            .into(),
            WeightDtype::Bf16,
            vec![c.vocabulary_size, c.hidden_size],
        ),
    ]);
    Ok(out)
}

fn lfm3_weight_specs(c: &ModelConfig) -> Result<Vec<TensorSpec>> {
    let mut out = vec![TensorSpec::one(
        "model.embed_tokens.weight".into(),
        "token_embd.weight".into(),
        WeightDtype::Bf16,
        vec![c.vocabulary_size, c.hidden_size],
    )];
    for (l, &heads) in c.lfm3.as_ref().unwrap().kv_heads.iter().enumerate() {
        for name in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
        ] {
            out.push(layer_tensor(
                l,
                &format!("{name}.weight"),
                &format!("{name}.weight"),
                WeightDtype::F32,
                vec![c.hidden_size],
            ));
        }
        let matrices = if heads == 0 {
            vec![
                ("shortconv.in_proj", 3 * c.hidden_size, c.hidden_size),
                ("shortconv.out_proj", c.hidden_size, c.hidden_size),
            ]
        } else {
            vec![
                ("attn_q", c.query_size(), c.hidden_size),
                ("attn_k", heads * c.head_dim, c.hidden_size),
                ("attn_v", heads * c.head_dim, c.hidden_size),
                ("attn_gate", c.num_attention_heads, c.hidden_size),
                ("attn_output", c.hidden_size, c.query_size()),
            ]
        };
        for (name, rows, cols) in matrices.into_iter().chain([
            ("ffn_gate", c.intermediate_size, c.hidden_size),
            ("ffn_up", c.intermediate_size, c.hidden_size),
            ("ffn_down", c.hidden_size, c.intermediate_size),
        ]) {
            out.push(layer_tensor(
                l,
                &format!("{name}.weight"),
                &format!("{name}.weight"),
                WeightDtype::Bf16,
                vec![rows, cols],
            ));
        }
        if heads == 0 {
            out.push(layer_tensor(
                l,
                "shortconv.conv.weight",
                "shortconv.conv.weight",
                WeightDtype::F32,
                vec![c.hidden_size, c.lfm3.as_ref().unwrap().conv_kernel],
            ));
        } else {
            for name in ["attn_q_norm", "attn_k_norm"] {
                out.push(layer_tensor(
                    l,
                    &format!("{name}.weight"),
                    &format!("{name}.weight"),
                    WeightDtype::F32,
                    vec![c.head_dim],
                ));
            }
        }
    }
    out.push(TensorSpec::one(
        "model.norm.weight".into(),
        "output_norm.weight".into(),
        WeightDtype::F32,
        vec![c.hidden_size],
    ));
    out.push(TensorSpec::one(
        "rope_freqs.weight".into(),
        "rope_freqs.weight".into(),
        WeightDtype::F32,
        vec![c.head_dim / 2],
    ));
    // Keep the output head last, matching the model runtime's weight ABI.
    out.push(TensorSpec::one(
        "lm_head.weight".into(),
        if c.output_weight_tied {
            "token_embd.weight"
        } else {
            "output.weight"
        }
        .into(),
        WeightDtype::Bf16,
        vec![c.vocabulary_size, c.hidden_size],
    ));
    Ok(out)
}
