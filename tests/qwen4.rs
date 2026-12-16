use anyhow::{Result, ensure};
use catena_models::{
    catena::InferenceOptions, hfhub::download_model_with_layer_limit, model::Model,
};

#[test]
#[ignore = "requires the Qwen4 BF16 GGUF and Qwen4 tokenizer cache; no GPU needed"]
fn validates_bf16_gguf_and_tokenizer() -> Result<()> {
    use catena_models::{
        checkpoint::{read_gguf_model_config, validate_gguf_tensors},
        hfhub::download_gguf,
        tokenizer::QwenTokenizer,
    };

    let path = if let Some(path) = std::env::var_os("QWEN4_GGUF_PATH") {
        std::path::PathBuf::from(path)
    } else {
        download_gguf("unsloth/Qwen4-35B-A3B-GGUF:BF16")?.primary
    };
    let config = read_gguf_model_config(&path)?;
    assert_eq!(config.num_layers, 40);
    assert_eq!(config.num_nextn_layers, 1);
    assert_eq!(config.eos_token_id, Some(248044));
    assert_eq!(
        config.qwen4.as_ref().unwrap().stop_token_ids,
        [248046, 248044]
    );
    validate_gguf_tensors(&path, &config)?;

    let tokenizer = QwenTokenizer::from_gguf(&path)?.unwrap();
    let reference = download_model_with_layer_limit("Qwen/Qwen4-35B-A3B", Some(1))?.tokenizer()?;
    for text in [
        "Gravity is",
        "Cafe\u{301}, 123! 你好",
        "<|im_start|>user\nHello<|im_end|>",
    ] {
        assert_eq!(tokenizer.encode(text)?, reference.encode(text)?, "{text}");
    }
    assert!(tokenizer.chat_template().is_some());
    Ok(())
}

#[test]
#[ignore = "requires the cached Qwen4 safetensors checkpoint and a HIP or CUDA GPU"]
fn ten_layer_prefill_decode_and_resume() -> Result<()> {
    let checkpoint = download_model_with_layer_limit("Qwen/Qwen4-35B-A3B", Some(10))?;
    let tokenizer = checkpoint.tokenizer()?;
    let tokens = tokenizer.encode("Gravity is")?;
    let options = InferenceOptions::default().with_wmma_prefill(true);
    let model = Model::load_checkpoint_with_options(&checkpoint, options)?;
    assert_eq!(model.config().num_layers, 10);
    let capacity = tokens.len() + 2;
    let mut batch = model.session(capacity)?;
    let logits = batch.prefill_logits(&tokens)?;
    ensure!(
        logits.iter().all(|value| value.is_finite()),
        "non-finite prefill logits"
    );

    let mut split = model.session(capacity)?;
    split.prefill_next_token(&tokens[..1])?;
    let saved = split.into_checkpoint()?;
    let mut resumed = model.resume_checkpoint(&saved)?;
    let appended = resumed.append_logits(&tokens[1..])?;
    let mut resumed_again = model.resume_checkpoint(&saved)?;
    assert_eq!(appended, resumed_again.append_logits(&tokens[1..])?);
    compare_logits(&logits, &appended, 0.1)?;

    let token = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(index, _)| index as u64)
        .unwrap();
    let decoded = batch.decode_logits(token)?;
    ensure!(
        decoded.iter().all(|value| value.is_finite()),
        "non-finite decode logits"
    );

    let mut extended = tokens.clone();
    extended.push(token);
    compare_logits(&model.logits(&extended)?, &decoded, 0.1)?;

    if let Some(path) = std::env::var_os("QWEN4_REFERENCE_LOGITS") {
        let bytes = std::fs::read(path)?;
        ensure!(
            bytes.len() == logits.len() * 4,
            "reference vocabulary mismatch"
        );
        let reference = bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        compare_logits(&reference, &logits, 0.15)?;
    }
    let q = model.config().qwen4.as_ref().unwrap();
    let first_sparse = q.indexer_budget + q.indexer_compress_ratio;
    let mut long = (0..first_sparse)
        .map(|i| 100 + (i % 97) as u64)
        .collect::<Vec<_>>();
    let mut long_batch = model.session(long.len() + 1)?;
    let sparse_logits = long_batch.prefill_logits(&long)?;
    let mut long_split = model.session(long.len() + 1)?;
    long_split.prefill_next_token(&long[..long.len() - 1])?;
    let appended_sparse = long_split.append_logits(&long[long.len() - 1..])?;
    compare_logits(&sparse_logits, &appended_sparse, 0.1)?;

    // The following token adds an incomplete block to both gather paths.
    let tail_token = 100 + (first_sparse % 97) as u64;
    let tail_logits = long_batch.decode_logits(tail_token)?;
    long.push(tail_token);
    compare_logits(&model.logits(&long)?, &tail_logits, 0.15)?;

    // Appending a sparse batch starts with a nonzero cache offset.
    long.extend((long.len()..4096).map(|i| 100 + (i % 97) as u64));
    let mut long_split = model.session(long.len())?;
    long_split.prefill_next_token(&long[..q.indexer_budget])?;
    let appended = long_split.append_logits(&long[q.indexer_budget..])?;
    compare_logits(&model.logits(&long)?, &appended, 0.15)?;
    Ok(())
}

fn compare_logits(expected: &[f32], actual: &[f32], max_relative_rms: f64) -> Result<()> {
    assert_eq!(expected.len(), actual.len());
    let (error, scale) =
        expected
            .iter()
            .zip(actual)
            .fold((0.0, 0.0), |(error, scale), (&e, &a)| {
                (
                    error + (f64::from(a) - f64::from(e)).powi(2),
                    scale + f64::from(e).powi(2),
                )
            });
    let relative_rms = (error / scale).sqrt();
    eprintln!("relative RMS logit error: {relative_rms:.4}");
    ensure!(
        relative_rms < max_relative_rms,
        "relative RMS logit error {relative_rms:.4}"
    );
    Ok(())
}

#[test]
#[ignore = "requires cached Qwen4 metadata and a HIP or CUDA GPU"]
fn sparse_indexer_selects_reference_blocks() -> Result<()> {
    use catena_lang::runtime::{Runtime, Value};
    use catena_models::{
        catena::{compile_sources, generated_model_source_for_options, runtime_sources},
        model::configured_gpu_dialect,
    };

    let config = download_model_with_layer_limit("Qwen/Qwen4-35B-A3B", Some(10))?.config()?;
    let q = config.qwen4.as_ref().unwrap();
    let top = q.indexer_budget / q.indexer_compress_ratio;
    let blocks = top + 23;
    let dialect = configured_gpu_dialect()?;
    let options = InferenceOptions::default().with_wmma_prefill(true);
    let mut hex = generated_model_source_for_options(&config, options)?;
    hex.truncate(hex.rfind("(def program qwen3 :").unwrap());
    let start = blocks * q.indexer_compress_ratio - 2;
    let sort_width = blocks.next_power_of_two();
    hex.push_str(&format!(
        r#"
(def program qwen3 : {{((cap.own mem) val) ((cap.own mem) val) (u64 val)}} -> {{((cap.own mem) val) ((cap.own mem) val)}} =
 ([keys queries blocks.]
  ({{[.keys] [.queries] (const.u64.0x0000000000000000) (const.u64.0x0000000000000000) [.blocks]}} stdlib.qwen4.index.score [scores.])
  (const.u64.0x{:016X} stdlib.qwen3.state-zero-f32 [heap.])
  ({{[.scores] [.blocks] [.heap]}} stdlib.qwen4.heap.select [selected.])
  ({{[.scores] [.selected]}} stdlib.models.resources.free-f32-before [reference.])
  (const.u64.0x{:016X} stdlib.models.memory.alloc-f32 [mask.])
  ({{[.keys] [.queries] (const.u64.0x{start:016X}) (const.u64.0x0000000000000000)
    (const.u64.0x0000000000000000) (const.u64.0x0000000000000002) [.blocks]
    (const.u64.0x{:016X}) (const.u64.0x{:016X}) [.mask]}} stdlib.qwen4.index.select-mask [batched.])
  {{[.reference] [.batched]}}
 ))
"#,
        top * 2,
        blocks * 2,
        sort_width.trailing_zeros(),
        sort_width * 2,
    ));
    let mut runtime = Runtime::new(dialect)?;
    let module = compile_sources(runtime_sources(&hex), dialect)?;
    let artifact = runtime.load(module)?;

    // The four heads probe distinct coordinates. Include ties near the selection boundary.
    let width = q.indexer_head_dim;
    let mut queries = vec![0.0; q.indexer_n_heads * width];
    for head in 0..q.indexer_n_heads {
        queries[head * width + head] = 1.0;
    }
    let mut keys = vec![0.0; blocks * width];
    let mut order = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let mut score = 0;
        for head in 0..q.indexer_n_heads {
            let value = ((block * (head + 7) + head) % 29) as i32 - 14;
            keys[block * width + head] = value as f32;
            score += value.max(0);
        }
        order.push((std::cmp::Reverse(score), block as u64));
    }
    order.sort_unstable();
    let mut expected = order[..top]
        .iter()
        .map(|&(_, block)| block)
        .collect::<Vec<_>>();
    expected.sort_unstable();

    let [Value::MemOwn(selected), Value::MemOwn(batched)] = artifact.exec(
        "qwen3",
        [
            Value::MemOwn(runtime.mem_u16(&catena_models::weights::bf16(&keys))?),
            Value::MemOwn(runtime.mem_u16(&catena_models::weights::bf16(&queries.repeat(2)))?),
            (blocks as u64).into(),
        ],
    )?
    else {
        anyhow::bail!("unexpected Qwen4 sparse-indexer test output");
    };
    let mut actual = selected.try_to_u64_vec()?;
    actual.sort_unstable();
    assert_eq!(actual, expected);
    let masks = batched.try_to_f32_vec()?;
    assert_eq!(masks.len(), blocks * 2);
    for (row, mask) in masks.chunks_exact(blocks).enumerate() {
        assert!(mask.iter().all(|&value| value == 0.0 || value == 1.0));
        let visible = blocks - 1 + row;
        let mut expected = order
            .iter()
            .filter(|&&(_, block)| block < visible as u64)
            .take(top)
            .map(|&(_, block)| block as usize)
            .collect::<Vec<_>>();
        expected.sort_unstable();
        let actual = mask
            .iter()
            .enumerate()
            .filter_map(|(block, &value)| (value == 1.0).then_some(block))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
    Ok(())
}
