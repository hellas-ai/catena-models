use anyhow::Result;
use catena_models::{catena::InferenceOptions, hfhub::download_model_with_layer_limit};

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
