//! Offline checks for Qwen4 DFlash 2 sidecars. Never infer layer numbering from a filename.
use crate::{cuda::Res, gguf::Model};
fn validate_taps(t: &[i64]) -> Res<()> {
    if t.len() != 5
        || t.iter().any(|&x| !(0..40).contains(&x))
        || t.windows(2).any(|x| x[0] >= x[1])
    {
        return Err(format!("invalid target layer taps: {t:?}").into());
    }
    Ok(())
}
pub fn inspect(path: &str) -> Res<()> {
    validate(&Model::open(path)?)
}
pub fn validate(m: &Model) -> Res<()> {
    if m.str("general.architecture")? != "dflash" {
        return Err("expected a DFlash GGUF".into());
    }
    for (name, expected) in [
        ("block_count", 5),
        ("embedding_length", 2048),
        ("block_size", 8),
        ("conv_group_size", 16),
        ("conv_kernel_size", 2),
        ("selector_top_k", 16),
        ("selector_rank", 256),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("feed_forward_length", 6144),
        ("attention.sliding_window", 2048),
    ] {
        if m.int(&format!("dflash.{name}"))? != expected {
            return Err(format!("unexpected dflash.{name}").into());
        }
    }
    let taps = m.ints("dflash.target_layers")?;
    validate_taps(&taps)?;
    let mut bytes = 0usize;
    let mut check = |name: &str, shape: &[usize]| -> Res<()> {
        let t = m.tensor(name)?;
        if t.shape != shape {
            return Err(format!("{name}: expected {shape:?}, found {:?}", t.shape).into());
        }
        bytes = bytes.checked_add(t.bytes).ok_or("sidecar too large")?;
        Ok(())
    };
    check("fc.weight", &[10240, 2048])?;
    for s in ["enc.output_norm", "output_norm"] {
        check(&format!("{s}.weight"), &[2048])?;
    }
    check("selector_hidden.weight", &[2048, 256])?;
    for s in ["selector_predecessor", "selector_successor"] {
        check(&format!("{s}.weight"), &[256, 248320])?;
    }
    for i in 0..5 {
        for s in ["attn", "ffn"] {
            check(&format!("blk.{i}.{s}_conv_base"), &[2048, 2, 2])?;
            check(&format!("blk.{i}.{s}_conv_proj.weight"), &[2048, 512])?;
            check(&format!("blk.{i}.{s}_norm.weight"), &[2048])?;
        }
        for s in ["q", "k"] {
            check(&format!("blk.{i}.attn_{s}_norm.weight"), &[128])?;
        }
        for (s, n, k) in [
            ("attn_q", 2048, 2048),
            ("attn_output", 2048, 2048),
            ("attn_k", 2048, 256),
            ("attn_v", 2048, 256),
            ("ffn_down", 6144, 2048),
            ("ffn_gate", 2048, 6144),
            ("ffn_up", 2048, 6144),
        ] {
            check(&format!("blk.{i}.{s}.weight"), &[n, k])?;
        }
    }
    let kv_bytes = 5 * 2048 * 2 * 128 * 2 * 2;
    eprintln!("81 required tensors validated. Raw target layers {taps:?}. Verify input vs output indexing before capture.");
    eprintln!("Packed weight payload: {bytes} B. FP16 sliding KV: {kv_bytes} B. Excludes staging, verification and scratch.");
    Ok(())
}
#[test]
fn reject_invalid_taps() {
    for bad in [
        &[1, 2, 3, 4][..],
        &[1, 2, 3, 3, 4],
        &[-1, 2, 3, 4, 5],
        &[1, 2, 3, 4, 40],
    ] {
        assert!(validate_taps(bad).is_err());
    }
    assert!(validate_taps(&[20, 24, 28, 32, 36]).is_ok());
}
