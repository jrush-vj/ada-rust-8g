//! CPU-only sensitivity check. Reconstruct the final mixer from a llama.cpp
//! residual, then compare FP32 and rounded-input dots on identical weights.
use crate::{cuda::Res, gguf::Model, quant};
use serde_json::{json, Value};

fn read(dir: &str, name: &str) -> Res<Vec<f32>> {
    let bytes = std::fs::read(format!("{dir}/39-{name}.bin"))?;
    Ok(bytes.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect())
}

fn q8(x: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    for g in out.chunks_mut(32) {
        let scale = g.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
        if scale > 0. {
            for v in g { *v = (*v / scale).round_ties_even().clamp(-127.,127.) * scale; }
        }
    }
    out
}

fn products(model: &Model, name: &str, x: &[f32]) -> Res<(Vec<f32>, Vec<f32>)> {
    let t = model.tensor(name)?;
    let n = x.len();
    if t.shape[0] != n { return Err("wrong projection width".into()); }
    let rows = t.elements() / n;
    let rounded = q8(x);
    let mut weights = vec![0.; n];
    let mut direct = Vec::with_capacity(rows);
    let mut approx = Vec::with_capacity(rows);
    for row in model.data(t).chunks_exact(t.bytes / rows) {
        quant::decode(t.kind, row, &mut weights);
        let dot = |v: &[f32]| weights.iter().zip(v).map(|(&a,&b)| a as f64 * b as f64).sum::<f64>() as f32;
        direct.push(dot(x));
        approx.push(dot(&rounded));
    }
    Ok((direct, approx))
}

pub(crate) fn compare(x: &[f32], y: &[f32]) -> Value {
    assert_eq!(x.len(), y.len());
    assert!(x.iter().chain(y).all(|x| x.is_finite()));
    let top = |s: &[f32]| {
        let mut ids: Vec<usize> = (0..s.len()).collect();
        ids.sort_unstable_by(|&a,&b| s[b].total_cmp(&s[a]).then(b.cmp(&a)));
        ids.truncate(5);
        ids
    };
    let log_z = |s: &[f32]| {
        let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + s.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
    };
    let (a,b) = (log_z(x),log_z(y));
    let kl: f64 = x.iter().zip(y).map(|(&u,&v)| {
        let p = u as f64 - a;
        p.exp() * (p - (v as f64 - b))
    }).sum();
    let (left,right) = (top(x),top(y));
    json!({"kl":kl, "top1":left[0]==right[0], "top5_overlap":left.iter().filter(|i| right.contains(i)).count(),
           "left":left, "right":right, "max_abs":x.iter().zip(y).map(|(u,v)|(u-v).abs()).fold(0., f32::max)})
}

pub fn run(path: &str, dir: &str) -> Res<()> {
    let model = Model::open(path)?;
    let x = read(dir, "l_last")?;
    let reference = read(dir, "result_output")?;
    let norm = model.tensor("output_hc_norm.weight")?;
    let mut xn = vec![0.; 8192];
    quant::decode(norm.kind, model.data(norm), &mut xn);
    for (row, w) in x.last_chunk::<8192>().ok_or("short residual")?.chunks(2048).zip(xn.chunks_mut(2048)) {
        let rms = (row.iter().map(|v| v*v).sum::<f32>() / 2048. + 1e-6).sqrt();
        for (v,&r) in w.iter_mut().zip(row) { *v *= r / rms; }
    }
    let (mut down, _) = products(&model, "output_hc_down.weight", &xn)?;
    for v in &mut down { let t = *v / 4.; *v = t / (1. + (-t).exp()); }
    let (gate, _) = products(&model, "output_hc_up.weight", &down[..256])?;
    let mut mixed = vec![0f32;2048];
    for (i, (&v, &g)) in xn.iter().zip(&gate).enumerate() {
        mixed[i%2048] += v * 0.25 / (1. + (-g).exp());
    }
    let (fp, rounded) = products(&model, "output.weight", &mixed)?;
    let llama = &reference[reference.len()-fp.len()..];
    println!("{}", json!({"scope":"CPU final head only", "vocab":fp.len(),
        "fp_vs_q8":compare(&fp,&rounded), "llama_vs_fp":compare(llama,&fp),
        "llama_vs_q8":compare(llama,&rounded)}));
    Ok(())
}
