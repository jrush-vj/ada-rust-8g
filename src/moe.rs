//! One layer's whole mixture-of-experts block: router, 8 routed experts, gated shared expert.
//! `verify` runs it on inputs captured from llama.cpp (tools/refdump.cpp).

use crate::cuda::{Arg, Gpu, Kernel, Mem, Res};
use crate::dense::Dense;
use crate::expert::{Layer, EXPERTS};
use crate::gguf::{Model, Tensor};
use crate::quant;

const DIM: usize = 2048;

pub struct Moe<'a> {
    gpu: &'a Gpu,
    model: &'a Model,
    layer: usize,
    router: Dense,
    shared_gate_inp: Dense,
    shared_gate: Dense,
    shared_up: Dense,
    shared_down: Dense,
    silu: Kernel,
}

impl<'a> Moe<'a> {
    pub fn load(gpu: &'a Gpu, model: &'a Model, layer: usize) -> Res<Moe<'a>> {
        let dense = |name: &str| Dense::load(gpu, model, model.tensor(&format!("blk.{layer}.{name}.weight"))?);
        Ok(Moe {
            gpu,
            model,
            layer,
            router: dense("ffn_gate_inp")?,
            shared_gate_inp: dense("ffn_gate_inp_shexp")?,
            shared_gate: dense("ffn_gate_shexp")?,
            shared_up: dense("ffn_up_shexp")?,
            shared_down: dense("ffn_down_shexp")?,
            silu: gpu.kernel("silu_mul")?,
        })
    }

    /// (moe_out + gated shared expert, moe_out, chosen experts)
    pub fn forward(&self, x: &[f32]) -> Res<(Vec<f32>, Vec<f32>, [usize; EXPERTS])> {
        let (mx, logits) = (Mem::new(DIM * 4)?, Mem::new(self.router.rows * 4)?);
        mx.write(0, x)?;
        self.router.run(&mx, &logits)?;
        let mut l = vec![0f32; self.router.rows];
        logits.read(&mut l)?;
        let (ids, scores) = route(&l);
        let experts = Layer::load(self.gpu, self.model, self.layer, &ids, true)?;
        let (ms, routed) = (Mem::new(EXPERTS * 4)?, Mem::new(DIM * 4)?);
        ms.write(0, &scores)?;
        experts.run(&mx, &ms, &routed)?;

        let n = self.shared_gate.rows;
        let (g, u, h, down, gate) = (Mem::new(n * 4)?, Mem::new(n * 4)?, Mem::new(n * 4)?, Mem::new(DIM * 4)?, Mem::new(4)?);
        self.shared_gate.run(&mx, &g)?;
        self.shared_up.run(&mx, &u)?;
        self.silu.launch(n.div_ceil(256) as u32, 256, &[Arg::Ptr(g.ptr), Arg::Ptr(u.ptr), Arg::Ptr(h.ptr), Arg::I32(n as i32)])?;
        self.shared_down.run(&h, &down)?;
        self.shared_gate_inp.run(&mx, &gate)?;

        let (mut moe, mut shared, mut logit) = (vec![0f32; DIM], vec![0f32; DIM], [0f32; 1]);
        routed.read(&mut moe)?;
        down.read(&mut shared)?;
        gate.read(&mut logit)?;
        let weight = sigmoid(logit[0]);
        let out = moe.iter().zip(&shared).map(|(&m, &s)| m + s * weight).collect();
        Ok((out, moe, ids))
    }

    /// The same block in plain f32 arithmetic on the CPU, nothing quantised but the weights themselves.
    pub fn exact(&self, x: &[f32], ids: &[usize; EXPERTS]) -> Res<(Vec<f64>, Vec<f64>)> {
        let tensor = |name: &str| self.model.tensor(&format!("blk.{}.{name}.weight", self.layer));
        let router = matrix(self.model, tensor("ffn_gate_inp")?, None);
        let logits: Vec<f32> = mv(&router, x).iter().map(|&v| v as f32).collect();
        let (_, scores) = route(&logits);
        let (gate, up, down) = (tensor("ffn_gate_exps")?, tensor("ffn_up_exps")?, tensor("ffn_down_exps")?);
        let mut moe = vec![0f64; DIM];
        for (i, &e) in ids.iter().enumerate() {
            let y = ffn(&matrix(self.model, gate, Some(e)), &matrix(self.model, up, Some(e)), &matrix(self.model, down, Some(e)), x);
            moe.iter_mut().zip(y).for_each(|(o, v)| *o += scores[i] as f64 * v);
        }
        let shared = ffn(
            &matrix(self.model, tensor("ffn_gate_shexp")?, None),
            &matrix(self.model, tensor("ffn_up_shexp")?, None),
            &matrix(self.model, tensor("ffn_down_shexp")?, None),
            x,
        );
        let weight = sigmoid(mv(&matrix(self.model, tensor("ffn_gate_inp_shexp")?, None), x)[0] as f32) as f64;
        Ok((moe.iter().zip(shared).map(|(&m, s)| m + s * weight).collect(), moe))
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The 8 most probable experts and their probabilities, renormalised to sum to one.
pub fn route(logits: &[f32]) -> ([usize; EXPERTS], [f32; EXPERTS]) {
    // on the stack: this runs for every layer of every token, on the path the GPU waits for
    let mut all = [0u16; 256];
    assert!(logits.len() <= all.len(), "more than 256 experts");
    let order = &mut all[..logits.len()];
    for (i, o) in order.iter_mut().enumerate() {
        *o = i as u16;
    }
    order.select_nth_unstable_by(EXPERTS - 1, |&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    order[..EXPERTS].sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    let ids: [usize; EXPERTS] = std::array::from_fn(|i| order[i] as usize);
    // Softmax over the chosen eight equals softmax over all, then renormalised.
    let top = logits[ids[0]];
    let e: [f32; EXPERTS] = std::array::from_fn(|i| (logits[ids[i]] - top).exp());
    let sum: f32 = e.iter().sum();
    (ids, e.map(|v| v / sum))
}

/// A matrix (or one expert's slice of an expert tensor) decoded to f32: (values, row length).
fn matrix(model: &Model, t: &Tensor, expert: Option<usize>) -> (Vec<f32>, usize) {
    let cols = t.shape[0];
    let data = model.data(t);
    let (data, n) = match expert {
        Some(e) => {
            let size = data.len() / t.shape[2];
            (&data[e * size..(e + 1) * size], cols * t.shape[1])
        }
        None => (data, t.elements()),
    };
    let mut out = vec![0f32; n];
    quant::decode(t.kind, data, &mut out);
    (out, cols)
}

fn mv(m: &(Vec<f32>, usize), x: &[f32]) -> Vec<f64> {
    m.0.chunks_exact(m.1).map(|row| row.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum()).collect()
}

fn ffn(gate: &(Vec<f32>, usize), up: &(Vec<f32>, usize), down: &(Vec<f32>, usize), x: &[f32]) -> Vec<f64> {
    let h: Vec<f32> = mv(gate, x).iter().zip(mv(up, x)).map(|(&g, u)| (g / (1.0 + (-g).exp()) * u) as f32).collect();
    mv(down, &h)
}

fn read_f32(path: &str) -> Res<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// ||a - b|| / ||b||
fn error<T: Copy + Into<f64>>(a: &[f32], b: &[T]) -> f64 {
    let (mut diff, mut norm) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let y: f64 = y.into();
        diff += (x as f64 - y).powi(2);
        norm += y * y;
    }
    (diff / norm.max(1e-30)).sqrt()
}

pub fn verify(gpu: &Gpu, model: &Model, dir: &str) -> Res<()> {
    let mut failed = false;
    for layer in [0usize, 3, 20, 39] {
        let moe = Moe::load(gpu, model, layer)?;
        let inputs = read_f32(&format!("{dir}/{layer}-input.bin"))?;
        let want_out = read_f32(&format!("{dir}/{layer}-ffn_out.bin"))?;
        let want_moe = read_f32(&format!("{dir}/{layer}-ffn_moe_out.bin"))?;
        let topk = std::fs::read(format!("{dir}/{layer}-ffn_moe_topk.bin"))?;
        let tokens = inputs.len() / DIM;
        let (mut same, mut vs_llama, mut vs_exact, mut llama_vs_exact) = (0usize, 0f64, 0f64, 0f64);
        for t in 0..tokens {
            let x = &inputs[t * DIM..][..DIM];
            let (out, routed, ids) = moe.forward(x)?;
            let theirs: Vec<usize> = topk[t * 32..][..32].chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).collect();
            same += ids.iter().filter(|i| theirs.contains(i)).count();
            let llama_out = &want_out[t * DIM..][..DIM];
            vs_llama = vs_llama.max(error(&out, llama_out)).max(error(&routed, &want_moe[t * DIM..][..DIM]));
            // The exact reference is slow on the CPU: three tokens a layer are enough.
            if t % 11 == 0 {
                let (exact_out, exact_moe) = moe.exact(x, &ids)?;
                vs_exact = vs_exact.max(error(&out, &exact_out)).max(error(&routed, &exact_moe));
                llama_vs_exact = llama_vs_exact.max(error(llama_out, &exact_out));
            }
        }
        let ok = vs_exact < 1e-4 && vs_llama < 0.05 && same * 100 >= tokens * EXPERTS * 95;
        failed |= !ok;
        println!(
            "layer {layer:2}: {tokens:2} tokens, experts agreeing {same}/{}, error vs exact {vs_exact:.1e}, vs llama.cpp {vs_llama:.1e} (llama.cpp vs exact {llama_vs_exact:.1e}) {}",
            tokens * EXPERTS,
            if ok { "ok" } else { "FAIL" }
        );
    }
    if failed {
        return Err("the MoE block does not match the reference".into());
    }
    Ok(())
}
