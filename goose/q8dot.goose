// The CPU side of a shared expert: an 8-bit quantised matrix (512 x 2048, one f32 scale per 32 weights) times an
// 8-bit quantised vector. The same data and arithmetic as q8dot.rs, so the two print the same checksum.

import os;

simd fn matvec(w: const i8[:], ws: const f32[:], x: const i8[:], xs: const f32[:], out: f32[:]) {
    for r in 512 {
        var acc: f32 = 0.0;
        for b in 64 {
            let a = w[r * 2048 + b * 32..r * 2048 + b * 32 + 32];
            let v = x[b * 32..b * 32 + 32];
            var s: i32 = 0;
            for j in 32 { s += (a[j] as i32) * v[j]; }
            acc += s * ws[r * 64 + b] * xs[b];
        }
        out[r] = acc;
    }
}

fn main() {
    var w: i8[>..] = [];
    var ws: f32[>..] = [];
    var x: i8[>..] = [];
    var xs: f32[>..] = [];
    var out: f32[>..] = [];
    for i in 512 * 2048 { w.push(((i * 37 + 11) % 255 - 127) as i8); }
    for i in 512 * 64 { ws.push((i % 13 + 1) / 1000.0); }
    for i in 2048 { x.push(((i * 91 + 5) % 255 - 127) as i8); }
    for i in 64 { xs.push((i % 7 + 1) / 100.0); }
    out.resize(512, 0.0);
    var sum: f64 = 0.0;
    var best: f64 = 1.0e9;
    for round in 5 {
        let t = clock();
        for rep in 400 {
            matvec(w[..], ws[..], x[..], xs[..], out[..]);
            sum += out[rep % 512] as f64;
        }
        best = min(best, (clock() - t) / 400.0);
    }
    print("goose        ", best * 1.0e6, " us   checksum ", sum);
}
