//! Experimental host KV reference. Each lane holds one component of eight independent
//! 32-vectors. Signed Walsh rotation + Lloyd-Max scalar centroids. For keys the last bit
//! is the sign of a Gaussian projection of the residual. This is not polar-angle coding.
pub const C2: [f32; 4] = [-1.510418, -0.452780, 0.452780, 1.510418];
pub const C3: [f32; 8] = [
    -2.151946, -1.343909, -0.756005, -0.245094, 0.245094, 0.756005, 1.343909, 2.151946,
];
pub const C4: [f32; 16] = [
    -2.73259, -2.069017, -1.61805, -1.256231, -0.94234, -0.65676, -0.38805, -0.128395, 0.128395,
    0.38805, 0.65676, 0.94234, 1.256231, 1.61805, 2.069017, 2.73259,
];
pub const MASK: u32 = 0x53ab14ed;
pub fn projection() -> Vec<f32> {
    let mut s = 0x7c29a031u32;
    let mut random = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s as f64 + 0.5) / 4294967296.0
    };
    (0..1024)
        .map(|_| ((-2. * random().ln()).sqrt() * (std::f64::consts::TAU * random()).cos()) as f32)
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    fn walsh(mut x: [f32; 32]) -> [f32; 32] {
        for bit in [1, 2, 4, 8, 16] {
            for i in 0..32 {
                if i & bit == 0 {
                    let (a, b) = (x[i], x[i + bit]);
                    x[i] = a + b;
                    x[i + bit] = a - b;
                }
            }
        }
        x.map(|v| v / 32f32.sqrt())
    }
    fn sign(i: usize) -> f32 {
        if MASK >> i & 1 == 1 {
            -1.
        } else {
            1.
        }
    }
    fn recon(x: [f32; 32], bits: usize, key: bool) -> [f32; 32] {
        let g = projection();
        let y = walsh(std::array::from_fn(|i| x[i] * sign(i)));
        let d = (y.iter().map(|v| v * v).sum::<f32>() / 32.).sqrt();
        if d == 0. {
            return [0.; 32];
        }
        let book: &[f32] = match bits - key as usize {
            2 => &C2,
            3 => &C3,
            4 => &C4,
            _ => unreachable!(),
        };
        let mut b = y.map(|v| {
            d * book[book
                .windows(2)
                .filter(|p| v / d > (p[0] + p[1]) * 0.5)
                .count()]
        });
        if key {
            let err: [f32; 32] = std::array::from_fn(|i| y[i] - b[i]);
            let q = err.iter().map(|v| v * v).sum::<f32>().sqrt()
                * (std::f32::consts::FRAC_PI_2).sqrt()
                / 32.;
            for row in g.chunks_exact(32) {
                let s = if row.iter().zip(err).map(|(a, b)| a * b).sum::<f32>() >= 0. {
                    q
                } else {
                    -q
                };
                for i in 0..32 {
                    b[i] += row[i] * s;
                }
            }
        }
        let r = walsh(b);
        std::array::from_fn(|i| r[i] * sign(i))
    }
    #[test]
    fn bounded_reconstruction() {
        for bits in [3, 4] {
            for key in [true, false] {
                assert_eq!(recon([0.; 32], bits, key), [0.; 32]);
                for v in projection().chunks_exact(32) {
                    let x: [f32; 32] = v.try_into().unwrap();
                    let r = recon(x, bits, key);
                    let e: f32 = (0..32).map(|i| (x[i] - r[i]).powi(2)).sum();
                    assert!(e < 0.65 * x.iter().map(|v| v * v).sum::<f32>());
                }
            }
        }
    }
    #[test]
    fn orthogonal_rotation() {
        let x = std::array::from_fn(|i| if i == 17 { 64. } else { 0. });
        for (a, b) in x.into_iter().zip(walsh(walsh(x))) {
            assert!((a - b).abs() < 0.0001);
        }
    }
}
