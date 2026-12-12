//! Rust's total order represented by a signed integer, then a reverse scan
//! for the last equal bit pattern. The maximum reduction vectorizes on AVX2.
#[inline]
fn key(x: f32) -> i32 {
    let b = x.to_bits() as i32;
    b ^ (((b >> 31) as u32 >> 1) as i32)
}

pub fn reference(x: &[f32]) -> usize {
    (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap_or(0)
}

pub fn vector(x: &[f32]) -> usize {
    let Some(best) = x.iter().copied().map(key).max() else { return 0 };
    let bits = (best ^ (((best >> 31) as u32 >> 1) as i32)) as u32;
    let mut end = x.len();
    while end >= 32 {
        let block = &x[end-32..end];
        // A branch per vector group, then examine just the winning group.
        if block.iter().fold(false, |hit, v| hit | (v.to_bits() == bits)) {
            return end - 32 + block.iter().rposition(|v| v.to_bits() == bits).unwrap();
        }
        end -= 32;
    }
    x[..end].iter().rposition(|v| v.to_bits() == bits).unwrap()
}

pub fn best(x: &[f32]) -> usize {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FAST.get_or_init(|| std::env::var("ADA_CPU_SELECT").as_deref() == Ok("1")) {
        vector(x)
    } else {
        reference(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_total_order() {
        let mut rng = 0xa02b478du32;
        let mut values = vec![f32::NEG_INFINITY, -0., 0., 1., 1., f32::INFINITY,
                              f32::from_bits(u32::MAX), f32::NAN, f32::NAN];
        for _ in 0..4096 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            values.push(f32::from_bits(rng));
        }
        for n in 0..=values.len() {
            assert_eq!(vector(&values[..n]), reference(&values[..n]));
            assert_eq!(vector(&values[n..]), reference(&values[n..]));
        }
    }
}
