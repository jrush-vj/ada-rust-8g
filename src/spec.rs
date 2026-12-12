//! Per-request speculation. One arm per draft depth, plus prompt lookup.
use std::collections::HashMap;

pub const LOOKUP: usize = 4;

#[derive(Clone, Copy, Default, Debug)]
struct Arm {
    trials: usize,
    prefix: [f64; 3],
    ms: f64,
    misses: f64,
    context: usize,
}

impl Arm {
    fn throughput(&self) -> f64 {
        (1.0 + self.prefix.iter().sum::<f64>()) / self.ms.max(0.001)
    }
}

#[derive(Default)]
pub struct Controller {
    arms: [Arm; 5],
    current: usize,
    steps: usize,
}

impl Controller {
    pub fn choose(&mut self, lookup: bool) -> usize {
        let count = if lookup { 5 } else { 4 };
        if let Some(i) = (0..count).find(|&i| self.arms[i].trials < 2) {
            return i;
        }
        if self.steps % 32 == 0 {
            return (self.steps / 32) % count;
        }
        if self.current >= count { self.current = 0; }
        let best = (0..count).max_by(|&a, &b|
            self.arms[a].throughput().total_cmp(&self.arms[b].throughput())).unwrap();
        if self.arms[best].throughput() > 1.05 * self.arms[self.current].throughput() {
            self.current = best;
        }
        self.current
    }

    pub fn observe(&mut self, arm: usize, accepted: usize, ms: f64, misses: u64, context: usize) {
        let a = &mut self.arms[arm];
        // React faster after a change of context band or cache pressure.
        let changed = context / 8192 != a.context / 8192 ||
            (misses as f64 - a.misses).abs() > 0.5 * a.misses.max(32.);
        let alpha = if a.trials == 0 { 1. } else if changed { 0.5 } else { 0.2 };
        a.ms += alpha * (ms - a.ms);
        a.misses += alpha * (misses as f64 - a.misses);
        a.context = context;
        for (j, prob) in a.prefix.iter_mut().enumerate() {
            *prob += alpha * (f64::from(accepted > j) - *prob);
        }
        a.trials += 1;
        self.steps += 1;
    }
}

// Index only committed history. A match must already have a successor.
// Store the most recent occurrence and take at most three known tokens.
#[derive(Default)]
pub struct Lookup {
    index: HashMap<[u32; 4], usize>,
    cursor: usize,
}

impl Lookup {
    pub fn predict(&mut self, history: &[u32], token: u32, limit: usize, eos: u32) -> Vec<u32> {
        for i in self.cursor..history.len().saturating_sub(4) {
            self.index.insert(history[i..i+4].try_into().unwrap(), i + 4);
        }
        self.cursor = history.len().saturating_sub(4);
        let Some(&[a,b,c]) = history.last_chunk::<3>() else { return vec![] };
        let Some(&i) = self.index.get(&[a,b,c,token]) else { return vec![] };
        history[i..].iter().copied().take(limit.min(3)).take_while(|&v| v != eos).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_actual_rate_and_revisits_losers() {
        let mut c = Controller::default();
        for _ in 0..160 {
            let i = c.choose(false);
            c.observe(i, i, [18., 40., 60., 81.][i], 25, 4096);
        }
        assert_eq!(c.current, 0);
        assert!(c.arms.iter().take(4).all(|a| a.trials > 2));
        for _ in 0..320 {
            let i = c.choose(false);
            c.observe(i, i, [25., 33., 37., 39.][i], 100, 32768);
        }
        assert_eq!(c.current, 3);
    }

    #[test]
    fn ignores_small_improvements() {
        let mut c = Controller::default();
        for _ in 0..2 {
            for i in 0..4 {
                c.observe(i, i, [20., 39., 65., 90.][i], 0, 64);
            }
        }
        assert_eq!(c.choose(false), 0);
    }

    #[test]
    fn no_future_tokens_or_eos() {
        let mut l = Lookup::default();
        let mut h = vec![1,2,3];
        assert!(l.predict(&h,4,3,9).is_empty());
        h.extend([4,5,6,9,1,2,3]);
        assert_eq!(l.predict(&h,4,3,9), [5,6]);
        assert_eq!(l.predict(&h,4,1,9), [5]);
        assert!(l.predict(&h,7,3,9).is_empty());
    }
}
