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

fn min_drafts() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| crate::flags::var("ADA_SPEC_MIN").and_then(|v| v.parse().ok()).unwrap_or(if crate::engine::hybrid::on() { 1usize } else { 0 }).min(3))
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
        // ADA_SPEC_MIN: the fewest drafts an MTP step makes (default 1: with checks this cheap a plain step never pays
        // when a draft is kept even 1 time in 6; 0 restores the plain-step arm)
        let lo = min_drafts();
        if let Some(i) = (lo..count).find(|&i| self.arms[i].trials < 2) {
            return i;
        }
        if self.steps % 32 == 0 {
            return lo + (self.steps / 32) % (count - lo);
        }
        if self.current >= count || self.current < lo { self.current = lo; }
        let best = (lo..count).max_by(|&a, &b|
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

/// Index only the current request's committed prompt and accepted history.
/// Follow a bounded chain so boilerplate with different identifiers can
/// propose the shared text but stop before an ambiguous branch.
#[derive(Default)]
pub struct Suffix {
    last: HashMap<[u32; 4], usize>,
    previous: Vec<usize>,
}

impl Suffix {
    pub fn predict(&mut self, history: &[u32], token: u32, limit: usize, eos: u32, minimum: usize) -> Vec<u32> {
        if limit == 0 { return Vec::new(); }
        for i in self.previous.len()..history.len().saturating_sub(4) {
            let key = history[i..i+4].try_into().unwrap();
            self.previous.push(self.last.insert(key, i).unwrap_or(usize::MAX));
        }
        let Some(&[a,b,c]) = history.last_chunk::<3>() else { return vec![] };
        let Some(&first) = self.last.get(&[a,b,c,token]) else { return vec![] };
        let mut pos = first;
        let mut best = 0;
        let mut prefix = &history[..0];
        for _ in 0..16 {
            let depth = 4 + history[..pos].iter().rev()
                .zip(history[..history.len()-3].iter().rev()).take(28)
                .take_while(|(x,y)| x == y).count();
            let tail = &history[pos+4..];
            let seq = &tail[..tail.len().min(limit).min(3)];
            if depth > best {
                best = depth;
                prefix = seq;
            } else if depth == best {
                let common = prefix.iter().zip(seq).take_while(|(x,y)| x == y).count();
                prefix = &prefix[..common];
            }
            pos = self.previous[pos];
            if pos == usize::MAX { break; }
        }
        if best < minimum { return vec![]; }
        prefix.iter().copied().take_while(|&v| v != eos).collect()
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
    fn suffix_rejects_ambiguous_tokens() {
        let mut s = Suffix::default();
        let history = [1,2,3,4,5,6,7,8,10, 1,2,3,4,5,6,7,8,11, 1,2,3,4,5];
        assert_eq!(s.predict(&history,6,3,99,6), [7,8]);
        assert!(s.predict(&history,6,3,99,12).is_empty());
        assert_eq!(s.predict(&history,6,1,99,6), [7]);
        assert_eq!(s.predict(&history,6,3,8,6), [7]);
        assert!(s.predict(&history,6,0,99,6).is_empty());
        assert!(s.predict(&history,12,3,99,6).is_empty());
    }

    #[test]
    fn suffix_prefers_longer_match_and_never_reads_uncommitted_tokens() {
        let mut s = Suffix::default();
        let history = [0,1,2,3,4,5,6,7,8,9, 20,1,2,3,4,5,6,11,12,13, 0,1,2,3,4,5];
        assert_eq!(s.predict(&history,6,3,99,6), [7,8,9]);
        assert!(Suffix::default().predict(&[1,2,3,4,5,1,2,3],4,3,99,6).is_empty());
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
