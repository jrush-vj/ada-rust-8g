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

const CAL_BINS: usize = 12;

#[derive(Clone, Copy, Default)]
struct Bin {
    right: f64,
    seen: f64,
}

/// P115: per-draft-position calibration of the drafter's top probability to the chance that
/// the main model keeps that draft when reached. Exponential decay (0.99) tracks drift.
#[derive(Default)]
struct Fit {
    bins: [[Bin; CAL_BINS]; 3],
}

impl Fit {
    fn bin(p: f32) -> usize {
        ((f64::from(p).clamp(0.0, 1.0) * CAL_BINS as f64) as usize).min(CAL_BINS - 1)
    }

    /// Smoothed acceptance estimate: the raw probability is the prior (weight 2).
    fn rate(&self, pos: usize, p: f32) -> f64 {
        let p = f64::from(p).clamp(0.0, 1.0);
        let b = Self::bin(p as f32);
        let bin = self.bins[pos.min(2)][b];
        (bin.right + 2.0 * p) / (bin.seen + 2.0)
    }

    fn observe(&mut self, pos: usize, p: f32, kept: bool) {
        let b = Self::bin(p);
        let bin = &mut self.bins[pos.min(2)][b];
        bin.seen = bin.seen * 0.99 + 1.0;
        bin.right = bin.right * 0.99 + if kept { 1.0 } else { 0.0 };
    }
}

#[derive(Default)]
pub struct Controller {
    arms: [Arm; 5],
    current: usize,
    steps: usize,
    fit: Fit,
}

impl Controller {
    /// Estimated cost of a step that verified `depth` drafts, from observed arm timings,
    /// linearly extrapolated to arms not tried yet.
    fn cost(&self, depth: usize) -> f64 {
        if self.arms[depth].trials > 0 && self.arms[depth].ms > 0.0 {
            return self.arms[depth].ms;
        }
        let known: Vec<(f64, f64)> = self.arms.iter().enumerate()
            .filter(|(_, a)| a.trials > 0 && a.ms > 0.0)
            .map(|(d, a)| (d as f64, a.ms)).collect();
        if known.is_empty() { return 35.0 + 8.0 * depth as f64; }
        let (x0, y0) = known[0];
        let (x1, y1) = known[known.len() - 1];
        let slope = if (x1 - x0).abs() > 0.5 && y1 > y0 {
            ((y1 - y0) / (x1 - x0)).clamp(2.0, 20.0)
        } else { 8.0 };
        (y0 + slope * (depth as f64 - x0)).max(1.0)
    }

    /// True while the confidence controller still needs to try an arm or is due its
    /// periodic revisit, so the caller should allow the full draft window.
    pub fn probing(&self) -> bool {
        (1..=3).any(|d| self.arms[d].trials < 3) || (self.steps > 0 && self.steps % 32 == 0)
    }

    /// P115: choose how many of the `probs.len()` already-drafted tokens to verify.
    /// Expected tokens at depth d is 1 + sum_{j<d} prod_{i<=j} calibrated_rate(i, p_i);
    /// score is expected tokens per estimated step ms. Explores each depth briefly and
    /// revisits periodically, with the same 5% switch hysteresis as the cost controller.
    pub fn choose_conf(&mut self, probs: &[f32], allow_plain: bool) -> usize {
        let lo = if allow_plain { 0 } else { min_drafts() };
        let hi = probs.len().min(3);
        if hi <= lo { return hi; }
        if let Some(d) = (lo..=hi).find(|&d| self.arms[d].trials < 3) {
            return d;
        }
        if self.steps > 0 && self.steps % 32 == 0 {
            return lo + (self.steps / 32) % (hi - lo + 1);
        }
        let mut expected = [1.0f64; 4];
        let mut reach = 1.0f64;
        for j in 0..hi {
            reach *= self.fit.rate(j, probs[j]);
            expected[j + 1] = expected[j] + reach;
        }
        let score = |c: &Self, d: usize| expected[d] / c.cost(d).max(0.001);
        if self.current < lo || self.current > hi { self.current = lo; }
        let best = (lo..=hi).max_by(|&a, &b| score(self, a).total_cmp(&score(self, b))).unwrap();
        if score(self, best) > 1.05 * score(self, self.current) {
            self.current = best;
        }
        self.current
    }

    /// Observe a calibrated step: `probs[j]` is the drafter's top probability for draft j.
    /// Only drafts actually tried (up to and including the first rejected one) say anything
    /// about that position's acceptance.
    pub fn observe_conf(&mut self, arm: usize, accepted: usize, ms: f64, misses: u64, context: usize, probs: &[f32]) {
        self.observe(arm, accepted, ms, misses, context);
        let tried = arm.min(accepted + 1).min(probs.len());
        for (j, &p) in probs.iter().enumerate().take(tried) {
            self.fit.observe(j, p, j < accepted);
        }
    }
    // Pool evidence by draft position across depths. A depth-one check
    // says nothing about the second draft. Keep timings depth-specific.
    fn budget_rate(&self, depth: usize) -> f64 {
        let mut tokens = 1.0;
        let mut ceiling = 1.0_f64;
        for j in 0..depth {
            let mut weight = 0;
            let mut kept = 0.0;
            for arm in &self.arms[j+1..=3] {
                let w = arm.trials.min(8);
                weight += w;
                kept += arm.prefix[j] * w as f64;
            }
            ceiling = ceiling.min(kept / weight.max(1) as f64);
            tokens += ceiling;
        }
        tokens / self.arms[depth].ms.max(0.001)
    }

    pub fn budget(&mut self, allow_plain: bool) -> usize {
        let lo = if allow_plain { 0 } else { min_drafts() };
        if let Some(d) = (lo..=3).find(|&d| self.arms[d].trials < 3) {
            return d;
        }
        if self.steps % 32 == 0 { return lo + (self.steps / 32) % (4 - lo); }
        self.current = self.current.clamp(lo, 3);
        let best = (lo..=3).max_by(|&a,&b| self.budget_rate(a).total_cmp(&self.budget_rate(b))).unwrap();
        if self.budget_rate(best) > 1.05 * self.budget_rate(self.current) {
            self.current = best;
        }
        self.current
    }

    pub fn choose(&mut self, lookup: bool) -> usize {
        self.choose_from(lookup, min_drafts())
    }

    fn choose_from(&mut self, lookup: bool, lo: usize) -> usize {
        let count = if lookup { 5 } else { 4 };
        // ADA_SPEC_MIN: the fewest drafts an MTP step makes (default 1: with checks this cheap a plain step never pays
        // when a draft is kept even 1 time in 6; 0 restores the plain-step arm)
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

/// Prompt-only continuation proposals. A short match is useful for verbatim
/// extraction but only when the best occurrences agree about what follows.
pub struct PromptDraft {
    last: HashMap<[u32; 2], usize>,
    previous: Vec<usize>,
    len: usize,
    cooldown: usize,
    rejected: usize,
}

impl PromptDraft {
    pub fn new(prompt: &[u32]) -> Self {
        let mut last = HashMap::new();
        let mut previous = Vec::with_capacity(prompt.len());
        for (i, pair) in prompt.windows(2).enumerate() {
            previous.push(last.insert([pair[0], pair[1]], i).unwrap_or(usize::MAX));
        }
        Self { last, previous, len: prompt.len(), cooldown: 0, rejected: 0 }
    }

    pub fn predict(&mut self, history: &[u32], token: u32, room: usize, eos: u32) -> Vec<u32> {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return vec![];
        }
        if room < 2 || history.is_empty() || history.len() < self.len { return vec![]; }
        let Some(mut pos) = self.last.get(&[history[history.len() - 1], token]).copied() else { return vec![] };
        let mut best = 0;
        let mut shared = &history[..0];
        for _ in 0..16 {
            let depth = 2 + history[..pos].iter().rev().zip(history[..history.len()-1].iter().rev())
                .take(14).take_while(|(x,y)| x == y).count();
            let tail = &history[pos+2..self.len.min(pos+2+room.min(3))];
            if depth > best {
                best = depth;
                shared = tail;
            } else if depth == best {
                let equal = shared.iter().zip(tail).take_while(|(x,y)| x == y).count();
                shared = &shared[..equal];
            }
            pos = self.previous[pos];
            if pos == usize::MAX {
                let n = shared.iter().take_while(|&&v| v != eos).count();
                // After repeated failures, require stronger evidence of copying.
                // A longer match can still restart extraction later in the reply.
                let minimum = if self.rejected >= 2 { 5 } else { 2 };
                return if n >= 2 && best >= minimum { shared[..n].to_vec() } else { vec![] };
            }
        }
        vec![] // too frequent to establish agreement within the search budget
    }

    pub fn observe(&mut self, kept: usize) {
        if kept == 0 {
            self.rejected = (self.rejected + 1).min(5);
            self.cooldown = (1 << (self.rejected + 1)) - 1;
        } else {
            self.rejected = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_drafts_are_bounded_and_unambiguous() {
        let h = [0,1,2,3,4,5, 9,1,2,3,4,6, 7,1];
        let mut d = PromptDraft::new(&h);
        assert_eq!(d.predict(&h,2,3,99), [3,4]);
        assert!(d.predict(&h,2,3,4).is_empty());
        assert!(d.predict(&h,2,1,99).is_empty());
        let mut more = h.to_vec();
        more.extend([9,1]);
        assert_eq!(d.predict(&more,2,3,99), [3,4,6]);
        assert_eq!(d.predict(&more,2,2,99), [3,4]);
        d.observe(0);
        for _ in 0..3 { assert!(d.predict(&more,2,3,99).is_empty()); }
        assert_eq!(d.predict(&more,2,3,99), [3,4,6]);
        d.observe(0);
        for _ in 0..8 { assert!(d.predict(&more,2,3,99).is_empty()); }
        d.observe(2);
        assert_eq!(d.predict(&more,2,3,99), [3,4,6]);
        let repeated = [1; 40];
        assert!(PromptDraft::new(&repeated).predict(&repeated,1,3,99).is_empty());
    }

    #[test]
    fn prefers_actual_rate_and_revisits_losers() {
        let mut c = Controller::default();
        for _ in 0..160 {
            let i = c.choose_from(false, 0);
            c.observe(i, i, [18., 40., 60., 81.][i], 25, 4096);
        }
        assert_eq!(c.current, 0);
        assert!(c.arms.iter().take(4).all(|a| a.trials > 2));
        for _ in 0..320 {
            let i = c.choose_from(false, 0);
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
        assert_eq!(c.choose_from(false, 0), 0);
        assert_eq!(c.choose_from(false, 1), 1);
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

#[test]
fn confidence_controller_calibrates_and_picks_depth() {
    let mut c = Controller::default();
    for d in 1..=3 { c.observe(d, d, 20.0 + 5.0 * d as f64, 0, 0); }
    for d in 1..=3 { c.observe_conf(d, 0, 30.0, 0, 0, &[0.2, 0.2, 0.2]); }
    assert!((c.fit.rate(1, 0.2) - 0.2).abs() < 1e-6, "positions after the first rejection are not observed");
    assert!(c.fit.rate(0, 0.2) < 0.2);
    for _ in 0..8 { c.observe_conf(3, 3, 35.0, 0, 0, &[0.9, 0.9, 0.9]); }
    assert!(c.fit.rate(2, 0.9) > 0.85);
    let mut low = Controller::default();
    let mut high = Controller::default();
    for _ in 0..3 {
        for d in 1..=3 {
            low.observe(d, 0, 20.0 + 20.0 * d as f64, 0, 0);
            high.observe(d, d, 20.0 + 5.0 * d as f64, 0, 0);
        }
    }
    assert_eq!(low.choose_conf(&[0.02, 0.02, 0.02], false), 1);
    assert_eq!(high.choose_conf(&[0.99, 0.99, 0.99], false), 3);
}

#[test]
fn budget_ignores_unattempted_positions_and_reacts_to_cost() {
    let mut c = Controller::default();
    for _ in 0..4 {
        for d in 0..=3 { c.observe(d, d, [10., 11., 12., 13.][d], 0, 0); }
    }
    assert!((c.budget_rate(3) - 4./13.).abs() < 1e-9);
    assert_eq!(c.budget(true), 3);
    for _ in 0..9 {
        for d in 1..=3 { c.observe(d, 0, 40., 0, 0); }
    }
    assert_eq!(c.budget(true), 0);
}
