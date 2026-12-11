//! Where a token's time goes. Off unless ADA_PROFILE is set: each mark waits for the GPU, which itself costs time.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Instant;

thread_local! {
    static TOTALS: RefCell<(Option<Instant>, BTreeMap<&'static str, f64>)> = RefCell::new((None, BTreeMap::new()));
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ADA_PROFILE").is_some())
}

/// Charges the time since the previous mark to `section`.
pub fn mark(section: &'static str) {
    TOTALS.with(|t| {
        let (last, totals) = &mut *t.borrow_mut();
        let now = Instant::now();
        if let Some(l) = last {
            *totals.entry(section).or_default() += (now - *l).as_secs_f64();
        }
        *last = Some(now);
    });
}

pub fn report(tokens: usize) {
    TOTALS.with(|t| {
        for (name, seconds) in &t.borrow().1 {
            eprintln!("  {name:14} {:7.2} ms/token", seconds * 1e3 / tokens as f64);
        }
    });
}
