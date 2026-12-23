//! The environment, read once. ADA_* settings are looked up on per-layer and per-matrix paths, and std::env::var
//! takes a lock, scans the whole environment and allocates a String on every call. The engine never changes its own
//! environment, so one snapshot at first use answers every later lookup with a hash probe and no allocation.

use std::collections::HashMap;
use std::sync::OnceLock;

fn all() -> &'static HashMap<String, String> {
    static ENV: OnceLock<HashMap<String, String>> = OnceLock::new();
    ENV.get_or_init(|| std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?))).collect())
}

/// The value of `name`, if it is set (and valid UTF-8).
pub fn var(name: &str) -> Option<&'static str> {
    all().get(name).map(String::as_str)
}

/// Whether `name` is set at all.
pub fn has(name: &str) -> bool {
    all().contains_key(name)
}

/// Settings that only report or skip start-up work and never change what is computed: left out of `ada_settings`.
const DIAGNOSTIC: &[&str] = &["ADA_LIVE_STATS", "ADA_VERIFY_TRACE", "ADA_KPROF", "ADA_KPROF_PROMPT", "ADA_PROFILE", "ADA_MTP_STATS", "ADA_LAUNCHES",
    "ADA_CPU_TIME", "ADA_PLE_TIME", "ADA_ACTIVITY", "ADA_NO_WARMUP", "ADA_NO_SNAPSHOT_FILE", "ADA_MAIN_CPU", "ADA_COPY_THREADS", "ADA_AUDIT",
    "ADA_LC_DUMP", "ADA_LC_DUMP_TOKENS", "ADA_GAPS", "ADA_FREEZE_PROFILE", "ADA_PLE_DUMP", "ADA_PLE_DUMP_MAX",
    "ADA_PREFIX_FILE", "ADA_DFLASH_STATS"];

/// Every ADA_* setting that can change what is computed, sorted by name (what a saved file's identity records).
pub fn ada_settings() -> Vec<(&'static str, &'static str)> {
    let mut v: Vec<_> = all().iter().filter(|(k, _)| k.starts_with("ADA_") && !DIAGNOSTIC.contains(&k.as_str())).map(|(k, v)| (k.as_str(), v.as_str())).collect();
    v.sort_unstable();
    v
}

/// Whether `name` is set to exactly `value`.
pub fn is(name: &str, value: &str) -> bool {
    var(name) == Some(value)
}
