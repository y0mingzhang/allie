//! Which CPUs the threads are pinned to.

use std::collections::BTreeMap;
use std::fs::read_to_string;

use crate::pool::affinity;

fn number(path: String) -> Option<i32> {
    read_to_string(path).ok()?.trim().split([',', '-']).next()?.parse().ok()
}

fn node(cpu: i32) -> i32 {
    let names = std::fs::read_dir(format!("/sys/devices/system/cpu/cpu{cpu}")).into_iter().flatten().flatten();
    names.filter_map(|d| d.file_name().to_str()?.strip_prefix("node")?.parse().ok()).next().unwrap_or(0)
}

/// CPUs for n threads (0: as many as one NUMA node has of ours, a thread a core) and the last-level cache of each, numbered from 0. Of one
/// node if they fit, spread over its caches, every core's first hardware thread before the second ones.
pub fn choose(n: usize, of: Option<Vec<i32>>) -> Result<(Vec<i32>, Vec<i32>), String> {
    let ours = affinity();
    let ids = of.unwrap_or_else(|| ours.clone());
    if ids.is_empty() || ids.iter().any(|c| !ours.contains(c)) {
        return Err(format!("cpus {ids:?}: some of {ours:?}"));
    }
    let mut nodes: BTreeMap<i32, Vec<(bool, i32, i32)>> = BTreeMap::new(); // a second hardware thread?, cache, CPU
    for c in ids {
        let at = |s: &str| number(format!("/sys/devices/system/cpu/cpu{c}/{s}"));
        let second = at("topology/thread_siblings_list").is_some_and(|f| f != c);
        nodes.entry(node(c)).or_default().push((second, at("cache/index3/id").unwrap_or(0), c));
    }
    let mut nodes: Vec<_> = nodes.into_values().collect();
    nodes.sort_by_key(|v| std::cmp::Reverse(v.len()));
    let n = if n > 0 { n } else { nodes[0].iter().filter(|c| !c.0).count().max(1) };
    if nodes[0].len() >= n {
        nodes.truncate(1);
    }
    let mut out = Vec::new();
    for mut v in nodes {
        v.sort();
        let mut turn = BTreeMap::new(); // how many of its cache come before
        let mut order: Vec<_> = v.iter().map(|&(second, l3, c)| {
            let t = turn.entry((second, l3)).or_insert(0);
            *t += 1;
            (second, *t, l3, c)
        }).collect();
        order.sort();
        out.extend(order.iter().map(|&(_, _, l3, c)| (c, l3)));
    }
    out.truncate(n);
    let mut caches: Vec<i32> = out.iter().map(|c| c.1).collect();
    caches.sort();
    caches.dedup();
    Ok((out.iter().map(|c| c.0).collect(), out.iter().map(|c| caches.binary_search(&c.1).unwrap() as i32).collect()))
}
