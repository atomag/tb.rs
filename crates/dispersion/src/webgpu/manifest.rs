// SPDX-License-Identifier: LGPL-3.0-or-later
//! The pack writer and the external loader use the same standalone module inventory.

use std::collections::BTreeMap;

// DSPVPK01 fixes the writer order. TB owns the resident D4 module.
pub(super) const MODULES: [(&str, &str); 8] = [
    ("d3_molecular", "d3/webgpu/d3.slang"),
    ("d3_periodic", "d3/webgpu/periodic.slang"),
    ("d4_standalone", "d4/shaders/standalone.slang"),
    ("d4_reference", "d4/shaders/gxtb_response_d4_factors.slang"),
    ("d4_geometry", "d4/shaders/gxtb_response_d4_geometry.slang"),
    ("d4_periodic_fast", "d4/shaders/d4_periodic_fast.slang"),
    ("d4_eeq2019", "d4/shaders/eeq2019.slang"),
    ("d4_eeq_bulk", "d4/shaders/eeq_bulk.slang"),
];

pub(super) type Entry = (&'static str, [u32; 3]);

pub(super) fn entries() -> BTreeMap<&'static str, Vec<Entry>> {
    let mut modules = BTreeMap::<_, Vec<Entry>>::new();
    for (index, raw) in include_str!("../../shaders.txt").lines().enumerate() {
        let line = raw.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let fields = line.split_whitespace().collect::<Vec<_>>();
        let [source, entry, _, x, y, z] = fields[..] else {
            panic!("shaders.txt:{} requires six fields", index + 1);
        };
        let size = [x, y, z].map(|n| {
            n.parse::<u32>()
                .unwrap_or_else(|error| panic!("shaders.txt:{}: {error}", index + 1))
        });
        modules.entry(source).or_default().push((entry, size));
    }
    modules
}
