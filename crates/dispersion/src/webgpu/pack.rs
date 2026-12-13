// SPDX-License-Identifier: LGPL-3.0-or-later
//! Validate the entire DSPVPK01 inventory before the first pipeline uses it.

use std::{collections::BTreeMap, ops::Range};

#[path = "manifest.rs"]
mod manifest;
#[path = "../../../tb-shaders/spirv_flow.rs"]
mod spirv_flow;

pub(super) type Ranges = BTreeMap<&'static str, Range<usize>>;

pub(super) fn ranges(bytes: &[u8]) -> Result<Ranges, String> {
    let delim = bytes
        .windows(2)
        .position(|w| w == b"\n\n")
        .ok_or("missing header")?;
    let header = std::str::from_utf8(&bytes[..delim]).map_err(|_| "invalid header encoding")?;
    let mut lines = header.lines();
    if lines.next() != Some("DSPVPK01") {
        return Err("invalid DSPVPK01 magic".into());
    }
    let count = lines
        .next()
        .and_then(|line| line.strip_prefix("count="))
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or("invalid count")?;
    if count != manifest::MODULES.len() {
        return Err(format!(
            "expected {} modules, found {count}",
            manifest::MODULES.len()
        ));
    }

    let mut ranges = Ranges::new();
    for line in lines {
        let (key, fields) = line.split_once('\t').ok_or("missing module range")?;
        let &(name, _) = manifest::MODULES
            .iter()
            .find(|(name, _)| *name == key)
            .ok_or_else(|| format!("unknown module {key}"))?;
        if ranges.contains_key(name) {
            return Err(format!("duplicate module {name}"));
        }
        let (offset, length) = fields.split_once('\t').ok_or("missing length")?;
        let offset = offset.parse::<usize>().map_err(|_| "invalid offset")?;
        let length = length.parse::<usize>().map_err(|_| "invalid length")?;
        let start = (delim + 2).checked_add(offset).ok_or("offset overflow")?;
        let end = start.checked_add(length).ok_or("length overflow")?;
        if end > bytes.len() || length == 0 {
            return Err(format!("invalid range for {name}"));
        }
        if ranges.values().any(|r| start < r.end && r.start < end) {
            return Err(format!("overlapping range for {name}"));
        }
        ranges.insert(name, start..end);
    }
    if ranges.len() != count {
        return Err(format!("declared {count} modules, found {}", ranges.len()));
    }

    let catalog = manifest::entries();
    for (name, source) in manifest::MODULES {
        let range = ranges
            .get(name)
            .ok_or_else(|| format!("missing module {name}"))?;
        let entries = catalog
            .get(source)
            .ok_or_else(|| format!("missing {source} in shaders.txt"))?;
        let module = &bytes[range.clone()];
        validate_entries(module, entries)
            .and_then(|()| spirv_flow::validate(module))
            .map_err(|error| format!("{name}: {error}"))?;
    }
    Ok(ranges)
}

// Each module declares multiple compute functions. LocalSize refers to the function
// ID, so declaration order cannot identify the workgroup. wgpu validates the body.
fn validate_entries(bytes: &[u8], entries: &[manifest::Entry]) -> Result<(), String> {
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const GL_COMPUTE: u32 = 5;
    const LOCAL_SIZE: u32 = 17;
    if bytes.len() < 20
        || !bytes.len().is_multiple_of(4)
        || !bytes.starts_with(&0x0723_0203u32.to_le_bytes())
    {
        return Err("invalid SPIR-V header or length".into());
    }
    let mut expected = entries.iter().copied().collect::<BTreeMap<_, _>>();
    if expected.len() != entries.len() {
        return Err("duplicate entry in shaders.txt".into());
    }
    let mut functions = BTreeMap::new();
    let mut data = &bytes[20..];
    while !data.is_empty() {
        let word = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
        let words = (word(0) >> 16) as usize;
        if words == 0 || words * 4 > data.len() {
            return Err("invalid SPIR-V instruction length".into());
        }
        match word(0) & 0xffff {
            OP_ENTRY_POINT => {
                if words < 4 || word(1) != GL_COMPUTE {
                    return Err("expected a compute entry".into());
                }
                let raw = &data[12..words * 4];
                let end = raw
                    .iter()
                    .position(|&b| b == 0)
                    .ok_or("unterminated entry name")?;
                let name = std::str::from_utf8(&raw[..end]).map_err(|_| "invalid entry name")?;
                let size = expected
                    .remove(name)
                    .ok_or_else(|| format!("unexpected or duplicate entry {name}"))?;
                if functions.insert(word(2), (name, Some(size))).is_some() {
                    return Err(format!("duplicate entry ID for {name}"));
                }
            }
            OP_EXECUTION_MODE if words < 3 => return Err("invalid execution mode".into()),
            OP_EXECUTION_MODE if word(2) == LOCAL_SIZE => {
                let (name, size) = functions.get_mut(&word(1)).ok_or("unknown LocalSize ID")?;
                if words != 6 || size.take() != Some([word(3), word(4), word(5)]) {
                    return Err(format!("incorrect or duplicate workgroup size for {name}"));
                }
            }
            _ => {}
        }
        data = &data[words * 4..];
    }
    if let Some(name) = expected.keys().next() {
        return Err(format!("missing entry {name}"));
    }
    for (name, size) in functions.values() {
        if size.is_some() {
            return Err(format!("missing workgroup size for {name}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::ranges;

    const PACK: &[u8] = include_bytes!(concat!(env!("ATOMLI_SHADER_DIR"), "/dispersion-shaders.spvpack"));

    #[test]
    fn pack_requires_eight_distinct_modules_and_disjoint_ranges() {
        assert_eq!(ranges(PACK).unwrap().len(), 8);
        let end = PACK.windows(2).position(|w| w == b"\n\n").unwrap();
        let header = std::str::from_utf8(&PACK[..end]).unwrap();
        let reject = |changed: String, reason: &str| {
            let mut bytes = changed.into_bytes();
            bytes.extend_from_slice(&PACK[end..]);
            let error = ranges(&bytes).unwrap_err();
            assert!(error.contains(reason), "{error}");
        };
        reject(header.replace("count=8", "count=7"), "expected 8 modules");
        reject(header.rsplit_once('\n').unwrap().0.to_owned(), "found 7");
        reject(header.replace("d3_periodic", "d3_molecular"), "duplicate module");
        reject(header.replace("d4_reference", "d4_unknown"), "unknown module");
        let row = header.lines().nth(3).unwrap();
        for (offset, length, reason) in [
            (usize::MAX, 4, "offset overflow"),
            (0, usize::MAX, "length overflow"),
            (0, 4, "overlapping range"),
        ] {
            reject(header.replace(row, &format!("d3_periodic\t{offset}\t{length}")), reason);
        }
        assert!(ranges(&PACK[..PACK.len() - 1]).unwrap_err().contains("invalid range"));
    }

    #[test]
    fn pack_matches_compute_names_and_local_sizes_by_function_id() {
        let range = ranges(PACK).unwrap()["d3_periodic"].clone();
        let mut bytes = PACK.to_vec();
        // This module mixes 1x1, 8x8 and 64x1 workgroups. Find the 8x8 entry by name.
        let mut pos = range.start + 20;
        let mut function = None;
        let mut entry = None;
        let mut local_size = None;
        while pos < range.end {
            let word = |i: usize| {
                let start = pos + i * 4;
                u32::from_le_bytes(PACK[start..start + 4].try_into().unwrap())
            };
            match word(0) & 0xffff {
                15 if PACK[pos + 12..].starts_with(b"periodic_c6_pairs\0") => {
                    entry = Some(pos);
                    function = Some(word(2));
                }
                16 if word(2) == 17 && Some(word(1)) == function => local_size = Some(pos),
                _ => {}
            }
            pos += (word(0) >> 16) as usize * 4;
        }
        let entry = entry.unwrap();
        let size = local_size.unwrap();
        for (offset, reason) in [
            (entry + 4, "expected a compute entry"),
            (entry + 12, "unexpected or duplicate entry"),
            (size + 16, "workgroup size for periodic_c6_pairs"),
            (size + 8, "missing workgroup size for periodic_c6_pairs"),
        ] {
            bytes[offset] ^= 1;
            let error = ranges(&bytes).unwrap_err();
            assert!(error.contains(reason), "{error}");
            bytes[offset] = PACK[offset];
        }
    }
}
