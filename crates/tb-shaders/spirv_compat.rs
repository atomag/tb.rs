//! Vulkan SPIR-V compatibility post-processing and layout validation.

use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn instructions(words: &[u32]) -> impl Iterator<Item = Result<&[u32], &'static str>> {
    let mut remaining = words.get(5..).unwrap_or_default();
    let mut valid_header = words.len() >= 5 && words[0] == 0x0723_0203;
    std::iter::from_fn(move || {
        if !valid_header {
            valid_header = true;
            remaining = &[];
            return Some(Err("invalid SPIR-V header"));
        }
        let count = (*remaining.first()? >> 16) as usize;
        if count == 0 || count > remaining.len() {
            remaining = &[];
            return Some(Err("invalid SPIR-V instruction length"));
        }
        let (instruction, rest) = remaining.split_at(count);
        remaining = rest;
        Some(Ok(instruction))
    })
}

fn reachable_types(graph: &BTreeMap<u32, Vec<u32>>, roots: Vec<u32>) -> BTreeSet<u32> {
    let mut pending = roots;
    let mut found = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if found.insert(id) {
            if let Some(children) = graph.get(&id) {
                pending.extend(children);
            }
        }
    }
    found
}

/// Select the minimum SPIR-V version for the emitted capabilities and strip
/// explicit layout decorations (`ArrayStride`, `MatrixStride`, `Offset`,
/// `RowMajor`, `ColMajor`) from types reachable only from `Workgroup` storage,
/// avoiding Vulkan `VUID-StandaloneSpirv-None-10684` while preserving all
/// explicit interface (`StorageBuffer`, `Uniform`, `PushConstant`, etc.) layouts.
#[allow(dead_code)]
pub(crate) fn vulkan_module(words: &[u32]) -> Result<Vec<u32>, &'static str> {
    const SPIRV_1_3: u32 = 0x0001_0300;
    const VULKAN_MEMORY_MODEL: u32 = 5345;
    const DEVICE_SCOPE: u32 = 5346;
    let mut vulkan_memory = false;
    let mut device_scope = false;
    let mut minimum_version = 0;
    let mut graph = BTreeMap::new();
    let mut shared = Vec::new();
    let mut external = Vec::new();
    let mut ops = Vec::new();
    for instruction in instructions(words) {
        let op = instruction?;
        ops.push(op);
        match (op[0] & 0xffff, &op[1..]) {
            (17, [61..=68 | 4433..=4436]) => minimum_version = SPIRV_1_3,
            (17, [VULKAN_MEMORY_MODEL]) => {
                minimum_version = SPIRV_1_3;
                vulkan_memory = true;
            }
            (17, [DEVICE_SCOPE]) => device_scope = true,
            (28 | 29, [id, element, ..]) => {
                graph.insert(*id, vec![*element]);
            }
            (30, [id, members @ ..]) => {
                graph.insert(*id, members.to_vec());
            }
            (32, [id, _, element]) => {
                graph.insert(*id, vec![*element]);
            }
            (59, [pointer, _, 4, ..]) => shared.push(*pointer),
            (71, [id, 2 | 3]) => external.push(*id),
            (59, [pointer, _, 2 | 9 | 12 | 5349, ..]) => external.push(*pointer),
            _ => {}
        }
    }
    let shared = reachable_types(&graph, shared);
    let external = reachable_types(&graph, external);
    let mut out = words[..5].to_vec();
    out[1] = out[1].max(minimum_version);
    if vulkan_memory && !device_scope {
        out.extend([0x0002_0011, DEVICE_SCOPE]);
    }
    for op in ops {
        let layout = match (op[0] & 0xffff, &op[1..]) {
            (71, [id, 6, _]) | (72, [id, _, 4 | 5 | 7 | 35, ..]) => Some(id),
            _ => None,
        };
        if layout.is_some_and(|id| shared.contains(id) && !external.contains(id)) {
            continue;
        }
        out.extend_from_slice(op);
    }
    Ok(out)
}

/// Verify that no type reachable from `Workgroup` storage carries an explicit
/// layout decoration (`ArrayStride`, `MatrixStride`, `Offset`, `RowMajor`,
/// `ColMajor`, `Block`, `BufferBlock`) without `WorkgroupMemoryExplicitLayoutKHR`.
#[allow(dead_code)]
pub(crate) fn validate_workgroup_layouts(bytes: &[u8]) -> Result<(), String> {
    const WORKGROUP_EXPLICIT_LAYOUT: u32 = 4428;
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err("invalid SPIR-V byte length".into());
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    let mut explicit_layout_cap = false;
    let mut graph = BTreeMap::new();
    let mut shared = Vec::new();
    let mut layout_decorations = Vec::new();
    for instruction in instructions(&words) {
        let op = instruction.map_err(str::to_owned)?;
        match (op[0] & 0xffff, &op[1..]) {
            (17, [WORKGROUP_EXPLICIT_LAYOUT]) => explicit_layout_cap = true,
            (28 | 29, [id, element, ..]) => {
                graph.insert(*id, vec![*element]);
            }
            (30, [id, members @ ..]) => {
                graph.insert(*id, members.to_vec());
            }
            (32, [id, _, element]) => {
                graph.insert(*id, vec![*element]);
            }
            (59, [pointer, _, 4, ..]) => shared.push(*pointer),
            (71, [id, dec @ (2 | 3 | 6), ..]) => layout_decorations.push((*id, *dec)),
            (72, [id, _, dec @ (4 | 5 | 7 | 35), ..]) => layout_decorations.push((*id, *dec)),
            _ => {}
        }
    }
    if explicit_layout_cap {
        return Ok(());
    }
    let shared = reachable_types(&graph, shared);
    for (id, dec) in layout_decorations {
        if shared.contains(&id) {
            return Err(format!(
                "type %{id} reachable from Workgroup storage has explicit layout decoration {dec}"
            ));
        }
    }
    Ok(())
}
