//! Preserve SPIR-V loop exits before Naga replaces branch targets with lexical breaks.

use std::collections::BTreeSet;
use std::path::Path;

#[path = "spirv_flow.rs"]
pub(crate) mod spirv_flow;

/// Slang wraps loops with early continues in a default-only switch. The
/// switch merge computes the next iteration's values and jumps to the
/// original continue block. Make that merge the continue target instead.
/// All edges, including the predecessor labels of every phi, stay intact.
pub fn normalize(path: &Path, bytes: &mut Vec<u8>) {
    let flow = spirv_flow::scan(bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    if flow.captured.is_empty() {
        return;
    }
    let mut remove = BTreeSet::new();
    for &(exit, update) in &flow.captured {
        let (header, latch, loop_at) = flow.loops[&exit];
        let Some(&(wrapper, merge_at)) = flow.wrappers.get(&update) else {
            panic!("{}: unsupported switch captures loop exit %{exit}", path.display());
        };
        assert!(
            flow.jumps.get(&header) == Some(&wrapper)
                && flow.jumps.get(&update) == Some(&latch)
                && flow.incoming.get(&latch) == Some(&1)
                && flow.jumps.get(&latch) == Some(&header),
            "{}: unsupported switch %{wrapper} around loop %{header}", path.display()
        );
        bytes[loop_at + 8..loop_at + 12].copy_from_slice(&update.to_le_bytes());
        // Replace OpSelectionMerge + OpSwitch with OpBranch to the same
        // default label. Keep the label operand and discard four words.
        let branch = (2 << 16) | spirv_flow::BRANCH;
        bytes[merge_at + 16..merge_at + 20].copy_from_slice(&branch.to_le_bytes());
        remove.insert(merge_at);
    }
    let mut start = 0;
    let mut end = 0;
    for at in remove {
        bytes.copy_within(start..at, end);
        end += at - start;
        start = at + 16;
    }
    bytes.copy_within(start.., end);
    bytes.truncate(end + bytes.len() - start);
    spirv_flow::validate(bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
}
