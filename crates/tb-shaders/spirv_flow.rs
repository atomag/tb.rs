//! Shared control-flow checks for Slang output and external shader packs.

use std::collections::{BTreeMap, BTreeSet};

const LOOP_MERGE: u32 = 246;
const SELECTION_MERGE: u32 = 247;
const LABEL: u32 = 248;
pub(crate) const BRANCH: u32 = 249;
const BRANCH_CONDITIONAL: u32 = 250;
const SWITCH: u32 = 251;

#[derive(Default)]
pub(crate) struct Flow {
    // Merge label -> header, continue target for loops, and byte offset.
    pub(crate) loops: BTreeMap<u32, (u32, u32, usize)>,
    pub(crate) wrappers: BTreeMap<u32, (u32, usize)>,
    pub(crate) jumps: BTreeMap<u32, u32>,
    pub(crate) incoming: BTreeMap<u32, usize>,
    // (intended loop exit, nearest lexical break target).
    pub(crate) captured: BTreeSet<(u32, u32)>,
}

// Callers check the complete instruction length before reading operands.
fn word(bytes: &[u8], index: usize) -> u32 {
    let start = index * 4;
    u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
}

// An old TB pack can contain SPIR-V re-emitted after Naga already lost
// the original break. Naga 30 inserts a 64-bit countdown before the body.
// Its OpLoad, OpIEqual, OpAll and OpSelectionMerge do not supply a real exit.
fn counter_test(prefix: &[u8], condition: u32) -> bool {
    prefix.len() == (4 + 5 + 4 + 3) * 4
        && word(prefix, 0) == ((4 << 16) | 61)
        && word(prefix, 4) == ((5 << 16) | 170)
        && word(prefix, 9) == ((4 << 16) | 155)
        && word(prefix, 13) == ((3 << 16) | SELECTION_MERGE)
        && word(prefix, 2) == word(prefix, 8)
        && word(prefix, 6) == word(prefix, 12)
        && word(prefix, 11) == condition
}

pub(crate) fn scan(bytes: &[u8]) -> Result<Flow, String> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) || word(bytes, 0) != 0x0723_0203 {
        return Err("invalid SPIR-V header or length".into());
    }
    let mut flow = Flow::default();
    let mut exits = BTreeSet::new();
    // SPIR-V lists dominators before their children. A merge resumes its
    // header's outer scope even if it precedes the body in the binary.
    let mut scopes = BTreeMap::new();
    let (mut label, mut scope) = (0, 0);
    let mut selection = None;
    let mut offset = 20;
    let mut block_start = offset;
    while offset < bytes.len() {
        let data = &bytes[offset..];
        let count = (word(data, 0) >> 16) as usize;
        if count == 0 || count > data.len() / 4 {
            return Err(format!("invalid SPIR-V instruction length at byte {offset}"));
        }
        let op = word(data, 0) & 0xffff;
        let instruction = &data[..count * 4];
        let operand = |i| word(instruction, i);
        let mut targets = 0..0;
        let mut step = 1;
        match (op, count) {
            (LABEL, 2) => {
                label = operand(1);
                scope = scopes.get(&label).copied().unwrap_or(0);
                selection = None;
                block_start = offset + 8;
            }
            (LOOP_MERGE, 4..) => {
                let (exit, latch) = (operand(1), operand(2));
                flow.loops.insert(exit, (label, latch, offset));
                scopes.insert(exit, scope);
                scope = exit;
                scopes.insert(latch, scope);
            }
            (SELECTION_MERGE, 3) => {
                scopes.insert(operand(1), scope);
                selection = Some((operand(1), offset, operand(2)));
            }
            (BRANCH, 2) => {
                flow.jumps.insert(label, operand(1));
                targets = 1..2;
            }
            (BRANCH_CONDITIONAL, 4 | 6) => targets = 2..4,
            (SWITCH, 3..) if count % 2 == 1 => {
                let (merge, at, control) = selection.ok_or("missing switch merge")?;
                scope = merge;
                if count == 3 && offset == at + 12 && control == 0 {
                    flow.wrappers.insert(scope, (label, at));
                }
                // The shader profile and Naga use 32-bit switch literals.
                targets = 2..count;
                step = 2;
            }
            (LOOP_MERGE..=SWITCH, _) => {
                return Err(format!("invalid SPIR-V control instruction {op} at byte {offset}"));
            }
            _ => {}
        }
        for index in targets.step_by(step) {
            let target = operand(index);
            if let Some(&(header, _, _)) = flow.loops.get(&target) {
                if scope != target {
                    flow.captured.insert((target, scope));
                }
                let counter = op == BRANCH_CONDITIONAL && index == 2
                    && flow.jumps.get(&header) == Some(&label)
                    && counter_test(&bytes[block_start..offset], operand(1));
                if !counter {
                    exits.insert(target);
                }
            }
            scopes.entry(target).or_insert(scope);
            *flow.incoming.entry(target).or_default() += 1;
        }
        offset += count * 4;
    }
    for exit in flow.loops.keys() {
        if !exits.contains(exit) {
            return Err(format!("SPIR-V loop has no shader exit to %{exit}"));
        }
    }
    Ok(flow)
}

pub(crate) fn validate(bytes: &[u8]) -> Result<(), String> {
    let flow = scan(bytes)?;
    if let Some((exit, scope)) = flow.captured.first() {
        return Err(format!("SPIR-V loop exit %{exit} captured by %{scope}"));
    }
    Ok(())
}
