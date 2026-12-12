#[path = "../loop_exits.rs"]
mod loop_exits;

use loop_exits::spirv_flow;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::Statement;
use std::path::Path;

#[test]
fn slang_switch_preserves_loop_exit_and_continue_predecessors() {
    // Reduced coordination_weights control flow. The outer switch models
    // an inlined function. Only the switch inside the loop captures a break.
    let words: &[u32] = &[
        0x07230203, 0x00010300, 0, 26, 0,
        0x0002_0011, 1, // OpCapability Shader
        0x0003_000e, 0, 1, // OpMemoryModel Logical GLSL450
        0x0005_000f, 5, 8, 0x6e69616d, 0, // OpEntryPoint GLCompute %8 "main"
        0x0006_0010, 8, 17, 1, 1, 1, // OpExecutionMode LocalSize
        0x0002_0013, 1, // void
        0x0002_0014, 2, // bool
        0x0004_0015, 3, 32, 0, // uint
        0x0003_0021, 4, 1, // void()
        0x0004_002b, 3, 5, 0,
        0x0004_002b, 3, 6, 1,
        0x0004_002b, 3, 7, 3,
        0x0005_0036, 1, 8, 0, 4, // OpFunction
        0x0002_00f8, 9,
        0x0003_00f7, 24, 0,
        0x0003_00fb, 5, 25, // outer switch
        0x0002_00f8, 25,
        0x0002_00f9, 10,
        0x0002_00f8, 10,
        0x0007_00f5, 3, 11, 5, 25, 20, 21, // i = phi(0, next)
        0x0004_00f6, 16, 21, 0, // OpLoopMerge
        0x0002_00f9, 12,
        0x0002_00f8, 12,
        0x0003_00f7, 19, 0,
        0x0003_00fb, 5, 13, // loop wrapper
        0x0002_00f8, 13,
        0x0005_00b0, 2, 14, 11, 7, // i < 3
        0x0003_00f7, 15, 0,
        0x0004_00fa, 14, 15, 16, // false exits the loop
        0x0002_00f8, 16,
        0x0002_00f9, 24,
        0x0002_00f8, 15,
        0x0005_00aa, 2, 17, 11, 5, // i == 0
        0x0003_00f7, 18, 0,
        0x0004_00fa, 17, 22, 18,
        0x0002_00f8, 22,
        0x0002_00f9, 19, // early continue
        0x0002_00f8, 18,
        0x0002_00f9, 19, // normal update
        0x0002_00f8, 19,
        0x0007_00f5, 3, 23, 6, 22, 7, 18, // step = phi(1, 3)
        0x0005_0080, 3, 20, 11, 23, // next = i + step
        0x0002_00f9, 21,
        0x0002_00f8, 21,
        0x0002_00f9, 10,
        0x0002_00f8, 24,
        0x0001_00fd, // OpReturn
        0x0001_0038, // OpFunctionEnd
    ];
    let mut bytes: Vec<_> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
    // Dispersion stores the module directly. TB can split the same module
    // with Naga, which redirects the captured break to the switch merge.
    let split = |bytes: &[u8]| {
        let module = naga::front::spv::parse_u8_slice(bytes, &Default::default()).unwrap();
        let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap();
        let entry = naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".into(),
        };
        naga::back::spv::write_vec(&module, &info, &Default::default(), Some(&entry))
            .unwrap()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    };
    assert!(spirv_flow::validate(&bytes).unwrap_err().contains("captured"));
    assert!(spirv_flow::validate(&split(&bytes)).unwrap_err().contains("no shader exit"));
    loop_exits::normalize(Path::new("loop.slang"), &mut bytes);
    spirv_flow::validate(&bytes).unwrap();
    spirv_flow::validate(&split(&bytes)).unwrap();
    let fixed: Vec<_> = bytes.chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert!(fixed.windows(4).any(|w| w == [0x0004_00f6, 16, 19, 0]));
    assert!(fixed.windows(7).any(|w| w == [0x0007_00f5, 3, 11, 5, 25, 20, 21]));
    assert!(fixed.windows(7).any(|w| w == [0x0007_00f5, 3, 23, 6, 22, 7, 18]));

    let module = naga::front::spv::parse_u8_slice(&bytes, &Default::default()).unwrap();
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap();
    let (_, function) = module.functions.iter().next().unwrap();
    let cases = function.body.iter().find_map(|statement| match statement {
        Statement::Switch { cases, .. } => Some(cases),
        _ => None,
    }).expect("missing outer switch");
    let (body, continuing) = cases[0].body.iter().find_map(|statement| match statement {
        Statement::Loop { body, continuing, .. } => Some((body, continuing)),
        _ => None,
    }).expect("missing loop");
    assert!(body.iter().any(|s| matches!(s, Statement::If { reject, .. }
        if matches!(reject.last(), Some(Statement::Break)))));
    assert!(body.iter().any(|s| matches!(s, Statement::If { accept, .. }
        if matches!(accept.last(), Some(Statement::Continue)))));
    assert!(matches!(body.last(), Some(Statement::Continue)));
    assert!(matches!(continuing.last(), Some(Statement::Store { .. })));
}

#[test]
fn pack_scan_rejects_short_control_instructions_before_reading_operands() {
    let header = [0x0723_0203u32, 0x0001_0000, 0, 2, 0];
    for instruction in [
        &[0u32][..],
        &[0x0003_00f6, 1, 2], // missing loop control
        &[0x0002_00f7, 1], // missing selection control
        &[0x0001_00f8], // missing label
        &[0x0001_00f9], // missing branch target
        &[0x0003_00fa, 1, 2], // missing false target
        &[0x0004_00fb, 1, 2, 3], // missing case target
        &[0x0003_00fb, 1, 2], // missing selection merge
        &[0xffff_00fa], // truncated instruction
    ] {
        let bytes: Vec<_> = header.iter().chain(instruction).copied().flat_map(u32::to_le_bytes).collect();
        assert!(spirv_flow::validate(&bytes).is_err(), "{instruction:?}");
    }
}
