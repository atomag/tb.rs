#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "webgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub(crate) struct GxtbH1FieldPairF32 {
    pub atoms: [u32; 2],
    pub scale_reference: [f32; 2],
}
