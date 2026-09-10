// Publish Rayleigh diagonal values from the compensated projected Fock.
// Density-changing correction lives exclusively in spectral_terminal_secant.wgsl.
struct Params {
    n:u32, m:u32, inner:u32, cols:u32,
    diagonal_floor:f32, reserved0:f32, reserved1:f32, reserved2:f32,
};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> h:array<f32>;
@group(0) @binding(3) var<storage,read_write> eigenvalues:array<f32>;
@compute @workgroup_size(64)
fn spectral_terminal_diagonal_main(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x;
    if i<params.n {eigenvalues[i]=h[i*params.n+i];}
}
