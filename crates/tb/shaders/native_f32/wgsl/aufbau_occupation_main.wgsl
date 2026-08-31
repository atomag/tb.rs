// Canonical source: crates/tb/shaders/native_f32/wgsl/aufbau_occupation_main.wgsl
// Zero-temperature Aufbau occupations.  The two physical alpha/beta arrays are
// retained for final wavefunction state; logical arrays feed restricted or
// unrestricted density kernels without a host-side repack.

struct OccupationParams {
    n: u32,
    nspin: u32,
    reserved0: u32,
    reserved1: u32,
    alpha_electrons: f32,
    beta_electrons: f32,
    reserved2: f32,
    reserved3: f32,
};

@group(0) @binding(0) var<uniform> params: OccupationParams;
@group(0) @binding(1) var<storage, read_write> alpha_occupation: array<f32>;
@group(0) @binding(2) var<storage, read_write> beta_occupation: array<f32>;
@group(0) @binding(3) var<storage, read_write> logical0_occupation: array<f32>;
@group(0) @binding(4) var<storage, read_write> logical1_occupation: array<f32>;

fn aufbau_value(electron_target: f32, orbital: u32) -> f32 {
    let bounded = clamp(electron_target, 0.0, f32(params.n));
    let whole = u32(floor(bounded));
    let remainder = bounded - f32(whole);
    if orbital < whole {
        return 1.0;
    }
    if orbital == whole && orbital < params.n {
        return remainder;
    }
    return 0.0;
}

@compute @workgroup_size(64, 1, 1)
fn aufbau_occupation_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let orbital = gid.x;
    if orbital >= params.n {
        return;
    }
    let alpha = aufbau_value(params.alpha_electrons, orbital);
    let beta = aufbau_value(params.beta_electrons, orbital);
    alpha_occupation[orbital] = alpha;
    beta_occupation[orbital] = beta;
    logical0_occupation[orbital] = select(alpha + beta, alpha, params.nspin == 2u);
    logical1_occupation[orbital] = select(0.0, beta, params.nspin == 2u);
}
