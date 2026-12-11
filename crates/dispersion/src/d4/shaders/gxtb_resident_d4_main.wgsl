// Canonical direct WGSL source: gxtb_resident_d4_main.wgsl
// Exact D4S-rev charge factorization after geometry/CN-static reference
// contraction. One workgroup owns the complete finite atom vector.

struct D4Params {
    atom_count: u32,
    energy_slot: u32,
    accumulate_output: u32,
    reserved1: u32,
};

struct AtomMullikenState {
    charge_magnet: vec4<f32>,
    dipole_charge: vec4<f32>,
    dipole_magnet: vec4<f32>,
    quadrupole_charge0: vec4<f32>,
    quadrupole_charge1: vec4<f32>,
    quadrupole_magnet0: vec4<f32>,
    quadrupole_magnet1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: D4Params;
@group(0) @binding(1) var<storage, read> atom_state: array<AtomMullikenState>;
@group(0) @binding(2) var<storage, read> kernel_matrix: array<f32>;
@group(0) @binding(3) var<storage, read> charge_parameters: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> atom_output: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> extra_energy: array<vec2<f32>>;

var<workgroup> partial_hi: array<f32, 256>;
var<workgroup> partial_lo: array<f32, 256>;

fn charge_scale(atom: u32) -> f32 {
    let p = charge_parameters[atom];
    return p.x + p.y * tanh(p.z * atom_state[atom].charge_magnet.x + p.w);
}

fn charge_scale_derivative(atom: u32) -> f32 {
    let p = charge_parameters[atom];
    let t = tanh(p.z * atom_state[atom].charge_magnet.x + p.w);
    return p.y * p.z * (1.0 - t * t);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let bp = s - a;
    return vec2<f32>(s, (a - (s - bp)) + (b - bp));
}

@compute @workgroup_size(256, 1, 1)
fn gxtb_resident_d4_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    var lane_energy = vec2<f32>(0.0);
    for (var atom = lane; atom < params.atom_count; atom += 256u) {
        let scale = charge_scale(atom);
        var matvec = 0.0;
        var correction = 0.0;
        for (var source = 0u; source < params.atom_count; source = source + 1u) {
            let product = kernel_matrix[atom * params.atom_count + source] * charge_scale(source);
            let adjusted = product - correction;
            let updated = matvec + adjusted;
            correction = (updated - matvec) - adjusted;
            matvec = updated;
        }
        matvec = matvec - correction;
        let energy = 0.5 * scale * matvec;
        let output = vec2<f32>(energy, charge_scale_derivative(atom) * matvec);
        if params.accumulate_output != 0u {
            atom_output[atom] = atom_output[atom] + output;
        } else {
            atom_output[atom] = output;
        }
        let sum = two_sum(lane_energy.x, energy);
        lane_energy = two_sum(sum.x, sum.y + lane_energy.y);
    }
    partial_hi[lane] = lane_energy.x;
    partial_lo[lane] = lane_energy.y;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if stride == 0u { break; }
        if lane < stride {
            let pair = two_sum(
                partial_hi[lane] + partial_lo[lane],
                partial_hi[lane + stride] + partial_lo[lane + stride]);
            partial_hi[lane] = pair.x;
            partial_lo[lane] = pair.y;
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if lane == 0u {
        extra_energy[params.energy_slot] = vec2<f32>(partial_hi[0], partial_lo[0]);
    }
}
