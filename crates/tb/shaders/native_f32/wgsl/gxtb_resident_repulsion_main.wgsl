// Canonical direct WGSL source: gxtb_resident_repulsion_main.wgsl
// Charge-dependent g-xTB semi-classical repulsion from a geometry/CN-static
// atom-pair kernel matrix. Each invocation accumulates a strided atom subset;
// one workgroup reduces the complete finite-system energy.

struct RepulsionParams {
    atom_count: u32,
    energy_slot: u32,
    reserved0: u32,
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

@group(0) @binding(0) var<uniform> params: RepulsionParams;
@group(0) @binding(1) var<storage, read> atom_state: array<AtomMullikenState>;
@group(0) @binding(2) var<storage, read> kernel_matrix: array<f32>;
// zeff0, linear charge scale, quadratic charge scale, reserved
@group(0) @binding(3) var<storage, read> charge_parameters: array<vec4<f32>>;
// per-atom energy partial and dE/dq atom potential
@group(0) @binding(4) var<storage, read_write> atom_output: array<vec2<f32>>;
// compensated energy slots shared by the resident total-energy reduction
@group(0) @binding(5) var<storage, read_write> extra_energy: array<vec2<f32>>;

var<workgroup> partial_hi: array<f32, 256>;
var<workgroup> partial_lo: array<f32, 256>;
// Compute each charge polynomial once; 8 KiB covers the validated atom limit.
var<workgroup> effective_charge: array<vec2<f32>, 1024>;

fn scaled_zeff(atom: u32) -> vec2<f32> {
    let q = atom_state[atom].charge_magnet.x;
    let p = charge_parameters[atom];
    let quadratic = mul_scalar(vec2<f32>(p.z, 0.0), q);
    let linear = add_ds(quadratic, vec2<f32>(-p.y, 0.0));
    return mul_scalar(add_ds(vec2<f32>(1.0, 0.0), mul_scalar(linear, q)), p.x);
}

fn scaled_zeff_derivative(atom: u32) -> f32 {
    let q = atom_state[atom].charge_magnet.x;
    let p = charge_parameters[atom];
    return p.x * (-p.y + 2.0 * p.z * q);
}

// Match the protected TwoSum used by the resident total-energy kernel.
// reserved0 is an opaque zero mask; retain low parts throughout the tree.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.reserved0);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return vec2<f32>(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}

fn add_ds(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

fn mul_scalar(a: vec2<f32>, b: f32) -> vec2<f32> {
    let product = rounded(a.x * b);
    return two_sum(product, rounded(fma(a.x, b, -product) + a.y * b));
}

fn mul_ds(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return add_ds(mul_scalar(a, b.x), mul_scalar(a, b.y));
}

@compute @workgroup_size(256, 1, 1)
fn gxtb_resident_repulsion_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    for (var atom = lane; atom < params.atom_count; atom += 256u) {
        effective_charge[atom] = scaled_zeff(atom);
    }
    workgroupBarrier();
    var lane_energy = vec2<f32>(0.0);
    for (var atom = lane; atom < params.atom_count; atom += 256u) {
        var matvec = vec2<f32>(0.0);
        for (var source = 0u; source < params.atom_count; source = source + 1u) {
            matvec = add_ds(matvec, mul_scalar(effective_charge[source],
                kernel_matrix[atom * params.atom_count + source]));
        }
        let energy = 0.5 * mul_ds(effective_charge[atom], matvec);
        let potential = mul_scalar(matvec, scaled_zeff_derivative(atom));
        atom_output[atom] = vec2<f32>(energy.x + energy.y, potential.x + potential.y);
        lane_energy = add_ds(lane_energy, energy);
    }

    partial_hi[lane] = lane_energy.x;
    partial_lo[lane] = lane_energy.y;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if stride == 0u {
            break;
        }
        if lane < stride {
            let pair = add_ds(vec2<f32>(partial_hi[lane], partial_lo[lane]),
                vec2<f32>(partial_hi[lane + stride], partial_lo[lane + stride]));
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
