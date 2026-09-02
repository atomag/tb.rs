// Canonical direct WGSL source: gxtb_resident_repulsion_main.wgsl
// Charge-dependent g-xTB semi-classical repulsion from a geometry/CN-static
// atom-pair kernel matrix. One workgroup covers the complete finite-system
// atom vector (resident SCF is currently restricted to <=256 AOs/atoms).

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

fn scaled_zeff(atom: u32) -> f32 {
    let q = atom_state[atom].charge_magnet.x;
    let p = charge_parameters[atom];
    return p.x * (1.0 - p.y * q + p.z * q * q);
}

fn scaled_zeff_derivative(atom: u32) -> f32 {
    let q = atom_state[atom].charge_magnet.x;
    let p = charge_parameters[atom];
    return p.x * (-p.y + 2.0 * p.z * q);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let bp = s - a;
    let error = (a - (s - bp)) + (b - bp);
    return vec2<f32>(s, error);
}

@compute @workgroup_size(256, 1, 1)
fn gxtb_resident_repulsion_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let atom = local.x;
    var energy = 0.0;
    if atom < params.atom_count {
        let zi = scaled_zeff(atom);
        var matvec = 0.0;
        var correction = 0.0;
        for (var source = 0u; source < params.atom_count; source = source + 1u) {
            let product = kernel_matrix[atom * params.atom_count + source] * scaled_zeff(source);
            let adjusted = product - correction;
            let updated = matvec + adjusted;
            correction = (updated - matvec) - adjusted;
            matvec = updated;
        }
        matvec = matvec - correction;
        energy = 0.5 * zi * matvec;
        atom_output[atom] = vec2<f32>(energy, scaled_zeff_derivative(atom) * matvec);
    }

    partial_hi[atom] = energy;
    partial_lo[atom] = 0.0;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if stride == 0u {
            break;
        }
        if atom < stride {
            let left = partial_hi[atom] + partial_lo[atom];
            let right = partial_hi[atom + stride] + partial_lo[atom + stride];
            let pair = two_sum(left, right);
            partial_hi[atom] = pair.x;
            partial_lo[atom] = pair.y;
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    if atom == 0u {
        extra_energy[params.energy_slot] = vec2<f32>(partial_hi[0], partial_lo[0]);
    }
}
