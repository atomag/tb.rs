// Canonical direct WGSL source: gxtb_scf_atom_potential_resident_main.wgsl
// Finite-system AES potential with direct addition into the resident atom
// potential buffer. Each invocation owns one target atom.

struct AesParams {
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
    amplitudes: vec4<f32>,
    slopes: vec4<f32>,
    weights0: vec4<f32>,
    weights1: vec4<f32>,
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

struct AtomPotential {
    dipole_charge: vec4<f32>,
    dipole_magnet: vec4<f32>,
    quadrupole_charge0: vec4<f32>,
    quadrupole_charge1: vec4<f32>,
    quadrupole_magnet0: vec4<f32>,
    quadrupole_magnet1: vec4<f32>,
};

const ERF_P: f32 = 0.3275911;
const ERF_A1: f32 = 0.254829592;
const ERF_A2: f32 = -0.284496736;
const ERF_A3: f32 = 1.421413741;
const ERF_A4: f32 = -1.453152027;
const ERF_A5: f32 = 1.061405429;
const FORTRAN_TO_INTERNAL: array<u32, 6> = array<u32, 6>(0u, 1u, 3u, 2u, 4u, 5u);

@group(0) @binding(0) var<uniform> params: AesParams;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> atoms: array<AtomMullikenState>;
@group(0) @binding(3) var<storage, read> dipole_response: array<f32>;
@group(0) @binding(4) var<storage, read> reference_distance: array<f32>;
@group(0) @binding(5) var<storage, read> cpu_atom: array<AtomPotential>;
@group(0) @binding(6) var<storage, read_write> scalar_output: array<f32>;
@group(0) @binding(7) var<storage, read_write> packed_atom: array<AtomPotential>;

fn portable_erf(value: f32) -> f32 {
    let magnitude = abs(value);
    if magnitude == 0.0 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    let polynomial = t * (
        ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    return select(result, -result, value < 0.0);
}

fn damping(amplitude: f32, slope: f32, distance: f32, reference: f32) -> f32 {
    return 0.5 * amplitude * (1.0 - portable_erf(-slope * (distance - reference)));
}

fn quadrupole_vector(q0: vec4<f32>, q1: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        q0.x * v.x + q0.y * v.y + q0.w * v.z,
        q0.y * v.x + q0.z * v.y + q1.x * v.z,
        q0.w * v.x + q1.x * v.y + q1.y * v.z);
}

fn quadrupole_scalar(q0: vec4<f32>, q1: vec4<f32>, v: vec3<f32>) -> f32 {
    return dot(v, quadrupole_vector(q0, q1, v));
}

fn scalar_shape(v: vec3<f32>) -> array<f32, 6> {
    return array<f32, 6>(
        v.x * v.x,
        2.0 * v.x * v.y,
        v.y * v.y,
        2.0 * v.x * v.z,
        2.0 * v.y * v.z,
        v.z * v.z);
}

fn vector_dot_shape(v: vec3<f32>, w: vec3<f32>) -> array<f32, 6> {
    return array<f32, 6>(
        v.x * w.x,
        v.y * w.x + v.x * w.y,
        v.y * w.y,
        v.z * w.x + v.x * w.z,
        v.z * w.y + v.y * w.z,
        v.z * w.z);
}

fn trace_shape(q0: vec4<f32>, q1: vec4<f32>) -> array<f32, 6> {
    return array<f32, 6>(q0.x, 2.0 * q0.y, q0.z, 2.0 * q0.w, 2.0 * q1.x, q1.y);
}

var<workgroup> shared_pos: array<vec4<f32>, 64>;
var<workgroup> shared_atom: array<AtomMullikenState, 64>;
var<workgroup> shared_resp: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_scf_atom_potential_resident_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let target_atom = gid.x;
    let is_valid_target = target_atom < params.atom_count;

    var target_pos = vec3<f32>(0.0);
    var target_state: AtomMullikenState;
    var target_resp = 0.0;
    if is_valid_target {
        target_pos = positions[target_atom].xyz;
        target_state = atoms[target_atom];
        target_resp = dipole_response[target_atom];
    }

    var scalar = 0.0;
    var dipole = vec3<f32>(0.0);
    var quadrupole: array<f32, 6>;
    for (var component = 0u; component < 6u; component = component + 1u) {
        quadrupole[component] = 0.0;
    }

    for (var tile_base = 0u; tile_base < params.atom_count; tile_base = tile_base + 64u) {
        let load_atom = tile_base + lane;
        if load_atom < params.atom_count {
            shared_pos[lane] = positions[load_atom];
            shared_atom[lane] = atoms[load_atom];
            shared_resp[lane] = dipole_response[load_atom];
        }
        workgroupBarrier();

        let tile_end = min(64u, params.atom_count - tile_base);
        if is_valid_target {
            for (var local_src = 0u; local_src < tile_end; local_src = local_src + 1u) {
                let source = tile_base + local_src;
                if source == target_atom {
                    continue;
                }
                let src_pos = shared_pos[local_src].xyz;
                let src_state = shared_atom[local_src];
                let src_resp = shared_resp[local_src];

                let target_is_i = target_atom < source;
                let i = select(source, target_atom, target_is_i);
                let j = select(target_atom, source, target_is_i);
                let pos_i = select(src_pos, target_pos, target_is_i);
                let pos_j = select(target_pos, src_pos, target_is_i);
                var atom_i: AtomMullikenState;
                var atom_j: AtomMullikenState;
                if target_is_i {
                    atom_i = target_state;
                    atom_j = src_state;
                } else {
                    atom_i = src_state;
                    atom_j = target_state;
                }
                let response_i = select(src_resp, target_resp, target_is_i);
                let response_j = select(target_resp, src_resp, target_is_i);

                let rvec = pos_j - pos_i;
                let r2 = dot(rvec, rvec);
                if r2 <= 1.0e-20 {
                    continue;
                }
                let r = sqrt(r2);
                let r3 = r * r2;
                let r5 = r3 * r2;
                let r7 = r5 * r2;
                let r9 = r7 * r2;
                let reference = reference_distance[i * params.atom_count + j];
                let f3 = damping(params.amplitudes.x, params.slopes.x, r, reference);
                let f5 = damping(params.amplitudes.y, params.slopes.y, r, reference);
                let f7 = damping(params.amplitudes.z, params.slopes.z, r, reference);
                let f9 = damping(params.amplitudes.w, params.slopes.w, r, reference);
                let sd = params.weights0.x * f3 / r3;
                let dd = params.weights0.y * f5 / r5;
                let sq = params.weights0.z * f5 / r5;
                let dq = params.weights0.w * f7 / r7;
                let qq = params.weights1.x * f9 / (3.0 * r9);

                let qi = atom_i.charge_magnet.x;
                let qj = atom_j.charge_magnet.x;
                let mui = atom_i.dipole_charge.xyz;
                let muj = atom_j.dipole_charge.xyz;
                let r_mui = dot(rvec, mui);
                let r_muj = dot(rvec, muj);
                let ti_rr = quadrupole_scalar(atom_i.quadrupole_charge0, atom_i.quadrupole_charge1, rvec);
                let tj_rr = quadrupole_scalar(atom_j.quadrupole_charge0, atom_j.quadrupole_charge1, rvec);
                let ti_r = quadrupole_vector(atom_i.quadrupole_charge0, atom_i.quadrupole_charge1, rvec);
                let tj_r = quadrupole_vector(atom_j.quadrupole_charge0, atom_j.quadrupole_charge1, rvec);
                let shape = scalar_shape(rvec);
                let ti_muj_shape = vector_dot_shape(rvec, muj);
                let tj_mui_shape = vector_dot_shape(rvec, mui);
                let ti_tj_rr_shape_i = vector_dot_shape(rvec, tj_r);
                let ti_tj_rr_shape_j = vector_dot_shape(rvec, ti_r);
                let trace_shape_i = trace_shape(atom_j.quadrupole_charge0, atom_j.quadrupole_charge1);
                let trace_shape_j = trace_shape(atom_i.quadrupole_charge0, atom_i.quadrupole_charge1);
                let trace_i = atom_i.quadrupole_charge0.x + atom_i.quadrupole_charge0.z + atom_i.quadrupole_charge1.y;
                let trace_j = atom_j.quadrupole_charge0.x + atom_j.quadrupole_charge0.z + atom_j.quadrupole_charge1.y;
                let r4 = r2 * r2;

                if target_is_i {
                    scalar = scalar - response_j * sd * r_muj + sq * tj_rr;
                    dipole = dipole
                        + response_i * sd * qj * rvec
                        + (response_i * response_j) * dd * (r2 * muj - 3.0 * r_muj * rvec)
                        + response_i * dq * (5.0 * tj_rr * rvec - 2.0 * r2 * tj_r);
                    for (var component = 0u; component < 6u; component = component + 1u) {
                        let mapped = FORTRAN_TO_INTERNAL[component];
                        let diagonal = select(
                            0.0,
                            1.0,
                            component == 0u || component == 2u || component == 5u);
                        let dq_shape = 5.0 * r_muj * shape[component]
                            - 2.0 * r2 * ti_muj_shape[component]
                            - diagonal * r2 * r_muj;
                        let qq_shape = 35.0 * shape[component] * tj_rr
                            - 20.0 * r2 * ti_tj_rr_shape_i[component]
                            + 3.0 * r4 * trace_shape_i[component]
                            - diagonal * (5.0 * r2 * tj_rr + r4 * trace_j);
                        quadrupole[mapped] = quadrupole[mapped]
                            + qj * sq * shape[component]
                            - response_j * dq * dq_shape
                            + qq * qq_shape;
                    }
                } else {
                    scalar = scalar + response_i * sd * r_mui + sq * ti_rr;
                    dipole = dipole
                        - response_j * sd * qi * rvec
                        + (response_i * response_j) * dd * (r2 * mui - 3.0 * r_mui * rvec)
                        - response_j * dq * (5.0 * ti_rr * rvec - 2.0 * r2 * ti_r);
                    for (var component = 0u; component < 6u; component = component + 1u) {
                        let mapped = FORTRAN_TO_INTERNAL[component];
                        let diagonal = select(
                            0.0,
                            1.0,
                            component == 0u || component == 2u || component == 5u);
                        let dq_shape = 5.0 * r_mui * shape[component]
                            - 2.0 * r2 * tj_mui_shape[component]
                            - diagonal * r2 * r_mui;
                        let qq_shape = 35.0 * ti_rr * shape[component]
                            - 20.0 * r2 * ti_tj_rr_shape_j[component]
                            + 3.0 * r4 * trace_shape_j[component]
                            - diagonal * (5.0 * r2 * ti_rr + r4 * trace_i);
                        quadrupole[mapped] = quadrupole[mapped]
                            + qi * sq * shape[component]
                            + response_i * dq * dq_shape
                            + qq * qq_shape;
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if !is_valid_target {
        return;
    }

    let aes_dipole = vec4<f32>(dipole, 0.0);
    let aes_quadrupole0 = vec4<f32>(
        quadrupole[0], quadrupole[1], quadrupole[2], quadrupole[3]);
    let aes_quadrupole1 = vec4<f32>(quadrupole[4], quadrupole[5], 0.0, 0.0);
    let residual = cpu_atom[target_atom];
    scalar_output[target_atom] = scalar;
    packed_atom[target_atom] = AtomPotential(
        residual.dipole_charge + aes_dipole,
        residual.dipole_magnet,
        residual.quadrupole_charge0 + aes_quadrupole0,
        residual.quadrupole_charge1 + aes_quadrupole1,
        residual.quadrupole_magnet0,
        residual.quadrupole_magnet1);
}
