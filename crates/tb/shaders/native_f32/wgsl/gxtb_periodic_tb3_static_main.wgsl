// Canonical direct WGSL source: gxtb_periodic_tb3_static_main.wgsl
// Periodic g-xTB TB3 geometry-static tau producer.

const KERNEL_STRENGTH: f32 = 1.3;
const SCREENING_EXPONENT: f32 = 0.2093327496;
const CONSTRUCTOR_RANGE: f32 = 2.3;
const ZERO_R2: f32 = 1.0e-24;

struct Params {
    meta0: vec4<u32>, // nsh, nat, translation_count, reserved
    meta1: vec4<u32>, // positions offset, hardness offset, translations offset, reserved
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> fdata: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> shell_to_atom: array<u32>;
@group(0) @binding(3) var<storage, read_write> tau_output: array<f32>;

fn scalar_data(offset: u32, index: u32) -> f32 {
    let packed = fdata[offset + index / 4u];
    let lane = index & 3u;
    if lane == 0u { return packed.x; }
    if lane == 1u { return packed.y; }
    if lane == 2u { return packed.z; }
    return packed.w;
}

fn onsite_tau(lhs: f32, rhs: f32) -> f32 {
    let inverse_average = 0.5 * (1.0 / lhs + 1.0 / rhs);
    return -SCREENING_EXPONENT / (inverse_average * inverse_average);
}

fn offsite_tau(lhs: f32, rhs: f32, distance: f32) -> f32 {
    let inverse_average = 0.5 * (1.0 / lhs + 1.0 / rhs);
    let scaled_distance = inverse_average * distance;
    return (CONSTRUCTOR_RANGE * inverse_average * distance
        - 0.5 * KERNEL_STRENGTH * CONSTRUCTOR_RANGE
            * inverse_average * inverse_average * distance * distance)
        * exp(-KERNEL_STRENGTH * scaled_distance);
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_periodic_tb3_static_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nsh = params.meta0.x;
    let pair = gid.x;
    if pair >= nsh * nsh { return; }

    let target_shell = pair / nsh;
    let source_shell = pair - target_shell * nsh;
    let target_atom = shell_to_atom[target_shell];
    let source_atom = shell_to_atom[source_shell];
    let target_position = fdata[params.meta1.x + target_atom].xyz;
    let source_position = fdata[params.meta1.x + source_atom].xyz;
    let displacement = select(
        source_position - target_position,
        vec3<f32>(0.0),
        source_atom == target_atom,
    );
    let target_hardness = scalar_data(params.meta1.y, target_shell);
    let source_hardness = scalar_data(params.meta1.y, source_shell);

    var tau = 0.0;
    var correction = 0.0;
    for (var itr = 0u; itr < params.meta0.z; itr += 1u) {
        let vec = displacement + fdata[params.meta1.z + itr].xyz;
        let r2 = dot(vec, vec);
        var value = 0.0;
        if r2 <= ZERO_R2 {
            if target_atom == source_atom {
                value = onsite_tau(target_hardness, source_hardness);
            }
        } else {
            value = offsite_tau(target_hardness, source_hardness, sqrt(r2));
        }
        let adjusted = value - correction;
        let updated = tau + adjusted;
        correction = (updated - tau) - adjusted;
        tau = updated;
    }
    tau_output[pair] = tau - correction;
}
