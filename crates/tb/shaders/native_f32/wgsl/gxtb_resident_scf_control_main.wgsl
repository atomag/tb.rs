// Released-schedule g-xTB convergence controller.  Energy and full-Fock
// criteria are latched independently across macrocycles, matching the recovered
// executable behavior.  The active flag is cleared on convergence, max cycles,
// or a propagated device error.

struct ControlParams {
    limits: vec4<u32>,
    thresholds: vec4<f32>,
};

struct ScfControl {
    flags: vec4<u32>,
    latch: vec4<u32>,
    energy: vec4<f32>,
    diagnostics: vec4<f32>,
};

struct DiisState {
    cycle: u32,
    history_len: u32,
    head: u32,
    flags: u32,
    error_rmsd: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
};

struct CompensatedF32 {
    hi: f32,
    lo: f32,
};

struct DispatchIndirectArgs {
    x: u32,
    y: u32,
    z: u32,
};

@group(0) @binding(0) var<uniform> params: ControlParams;
@group(0) @binding(1) var<storage, read_write> control: ScfControl;
@group(0) @binding(2) var<storage, read> total_energy: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> diis_state: DiisState;
@group(0) @binding(4) var<storage, read> external_status: array<u32>;
@group(0) @binding(5) var<storage, read_write> dispatch_args: array<DispatchIndirectArgs>;

fn make_ds(hi: f32, lo: f32) -> CompensatedF32 {
    var result: CompensatedF32;
    result.hi = hi;
    result.lo = lo;
    return result;
}

fn add_ds(lhs: CompensatedF32, rhs: CompensatedF32) -> CompensatedF32 {
    let sum = lhs.hi + rhs.hi;
    let virtual_rhs = sum - lhs.hi;
    let error = (lhs.hi - (sum - virtual_rhs))
        + (rhs.hi - virtual_rhs)
        + lhs.lo
        + rhs.lo;
    let hi = sum + error;
    return make_ds(hi, error - (hi - sum));
}

fn finite_value(value: f32) -> bool {
    return value == value && abs(value) <= 3.402823466e+38;
}

@compute @workgroup_size(1, 1, 1)
fn gxtb_resident_scf_control_main() {
    if (control.flags.x == 0u) {
        return;
    }

    let current = total_energy[0];
    let residual = diis_state.error_rmsd;
    var error_code = external_status[0];
    if (error_code == 0u && (!finite_value(current.x) || !finite_value(current.y))) {
        error_code = 1u;
    }
    if (error_code == 0u && !finite_value(residual)) {
        error_code = 2u;
    }
    if (error_code == 0u && diis_state.flags != 0u) {
        error_code = 3u;
    }

    let cycle = control.flags.y + 1u;
    let difference = add_ds(
        make_ds(current.x, current.y),
        make_ds(-control.energy.x, -control.energy.y),
    );
    let delta_energy = abs(difference.hi + difference.lo);

    var energy_passed = control.latch.x;
    var density_passed = control.latch.y;
    if (delta_energy < params.thresholds.x) {
        energy_passed = 1u;
    }
    if (cycle > 1u && residual < params.thresholds.y) {
        density_passed = 1u;
    }
    let converged = error_code == 0u && energy_passed != 0u && density_passed != 0u;
    let max_cycles_reached = cycle >= params.limits.x;

    control.flags.y = cycle;
    control.flags.z = select(0u, 1u, converged);
    control.flags.w = error_code;
    control.flags.x = select(
        1u,
        0u,
        converged || max_cycles_reached || error_code != 0u,
    );
    control.latch.x = energy_passed;
    control.latch.y = density_passed;
    if (converged) {
        control.latch.z = cycle;
    }
    control.latch.w = 0u;
    let previous = control.energy.xy;
    control.energy = vec4<f32>(current, previous);
    control.diagnostics = vec4<f32>(delta_energy, residual, current.x, current.y);

    // All records are preinitialized with their stage workgroup counts. Once
    // this cycle terminates the recurrence, clear every later record. Ordered
    // compute passes make these storage writes visible to subsequent indirect
    // dispatch reads in the same command buffer.
    if (control.flags.x == 0u && params.limits.z != 0u) {
        var dispatch_index = cycle * params.limits.z;
        let dispatch_limit = params.limits.x * params.limits.z;
        loop {
            if (dispatch_index >= dispatch_limit) {
                break;
            }
            dispatch_args[dispatch_index].x = 0u;
            dispatch_args[dispatch_index].y = 0u;
            dispatch_args[dispatch_index].z = 0u;
            dispatch_index = dispatch_index + 1u;
        }
    }
}
