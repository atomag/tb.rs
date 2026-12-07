// Released-schedule g-xTB convergence controller.  Energy and full-Fock
// criteria are latched independently across macrocycles, matching the recovered
// executable behavior and the CPU SCF (with or without forces).  A cycle whose
// adaptive eigensolve ended unconverged is never accepted.  The active flag is
// cleared on convergence, max cycles, or a propagated device error.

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
// Block-Jacobi states: [error, active, sweeps, converged, ...].
@group(0) @binding(6) var<storage, read> eigensolve_alpha: array<u32>;
@group(0) @binding(7) var<storage, read> eigensolve_beta: array<u32>;

fn make_ds(hi: f32, lo: f32) -> CompensatedF32 {
    var result: CompensatedF32;
    result.hi = hi;
    result.lo = lo;
    return result;
}

// limits.w is initialized to zero. The data-dependent bit operation preserves
// each TwoSum rounding boundary under Metal fast-math.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.limits.w);
}

fn two_sum(a: f32, b: f32) -> CompensatedF32 {
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    let a_error = rounded(a - rounded(sum - part));
    let b_error = rounded(b - part);
    return make_ds(sum, rounded(a_error + b_error));
}

fn add_ds(lhs: CompensatedF32, rhs: CompensatedF32) -> CompensatedF32 {
    let sum = two_sum(lhs.hi, rhs.hi);
    return two_sum(sum.hi, rounded(rounded(sum.lo + lhs.lo) + rhs.lo));
}

fn finite_value(value: f32) -> bool {
    return value == value && abs(value) <= 3.402823466e+38;
}

var<workgroup> cycle_active: u32;
var<workgroup> clear_from: u32;

@compute @workgroup_size(256, 1, 1)
fn gxtb_resident_scf_control_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    let dispatch_limit = params.limits.z;
    if (lane == 0u) {
        cycle_active = control.flags.x;
        clear_from = dispatch_limit;
    }
    workgroupBarrier();
    if (workgroupUniformLoad(&cycle_active) == 0u) {
        return;
    }

    if (lane == 0u) {
        let current = total_energy[0];
        let residual = diis_state.error_rmsd;
        var error_code = external_status[0];
        if error_code == 0u && external_status[1] != 0u { error_code = 6u; }
        if (error_code == 0u && (external_status[2] != 0u || external_status[3] != 0u)) {
            error_code = 4u;
        }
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
        // Force runs drop the latches: both criteria and the occupied
        // stationarity bound must hold on the same cycle.
        if params.thresholds.z > 0.0 {
            energy_passed = 0u;
            density_passed = 0u;
        }
        if (delta_energy < params.thresholds.x) {
            energy_passed = 1u;
        }
        let physical_passed = params.thresholds.z == 0.0
            || (finite_value(diis_state.reserved0) && diis_state.reserved0 <= params.thresholds.z);
        if (cycle > 1u && residual < params.thresholds.y && physical_passed) {
            density_passed = 1u;
        }
        let eigensolved = eigensolve_alpha[3] != 0u && eigensolve_beta[3] != 0u;
        let converged = error_code == 0u && energy_passed != 0u && density_passed != 0u
            && eigensolved;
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
        if (control.flags.x == 0u) {
            clear_from = 0u;
        }
    }
    workgroupBarrier();

    // The same schedule is consumed by every cycle. Clearing it once suppresses
    // all later work; dispatch ordering makes these writes visible to consumers.
    for (var index = clear_from + lane; index < dispatch_limit; index += 256u) {
        dispatch_args[index].x = 0u;
        dispatch_args[index].y = 0u;
        dispatch_args[index].z = 0u;
    }
}
