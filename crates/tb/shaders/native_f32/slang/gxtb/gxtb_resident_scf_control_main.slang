#include "common/intrinsics.slang"
// Released-schedule g-xTB convergence controller.  Energy and full-Fock
// criteria are latched independently across macrocycles, matching the recovered
// executable behavior and the CPU SCF (with or without forces).  A cycle whose
// adaptive eigensolve ended unconverged is never accepted.  The active flag is
// cleared on convergence, max cycles, or a propagated device error.

struct ControlParams
{
    uint4 limits;
    float4 thresholds;
};

struct ScfControl
{
    uint4 flags;
    uint4 latch;
    float4 energy;
    float4 diagnostics;
};

struct DiisState
{
    uint cycle;
    uint history_len;
    uint head;
    uint flags;
    float error_rmsd;
    float reserved0;
    float reserved1;
    float reserved2;
};

struct CompensatedF32
{
    float hi;
    float lo;
};

struct DispatchIndirectArgs
{
    uint x;
    uint y;
    uint z;
};

[[vk::binding(0, 0)]] ConstantBuffer<ControlParams> params;
[[vk::binding(1, 0)]] RWStructuredBuffer<ScfControl> control;
[[vk::binding(2, 0)]] StructuredBuffer<float2> total_energy;
[[vk::binding(3, 0)]] StructuredBuffer<DiisState> diis_state;
[[vk::binding(4, 0)]] StructuredBuffer<uint> external_status;
[[vk::binding(5, 0)]] RWStructuredBuffer<DispatchIndirectArgs> dispatch_args;
// Block-Jacobi states: [error, active, sweeps, converged, ...].
[[vk::binding(6, 0)]] StructuredBuffer<uint> eigensolve_alpha;
[[vk::binding(7, 0)]] StructuredBuffer<uint> eigensolve_beta;

CompensatedF32 make_ds(float hi, float lo)
{
    CompensatedF32 result = (CompensatedF32)0;
    result.hi = hi;
    result.lo = lo;
    return result;
}

// limits.w is initialized to zero. The data-dependent bit operation preserves
// each TwoSum rounding boundary under Metal fast-math.

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.limits.w);
}

CompensatedF32 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    let a_error = rounded(a - rounded(sum - part));
    let b_error = rounded(b - part);
    return make_ds(sum, rounded(a_error + b_error));
}

CompensatedF32 add_ds(CompensatedF32 lhs, CompensatedF32 rhs)
{
    let sum = two_sum(lhs.hi, rhs.hi);
    return two_sum(sum.hi, rounded(rounded(sum.lo + lhs.lo) + rhs.lo));
}

bool finite_value(float value)
{
    return value == value && abs(value) <= 3.402823466e+38;
}

groupshared uint cycle_active;
groupshared uint clear_from;

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_resident_scf_control_main(uint3 local : SV_GroupThreadID)
{
    let lane = local.x;
    let dispatch_limit = params.limits.z;
    if (lane == 0u)
    {
        cycle_active = control[0].flags.x;
        clear_from = dispatch_limit;
    }
    GroupMemoryBarrierWithGroupSync();
    if (uniform_load(cycle_active) == 0u)
    {
        return;
    }

    if (lane == 0u)
    {
        let current = total_energy[0];
        let residual = diis_state[0].error_rmsd;
        var error_code = external_status[0];
        if (error_code == 0u && external_status[1] != 0u)
        {
            error_code = 6u;
        }
        if (error_code == 0u && (external_status[2] != 0u || external_status[3] != 0u))
        {
            error_code = 4u;
        }
        if (error_code == 0u && (!finite_value(current.x) || !finite_value(current.y)))
        {
            error_code = 1u;
        }
        if (error_code == 0u && !finite_value(residual))
        {
            error_code = 2u;
        }
        if (error_code == 0u && diis_state[0].flags != 0u)
        {
            error_code = 3u;
        }

        let cycle = control[0].flags.y + 1u;
        let difference =
            add_ds(make_ds(current.x, current.y), make_ds(-control[0].energy.x, -control[0].energy.y));
        let delta_energy = abs(difference.hi + difference.lo);

        var energy_passed = control[0].latch.x;
        var density_passed = control[0].latch.y;
        // Force runs drop the latches: both criteria and the occupied
        // stationarity bound must hold on the same cycle.
        if (params.thresholds.z > 0.0)
        {
            energy_passed = 0u;
            density_passed = 0u;
        }
        if (delta_energy < params.thresholds.x)
        {
            energy_passed = 1u;
        }
        let physical_passed =
            params.thresholds.z == 0.0 ||
            (finite_value(diis_state[0].reserved0) && diis_state[0].reserved0 <= params.thresholds.z);
        if (cycle > 1u && residual < params.thresholds.y && physical_passed)
        {
            density_passed = 1u;
        }
        let eigensolved = eigensolve_alpha[3] != 0u && eigensolve_beta[3] != 0u;
        let converged = error_code == 0u && energy_passed != 0u && density_passed != 0u && eigensolved;
        let max_cycles_reached = cycle >= params.limits.x;

        control[0].flags.y = cycle;
        control[0].flags.z = select(converged, 1u, 0u);
        control[0].flags.w = error_code;
        control[0].flags.x = select(converged || max_cycles_reached || error_code != 0u, 0u, 1u);
        control[0].latch.x = energy_passed;
        control[0].latch.y = density_passed;
        if (converged)
        {
            control[0].latch.z = cycle;
        }
        control[0].latch.w = 0u;
        let previous = control[0].energy.xy;
        control[0].energy = float4(current, previous);
        control[0].diagnostics = float4(delta_energy, residual, current.x, current.y);
        if (control[0].flags.x == 0u)
        {
            clear_from = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // The same schedule is consumed by every cycle. Clearing it once suppresses
    // all later work; dispatch ordering makes these writes visible to consumers.
    for (var index = clear_from + lane; index < dispatch_limit; index += 256u)
    {
        dispatch_args[index].x = 0u;
        dispatch_args[index].y = 0u;
        dispatch_args[index].z = 0u;
    }
}
