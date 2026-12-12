// SPDX-License-Identifier: LGPL-3.0-or-later
#include "../../shader_math.slang"
// EEQ2019 constrained molecular charge solve and its analytical adjoint.
// Source: ref/multicharge/src/multicharge/model/eeq.f90 get_amat_0d/get_damat_0d.
// Solve P J P x=P b on sum(x)=Q. Reject non-positive constrained curvature.
// All buffers persist across geometry and right-hand-side updates.
struct Config
{
    uint4 dims;     // Atom count, mode, iteration limit and indirect dispatch width.
    float4 values;  // Total charge and tolerance.
};

[[vk::binding(0, 0)]] ConstantBuffer<Config> config;
[[vk::binding(1, 0)]] StructuredBuffer<float4> pos;                 // xyz; 4/3 rcov
[[vk::binding(2, 0)]] StructuredBuffer<float4> param;               // chi,eta,kcnchi,eeq_radius
[[vk::binding(3, 0)]] RWStructuredBuffer<float> interaction_matrix; // row-major
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> vecs;              // x,r,p,Jp
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> aux;               // b, capped EEQ CN, raw CN
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> control;           // r2, done, iteration, error
[[vk::binding(7, 0)]] RWStructuredBuffer<float> charges;            // live q for D4
[[vk::binding(8, 0)]] RWStructuredBuffer<float4> response;          // potential / gradient and virial
static const float PI = 3.141592653589793;
float erf_approx(float x)
{
    let a = abs(x);
    if (a == 0.0)
    {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let p =
        t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign(x) * (1.0 - p * exp(-a * a));
}

float softplus(float x)
{
    return max(x, 0.0) + log(1.0 + exp(-abs(x)));
}

bool finite(float v)
{
    return (asuint(v) & 0x7f800000u) != 0x7f800000u;
}

// Binding 8 is rebound to a separate indirect-arguments buffer for these
// two small entry points. Matvec binds the normal response instead, since
// wgpu forbids STORAGE_WRITE and INDIRECT use in the same dispatch.
void set_active_dispatch(bool enabled)
{
    let x = select(enabled, config.dims.w, 0u);
    let one = select(enabled, 1u, 0u);
    response[0] = asfloat(uint4(x, one, one, 0u));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void eeq_prepare_indirect()
{
    set_active_dispatch(control[0].y == 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void eeq_cn(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let n = config.dims.x;
    let i = id.x + id.y * grid.x * 64u;
    if (i >= n)
    {
        return;
    }
    var cn = 0.0;
    for (var j = 0u; j < n; j += 1u)
    {
        if (i == j)
        {
            continue;
        }
        let v = pos[i].xyz - pos[j].xyz;
        let r2 = dot(v, v);
        if (r2 > 625.0)
        {
            continue;
        }
        if (r2 < 1.0e-12)
        {
            continue;
        }
        let rc = pos[i].w + pos[j].w;
        let arg = -7.5 * (sqrt(r2) - rc) / rc;
        cn += 0.5 * (1.0 + erf_approx(arg));
    }
    let capped = softplus(8.0) - softplus(8.0 - cn);
    aux[i] = float4(0.0, capped, cn, 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void eeq_matrix(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let n = config.dims.x;
    let ordinal = id.x + id.y * grid.x * 64u;
    if (ordinal >= n * n)
    {
        return;
    }
    let i = ordinal / n;
    let j = ordinal % n;
    var a = 0.0;
    if (i == j)
    {
        a = param[i].y + 0.7978845608028654 / param[i].w;
    }
    else
    {
        let v = pos[i].xyz - pos[j].xyz;
        let r2 = dot(v, v);
        if (r2 < 1.0e-12)
        {
            control[0].w = 1.0;
            return;
        }
        let r = sqrt(r2);
        let s = sqrt(param[i].w * param[i].w + param[j].w * param[j].w);
        a = erf_approx(r / s) / r;
    }
    interaction_matrix[ordinal] = a;
    if (i == j)
    {
        let cn = aux[i].y;
        aux[i].x = -param[i].x + param[i].z * cn / sqrt(cn + 1.0e-14);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void eeq_init(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let n = config.dims.x;
    let i = id.x + id.y * grid.x * 64u;
    if (i >= n)
    {
        return;
    }
    let initial = select(config.dims.y == 1u, 0.0, config.values.x / float(n));
    var ax = 0.0;
    if (config.dims.y == 0u)
    {
        for (var j = 0u; j < n; j += 1u)
        {
            ax += interaction_matrix[i * n + j] * initial;
        }
    }
    let b = select(config.dims.y == 1u, response[4u * i].x, aux[i].x);
    vecs[i] = float4(initial, b - ax, 0.0, 0.0);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void eeq_start()
{
    let n = config.dims.x;
    var mean = 0.0;
    var norm = 0.0;
    var b2 = 0.0;
    for (var i = 0u; i < n; i += 1u)
    {
        mean += vecs[i].y;
        b2 += select(config.dims.y == 1u, response[4u * i].x * response[4u * i].x, aux[i].x * aux[i].x);
    }
    mean /= float(n);
    for (var i = 0u; i < n; i += 1u)
    {
        let v = vecs[i].y - mean;
        vecs[i].y = v;
        vecs[i].z = v;
        norm += v * v;
    }
    let done = sqrt(norm) <= config.values.y * sqrt(1.0 + b2);
    control[0] = float4(norm, select(done, 1.0, 0.0), 0.0, 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void eeq_matvec(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let n = config.dims.x;
    let i = id.x + id.y * grid.x * 64u;
    if (i >= n || control[0].y != 0.0)
    {
        return;
    }
    var ap = 0.0;
    for (var j = 0u; j < n; j += 1u)
    {
        ap += interaction_matrix[i * n + j] * vecs[j].z;
    }
    vecs[i].w = ap;
}

// Keep the projected residual and norm in atom order. A negative value
// stops the search direction update after convergence or a curvature error.
float projected_step()
{
    if (control[0].y != 0.0)
    {
        return -1.0;
    }
    let n = config.dims.x;
    var p_ap = 0.0;
    var ap_sum = 0.0;
    for (var i = 0u; i < n; i += 1u)
    {
        p_ap += vecs[i].z * vecs[i].w;
        ap_sum += vecs[i].w;
    }
    let old = control[0].x;
    if (!finite(p_ap) || p_ap <= 0.0 || old <= 0.0)
    {
        control[0].y = -1.0;
        control[0].w = 2.0;
        set_active_dispatch(false);
        return -1.0;
    }
    let alpha = old / p_ap;
    let ap_mean = ap_sum / float(n);
    var mean = 0.0;
    for (var i = 0u; i < n; i += 1u)
    {
        var v = vecs[i];
        v.x += alpha * v.z;
        v.y -= alpha * (v.w - ap_mean);
        vecs[i] = v;
        mean += v.y;
    }
    mean /= float(n);
    var norm = 0.0;
    for (var i = 0u; i < n; i += 1u)
    {
        let r = vecs[i].y - mean;
        vecs[i].y = r;
        norm += r * r;
    }
    let tolerance = config.values.y;
    let done = sqrt(norm) <= tolerance;
    let beta = norm / old;
    control[0] = float4(norm, select(done, 1.0, 0.0), control[0].z + 1.0, 0.0);
    set_active_dispatch(!done);
    return select(done, -1.0, beta);
}

// Slang also emits a texture barrier for DeviceMemoryBarrierWithGroupSync.
void storage_barrier()
{
    __target_switch
    {
    case wgsl:
        __intrinsic_asm "storageBarrier()";
    default:
        DeviceMemoryBarrierWithGroupSync();
    }
}

groupshared float step_beta;

[shader("compute")]
[numthreads(64, 1, 1)]
void eeq_step(uint lane : SV_GroupIndex)
{
    if (lane == 0u)
    {
        step_beta = projected_step();
    }
    // Publish the residual in storage and beta in shared memory.
    storage_barrier();
    GroupMemoryBarrierWithGroupSync();
    let beta = step_beta;
    if (beta < 0.0)
    {
        return;
    }
    for (var i = lane; i < config.dims.x; i += 64u)
    {
        vecs[i].z = vecs[i].y + beta * vecs[i].z;
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void eeq_finalize()
{
    if (control[0].y != 1.0)
    {
        return;
    }
    let n = config.dims.x;
    var sum = 0.0;
    var compensation = 0.0;
    for (var i = 0u; i < n; i += 1u)
    {
        let value = vecs[i].x;
        let next = sum + value;
        if (abs(sum) >= abs(value))
        {
            compensation += (sum - next) + value;
        }
        else
        {
            compensation += (value - next) + sum;
        }
        sum = next;
    }
    let required = select(config.dims.y == 1u, 0.0, config.values.x);
    let correction = (required - (sum + compensation)) / float(n);
    for (var i = 0u; i < n; i += 1u)
    {
        vecs[i].x += correction;
        if (config.dims.y == 0u)
        {
            charges[i] = vecs[i].x;
        }
    }
}

// This entry uses a dedicated bind group: binding 3 points to the EEQ
// response buffer and binding 8 to the D4 high/low terminal records.
// D4 Response has eight vec4 fields, with dE/dq at field seven (.x).
[shader("compute")]
[numthreads(64, 1, 1)]
void eeq_import_d4_potential(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let n = config.dims.x;
    let i = id.x + id.y * grid.x * 64u;
    if (i >= n)
    {
        return;
    }
    let high = response[8u * (2u + i) + 7u].x;
    let low = response[8u * (2u + n + i) + 7u].x;
    interaction_matrix[16u * i] = high + low;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void eeq_response(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let n = config.dims.x;
    let i = id.x + id.y * grid.x * 64u;
    if (i >= n)
    {
        return;
    }
    let qi = charges[i];
    let zi = vecs[i].x;
    let cn = aux[i].y;
    let cap = softplus(8.0);
    let slope_cap = 1.0 - exp(cn - cap);
    let wi = zi * param[i].z * (0.5 * cn + 1.0e-14) / pow(cn + 1.0e-14, 1.5) * slope_cap;
    var g = float3(0.0);
    var sx = float3(0.0);
    var sy = float3(0.0);
    var sz = float3(0.0);
    for (var j = 0u; j < n; j += 1u)
    {
        if (i == j)
        {
            continue;
        }
        let v = pos[i].xyz - pos[j].xyz;
        let r2 = dot(v, v);
        if (r2 < 1.0e-12)
        {
            continue;
        }
        let r = sqrt(r2);
        let qj = charges[j];
        let zj = vecs[j].x;
        let gamma = inverse_sqrt(param[i].w * param[i].w + param[j].w * param[j].w);
        let arg = gamma * r;
        // Off-diagonal J_ij already stores erf(gamma*r)/r for this geometry.
        // Reuse it for the analytic derivative instead of evaluating erf twice.
        let kernel = interaction_matrix[i * n + j];
        let slope = (1.1283791670955126 * gamma * exp(-arg * arg) - kernel) / r2;
        let weight = -(zi * qj + zj * qi);
        var dv = weight * slope * v;
        if (r <= 25.0)
        {
            let rc = pos[i].w + pos[j].w;
            let t = -7.5 * (r - rc) / rc;
            let cnj = aux[j].y;
            let sj = 1.0 - exp(cnj - cap);
            let wj = zj * param[j].z * (0.5 * cnj + 1.0e-14) / pow(cnj + 1.0e-14, 1.5) * sj;
            let deriv = -7.5 / (1.772453850905516 * rc) * exp(-t * t);
            dv += (wi + wj) * deriv / r * v;
        }
        g += dv;
        sx += 0.5 * dv.x * v;
        sy += 0.5 * dv.y * v;
        sz += 0.5 * dv.z * v;
    }
    response[4u * i] = float4(g, 0.0);
    response[4u * i + 1u] = float4(sx, 0.0);
    response[4u * i + 2u] = float4(sy, 0.0);
    response[4u * i + 3u] = float4(sz, 0.0);
}

groupshared float fused_q[512];
groupshared float fused_r[512];
groupshared float fused_p[512];
groupshared float fused_ap[512];
groupshared float fused_norm;
groupshared uint fused_done;
groupshared uint fused_error;
groupshared uint fused_steps;
// One-workgroup projected Krylov solve for small and medium molecules.
// All iterations share workgroup storage; a single dispatch removes 192
// per-iteration dispatches and global-memory synchronization traffic.
[shader("compute")]
[numthreads(64, 1, 1)]
void eeq_fused(uint lane : SV_GroupIndex)
{
    let n = config.dims.x;
    if (n == 0u || n > 512u)
    {
        return;
    }
    let adjoint = config.dims.y == 1u;
    let uniform_charge = select(adjoint, 0.0, config.values.x / float(n));
    for (var i = lane; i < n; i += 64u)
    {
        var ax = 0.0;
        if (!adjoint)
        {
            for (var j = 0u; j < n; j += 1u)
            {
                ax += interaction_matrix[i * n + j] * uniform_charge;
            }
        }
        let b = select(adjoint, response[4u * i].x, aux[i].x);
        fused_q[i] = uniform_charge;
        fused_r[i] = b - ax;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        var mean = 0.0;
        var r2 = 0.0;
        for (var i = 0u; i < n; i += 1u)
        {
            mean += fused_r[i];
        }
        mean /= float(n);
        for (var i = 0u; i < n; i += 1u)
        {
            let r = fused_r[i] - mean;
            fused_r[i] = r;
            fused_p[i] = r;
            r2 += r * r;
        }
        fused_norm = r2;
        fused_done = select(sqrt(r2) <= config.values.y, 1u, 0u);
        fused_error = 0u;
        fused_steps = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    for (var iter = 0u; iter < config.dims.z; iter += 1u)
    {
        if (fused_done != 0u)
        {
            break;
        }
        for (var i = lane; i < n; i += 64u)
        {
            var ap = 0.0;
            for (var j = 0u; j < n; j += 1u)
            {
                ap += interaction_matrix[i * n + j] * fused_p[j];
            }
            fused_ap[i] = ap;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u)
        {
            var denom = 0.0;
            var mean_ap = 0.0;
            for (var i = 0u; i < n; i += 1u)
            {
                denom += fused_p[i] * fused_ap[i];
                mean_ap += fused_ap[i];
            }
            if (!finite(denom) || denom <= 0.0 || fused_norm <= 0.0)
            {
                fused_done = 2u;
                fused_error = 2u;
            }
            else
            {
                let alpha = fused_norm / denom;
                mean_ap /= float(n);
                var mean_r = 0.0;
                for (var i = 0u; i < n; i += 1u)
                {
                    fused_q[i] += alpha * fused_p[i];
                    fused_r[i] -= alpha * (fused_ap[i] - mean_ap);
                    mean_r += fused_r[i];
                }
                mean_r /= float(n);
                var norm = 0.0;
                for (var i = 0u; i < n; i += 1u)
                {
                    fused_r[i] -= mean_r;
                    norm += fused_r[i] * fused_r[i];
                }
                let beta = norm / fused_norm;
                fused_norm = norm;
                fused_steps += 1u;
                if (sqrt(norm) <= config.values.y)
                {
                    fused_done = 1u;
                }
                else
                {
                    for (var i = 0u; i < n; i += 1u)
                    {
                        fused_p[i] = fused_r[i] + beta * fused_p[i];
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        var sum = 0.0;
        var correction = 0.0;
        for (var i = 0u; i < n; i += 1u)
        {
            let v = fused_q[i];
            let next = sum + v;
            if (abs(sum) >= abs(v))
            {
                correction += (sum - next) + v;
            }
            else
            {
                correction += (v - next) + sum;
            }
            sum = next;
        }
        let needed = select(adjoint, 0.0, config.values.x);
        let shift = (needed - (sum + correction)) / float(n);
        for (var i = 0u; i < n; i += 1u)
        {
            let x = fused_q[i] + shift;
            vecs[i].x = x;
            if (!adjoint)
            {
                charges[i] = x;
            }
        }
        control[0] =
            float4(fused_norm, select(fused_done == 1u, 1.0, 0.0), float(fused_steps), float(fused_error));
    }
}
