// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common/intrinsics.slang"
// Direct periodic EEQBC2025 primal preparation and reverse response.
// Source: multicharge/eeqbc2025.rs::{assemble_periodic_validated,
// periodic_charge_response_rhs_direction,accumulate_coordination}.
// Dispatch descriptors -> couplings -> system -> LU/primal+transpose solve ->
// reverse -> CN reverse. Insert compute-pass boundaries between all stages.
// Inputs contain raw positions, immutable parameters and integer topology only.
// The constrained solution/adjoint stays in State.solve.zw. No dq/dR is formed.
// Reverse uses z^T(db-dA*x) including the periodic self-capacitance subtraction.
struct Params
{
    uint4 counts;         // nat,images,CN integer offset/count
    uint4 ranges;         // direct integer offset/count, reserved
    float4 global_values; // radius CN scale,bond capacity decay,CN cutoff,CN steepness
    float4 options;       // CN normalization exponent,total charge,reserved
    float4 cell0;
    float4 cell1;
    float4 cell2;
};

struct Atom
{
    float4 position;
    float4 p0;
    float4 p1;
    float4 p2;
};

// position.xyz/psi; p0 eta,eta_qloc,R0,CNavg; p1 chi,chi_CN,chi_qloc,capacitance;
// p2 covalent radius,normalized Pauling EN,0,0. VdW pair radii are immutable.
struct Pair
{
    uint4 topology;
    float4 values;
}; // WS offset/count; values.x=pair VdW radius
struct State
{
    float4 descriptor;
    float4 chain;
    float4 solve;
    float4 adjoints;
};

// descriptor R,eta,chi,CN; chain qloc,dR/dCN,Csum,0; solve b,bar_q,x,z;
// adjoints bar_CN,bar_qloc,normal residual,transpose residual
struct Response
{
    float4 gi;
    float4 gj;
    float4 gk;
    float4 sigma0;
    float4 sigma1;
    float4 sigma2;
    float4 cn;
    float4 q;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<Pair> pairs;
[[vk::binding(3, 0)]] StructuredBuffer<int4> images;
[[vk::binding(4, 0)]] RWStructuredBuffer<State> states;
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> couplings;  // C_ij,negative screened C_ij
[[vk::binding(6, 0)]] RWStructuredBuffer<float> system;      // (nat+1)^2 row major
[[vk::binding(7, 0)]] RWStructuredBuffer<Response> response; // nat, aggregate strain over rows
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint atoms_length()
{
    uint count, stride;
    atoms.GetDimensions(count, stride);
    return count;
}

uint couplings_length()
{
    uint count, stride;
    couplings.GetDimensions(count, stride);
    return count;
}

uint images_length()
{
    uint count, stride;
    images.GetDimensions(count, stride);
    return count;
}

uint pairs_length()
{
    uint count, stride;
    pairs.GetDimensions(count, stride);
    return count;
}

uint response_length()
{
    uint count, stride;
    response.GetDimensions(count, stride);
    return count;
}

uint states_length()
{
    uint count, stride;
    states.GetDimensions(count, stride);
    return count;
}

uint system_length()
{
    uint count, stride;
    system.GetDimensions(count, stride);
    return count;
}

static const float SQRT_PI = 1.772453850905516;
static const float SQRT_2_PI = 0.7978845608028654;
static const float EPS = 1.4901161193847656e-8;

bool finite4(float4 x)
{
    return all((asuint(x) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

float erf_value(float x)
{
    let a = abs(x);
    if (a == 0.0)
    {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.3275911 * a);
    return sign(x) *
           (1.0 - t *
                      (0.254829592 +
                       t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) *
                      exp(-a * a));
}

bool range_ok(uint first, uint count)
{
    return first <= params.counts.y && count <= params.counts.y - first;
}

bool layout_ok()
{
    let n = params.counts.x;
    if (n == 0u || n == 0xffffffffu)
    {
        return false;
    }
    let m = n + 1u;
    return n <= atoms_length() && m <= states_length() && n <= response_length() &&
           n <= pairs_length() / n && n <= couplings_length() / n && m <= system_length() / m &&
           params.counts.y <= images_length() && range_ok(params.counts.z, params.counts.w) &&
           range_ok(params.ranges.x, params.ranges.y);
}

float3 translation(uint index)
{
    let v = float3(images[index].xyz);
    return params.cell0.xyz * v.x + params.cell1.xyz * v.y + params.cell2.xyz * v.z;
}

bool atom_valid(Atom a)
{
    return finite4(a.position) && finite4(a.p0) && finite4(a.p1) && finite4(a.p2) && a.p0.z > 0.0 &&
           a.p0.w > 0.0 && a.p1.w >= 0.0 && a.p2.x > 0.0;
}

bool parameters_valid()
{
    return finite4(params.global_values) && finite4(params.options) && finite4(params.cell0) &&
           finite4(params.cell1) && finite4(params.cell2) && params.global_values.y > 0.0 &&
           params.global_values.z > 0.0 &&
           abs(dot(params.cell0.xyz, cross(params.cell1.xyz, params.cell2.xyz))) > EPS;
}

void add2(inout float2 sum, inout float2 error, float2 value)
{
    let y = value - error;
    let t = sum + y;
    error = (t - sum) - y;
    sum = t;
}

void add4(inout float4 sum, inout float4 error, float4 value)
{
    let y = value - error;
    let t = sum + y;
    error = (t - sum) - y;
    sum = t;
}

float2 count_value(float r, float rcov)
{
    let k = params.global_values.w / pow(rcov, params.options.x);
    let argument = -k * (r - rcov);
    return float2(0.5 * (1.0 + erf_value(argument)), -k / SQRT_PI * exp(-argument * argument));
}

bool valid_pair(Pair p)
{
    return range_ok(p.topology.x, 27u) && p.topology.y == 1u + countbits(p.topology.w) &&
           p.topology.z < 27u && p.topology.w < (1u << 27u) &&
           (p.topology.w & (1u << p.topology.z)) == 0u && finite4(p.values) && p.values.x > 0.0;
}

float3 next_ws(Pair p, uint ordinal, inout uint bits)
{
    var index = p.topology.z;
    if (ordinal != 0u)
    {
        index = uint(firstbitlow(bits));
        bits = bits & (bits - 1u);
    }
    return translation(p.topology.x + index);
}

float4 kernel(float r, float gamma, float rvdw, float capi, float capj)
{
    let k = params.global_values.y / rvdw;
    let argument = -k * (r - rvdw);
    let pref = sqrt(capi * capj);
    let capacity = 0.5 * pref * (1.0 + erf_value(argument));
    let dc = -pref * k / SQRT_PI * exp(-argument * argument);
    let screened = erf_value(gamma * r) / r;
    let ds = 2.0 * gamma / SQRT_PI * exp(-gamma * gamma * r * r) / r - screened / r;
    return float4(capacity, -capacity * screened, dc, -dc * screened - capacity * ds);
}

void initialize_atom(uint i)
{
    if (i >= params.counts.x)
    {
        return;
    }
    if (!layout_ok())
    {
        status[0].or (1u);
        return;
    }
    states[i].descriptor = float4(0.0);
    states[i].chain = float4(0.0);
    states[i].adjoints = float4(0.0);
    let ai = atoms[i];
    if (!parameters_valid() || !atom_valid(ai))
    {
        status[0].or (4u);
        return;
    }
    var sums = float2(0.0);
    var errors = float2(0.0);
    for (var j = 0u; j < params.counts.x; j += 1u)
    {
        let aj = atoms[j];
        if (!atom_valid(aj))
        {
            status[0].or (4u);
            return;
        }
        let den = aj.p2.y - ai.p2.y;
        let rcov = ai.p2.x + aj.p2.x;
        for (var image = 0u; image < params.counts.w; image += 1u)
        {
            let v = ai.position.xyz - aj.position.xyz - translation(params.counts.z + image);
            let r2 = dot(v, v);
            if (r2 < 1.0e-12 || r2 > params.global_values.z * params.global_values.z)
            {
                continue;
            }
            let value = count_value(sqrt(r2), rcov).x;
            add2(sums, errors, value * float2(1.0, den));
        }
    }
    let cn = sums.x - errors.x;
    let qloc = sums.y - errors.y + params.options.y / float(params.counts.x);
    let dr = -ai.p0.z * params.global_values.x / pow(ai.p0.w, params.options.x);
    let radius = ai.p0.z + dr * cn;
    let eta = ai.p0.x + ai.p0.y * qloc;
    let chi = -ai.p1.x + ai.p1.y * cn + ai.p1.z * qloc + ai.position.w;
    if (radius <= 0.0 || !finite4(float4(radius, eta, chi, cn)))
    {
        status[0].or (2u);
        return;
    }
    states[i].descriptor = float4(radius, eta, chi, cn);
    states[i].chain = float4(qloc, dr, 0.0, 0.0);
}

void prepare_pair(uint index)
{
    if (!layout_ok())
    {
        status[0].or (1u);
        return;
    }
    let n = params.counts.x;
    if (index >= n * n)
    {
        return;
    }
    couplings[index] = float2(0.0);
    if (status[0].load() != 0u)
    {
        return;
    }
    let i = index / n;
    let j = index % n;
    let p = pairs[index];
    if (!valid_pair(p))
    {
        status[0].or (1u);
        return;
    }
    let ai = atoms[i];
    let aj = atoms[j];
    let ri = states[i].descriptor.x;
    let rj = states[j].descriptor.x;
    let gamma = inverse_sqrt(ri * ri + rj * rj);
    var sum = float2(0.0);
    var error = float2(0.0);
    let weight = 1.0 / float(p.topology.y);
    var bits = p.topology.w;
    for (var ws = 0u; ws < p.topology.y; ws += 1u)
    {
        let shift = next_ws(p, ws, bits);
        let rij = select(i == j, shift, ai.position.xyz - aj.position.xyz - shift);
        for (var image = 0u; image < params.ranges.y; image += 1u)
        {
            let v = rij + translation(params.ranges.x + image);
            let r = length(v);
            if (r < EPS)
            {
                continue;
            }
            add2(sum, error, weight * kernel(r, gamma, p.values.x, ai.p1.w, aj.p1.w).xy);
        }
    }
    let value = sum - error;
    if (!finite4(float4(value, 0.0, 0.0)))
    {
        status[0].or (8u);
        return;
    }
    couplings[index] = value;
}

void assemble(uint i)
{
    if (!layout_ok())
    {
        status[0].or (1u);
        return;
    }
    let n = params.counts.x;
    let m = n + 1u;
    if (i >= m)
    {
        return;
    }
    if (i == n)
    {
        for (var j = 0u; j < n; j += 1u)
        {
            system[i * m + j] = 1.0;
        }
        system[i * m + n] = 0.0;
        states[i].solve = float4(params.options.y, 0.0, 0.0, 0.0);
        return;
    }
    var sums = float2(0.0);
    var errors = float2(0.0);
    let chi = states[i].descriptor.z;
    for (var j = 0u; j < n; j += 1u)
    {
        let pair = couplings[i * n + j];
        system[i * m + j] = pair.y;
        add2(sums, errors, float2(pair.x, select(i == j, 0.0, pair.x * (chi - states[j].descriptor.z))));
    }
    let total = sums - errors;
    states[i].chain.z = total.x;
    states[i].solve.x = total.y;
    system[i * m + i] += total.x * (states[i].descriptor.y + SQRT_2_PI / states[i].descriptor.x) + 1.0;
    system[i * m + n] = 1.0;
    // b excludes the periodic self capacitance exactly; A retains it.
}

void reverse(uint i)
{
    if (!layout_ok())
    {
        status[0].or (1u);
        return;
    }
    let n = params.counts.x;
    if (i >= n)
    {
        return;
    }
    Response result = (Response)0;
    response[i] = result;
    states[i].adjoints.x = 0.0;
    states[i].adjoints.y = 0.0;
    if (status[0].load() != 0u)
    {
        return;
    }
    let ai = atoms[i];
    let state_i = states[i];
    let radius = state_i.descriptor.x;
    let xi = state_i.solve.z;
    let zi = state_i.solve.w;
    let diag_i = state_i.descriptor.y + SQRT_2_PI / radius;
    var gradient = float4(0.0);
    var gradient_error = float4(0.0);
    float4 sigma[3] = {};
    float4 sigma_error[3] = {};
    var adj_radius = zi * xi * state_i.chain.z * SQRT_2_PI / (radius * radius);
    let adj_eta = -zi * xi * state_i.chain.z;
    var adj_chi = 0.0;
    for (var j = 0u; j < n; j += 1u)
    {
        let aj = atoms[j];
        let descriptor_j = states[j].descriptor;
        let solve_j = states[j].solve;
        let rj = descriptor_j.x;
        let xj = solve_j.z;
        let zj = solve_j.w;
        let p = pairs[i * n + j];
        let gamma = inverse_sqrt(radius * radius + rj * rj);
        let same = i == j;
        let diag_j = descriptor_j.y + SQRT_2_PI / rj;
        var bc = (zi - zj) * (state_i.descriptor.z - descriptor_j.z) - zi * xi * diag_i - zj * xj * diag_j;
        var bf = -(zi * xj + zj * xi);
        if (same)
        {
            bc = -zi * xi * diag_i;
            bf = -zi * xi;
        }
        if (!same)
        {
            adj_chi += couplings[i * n + j].x * (zi - zj);
        }
        let weight = 1.0 / float(p.topology.y);
        var bits = p.topology.w;
        for (var ws = 0u; ws < p.topology.y; ws += 1u)
        {
            let shift = next_ws(p, ws, bits);
            let rij = select(same, shift, ai.position.xyz - aj.position.xyz - shift);
            for (var image = 0u; image < params.ranges.y; image += 1u)
            {
                let v = rij + translation(params.ranges.x + image);
                let r = length(v);
                if (r < EPS)
                {
                    continue;
                }
                let k = kernel(r, gamma, p.values.x, ai.p1.w, aj.p1.w);
                let g = weight * (bc * k.z + bf * k.w) / r * v;
                if (!same)
                {
                    add4(gradient, gradient_error, float4(g, 0.0));
                }
                for (var axis = 0u; axis < 3u; axis += 1u)
                {
                    // Pass function-local variables: SPIR-V backends can fail
                    // to cache pointers to dynamically indexed local arrays.
                    var sum = sigma[axis];
                    var error = sigma_error[axis];
                    add4(sum, error, float4(select(same, 1.0, 0.5) * g[axis] * v, 0.0));
                    sigma[axis] = sum;
                    sigma_error[axis] = error;
                }
                let dgamma = -select(same, 2.0 * radius, radius) * gamma * gamma * gamma;
                adj_radius += weight * bf * (-k.x) * 2.0 / SQRT_PI * exp(-gamma * gamma * r * r) * dgamma;
            }
        }
    }
    states[i].adjoints.x = state_i.chain.y * adj_radius + ai.p1.y * adj_chi;
    states[i].adjoints.y = ai.p0.y * adj_eta + ai.p1.z * adj_chi;
    result.gi = gradient - gradient_error;
    result.sigma0 = sigma[0] - sigma_error[0];
    result.sigma1 = sigma[1] - sigma_error[1];
    result.sigma2 = sigma[2] - sigma_error[2];
    if (!finite4(result.gi) || !finite4(result.sigma0) || !finite4(result.sigma1) ||
        !finite4(result.sigma2) || !finite4(states[i].adjoints))
    {
        status[0].or (8u);
        return;
    }
    response[i] = result;
}

void reverse_cn(uint i)
{
    if (!layout_ok())
    {
        status[0].or (1u);
        return;
    }
    let n = params.counts.x;
    if (i >= n)
    {
        return;
    }
    if (status[0].load() != 0u)
    {
        Response zero = (Response)0;
        response[i] = zero;
        return;
    }
    let ai = atoms[i];
    let bi = states[i].adjoints.xy;
    var result = response[i];
    var gradient = float4(0.0);
    var ge = float4(0.0);
    float4 sigma[3] = {};
    float4 se[3] = {};
    for (var j = 0u; j < n; j += 1u)
    {
        let aj = atoms[j];
        let bj = states[j].adjoints.xy;
        let bar = bi.x + bj.x + (aj.p2.y - ai.p2.y) * (bi.y - bj.y);
        for (var image = 0u; image < params.counts.w; image += 1u)
        {
            let v = ai.position.xyz - aj.position.xyz - translation(params.counts.z + image);
            let r2 = dot(v, v);
            if (r2 < 1.0e-12 || r2 > params.global_values.z * params.global_values.z)
            {
                continue;
            }
            let r = sqrt(r2);
            let radial = count_value(r, ai.p2.x + aj.p2.x).y;
            let g = bar * radial / r * v;
            if (i != j)
            {
                add4(gradient, ge, float4(g, 0.0));
            }
            for (var axis = 0u; axis < 3u; axis += 1u)
            {
                var sum = sigma[axis];
                var error = se[axis];
                add4(sum, error, float4(0.5 * g[axis] * v, 0.0));
                sigma[axis] = sum;
                se[axis] = error;
            }
        }
    }
    result.gi += gradient - ge;
    result.sigma0 += sigma[0] - se[0];
    result.sigma1 += sigma[1] - se[1];
    result.sigma2 += sigma[2] - se[2];
    if (!finite4(result.gi) || !finite4(result.sigma0) || !finite4(result.sigma1) ||
        !finite4(result.sigma2))
    {
        status[0].or (8u);
        return;
    }
    response[i] = result;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_eeqbc_descriptors_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    initialize_atom(gid.x + gid.y * grid.x * 64u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_eeqbc_couplings_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    prepare_pair(gid.x + gid.y * grid.x * 64u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_eeqbc_system_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    assemble(gid.x + gid.y * grid.x * 64u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_eeqbc_reverse_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    reverse(gid.x + gid.y * grid.x * 64u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_eeqbc_cn_reverse_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    reverse_cn(gid.x + gid.y * grid.x * 64u);
}
