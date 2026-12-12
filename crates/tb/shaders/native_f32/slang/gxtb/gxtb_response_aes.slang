// SPDX-License-Identifier: LGPL-3.0-or-later
// Direct periodic SD/DD/SQ response. Physical DQ/QQ response is composed from
// gxtb_response_aes_higher.wgsl with independent real-space image support.
// Sources: coulomb/multipole.rs, xtb/gxtb/multipole/electrostatics.rs and
// gxtb_periodic_aes_static_main.wgsl. No CPU Ewald matrices or derivatives.
// Mode 0: fixed-Cartesian-moment energy derivative including all affine strain.
// Mode 1: variational Cartesian/CN and symmetric physical strain derivative.
// Mode 2: explicit released unscaled-first-dipole/no-short-trace convention;
//         unit Ewald asymptotes, direct+self CN response, maintained writer sigma.
// Task i>=j is unordered and preserves the endpoint order in the released route.
// Moment quadrupoles use xx,xy,yy,xz,yz,zz, including nonzero trace test inputs.
struct Params
{
    uint4 counts;   // tasks,atoms,images,mode
    uint4 ewald;    // direct offset/count,reciprocal integer offset/count
    float4 damping; // k3,k5,k3s,k5s
    float4 weights; // SD,DD,SQ,alpha
    float4 cell0;
    float4 cell1;
    float4 cell2;
};

struct Atom
{
    float4 position;
    float4 descriptor;
    float4 coefficients;
    float4 adjoint;
}; // descriptor CN,charge,0,0; coefficients.x=CN dipole scale
struct Moment
{
    float4 dipole;
    float4 q0;
    float4 q1;
}; // q0 xx,xy,yy,xz; q1 yz,zz,0,0
struct Task
{
    uint4 atom_ws;
    float4 parameters;
}; // i,j,WS offset/count; reference distance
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

struct Sum
{
    float4 values[5];
    float4 errors[5];
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<Moment> moments;
[[vk::binding(3, 0)]] StructuredBuffer<Task> tasks;
[[vk::binding(4, 0)]] StructuredBuffer<int4> images;
[[vk::binding(5, 0)]] RWStructuredBuffer<Response> output;
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint atoms_length()
{
    uint count, stride;
    atoms.GetDimensions(count, stride);
    return count;
}

uint images_length()
{
    uint count, stride;
    images.GetDimensions(count, stride);
    return count;
}

uint moments_length()
{
    uint count, stride;
    moments.GetDimensions(count, stride);
    return count;
}

uint output_length()
{
    uint count, stride;
    output.GetDimensions(count, stride);
    return count;
}

uint tasks_length()
{
    uint count, stride;
    tasks.GetDimensions(count, stride);
    return count;
}

static const float PI = 3.141592653589793;
static const float SQRT_PI = 1.772453850905516;
static const float EPS = 1.4901161193847656e-8;

bool finite4(float4 x)
{
    return all((asuint(x) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

float portable_erf(float x)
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
    return first <= params.counts.z && count <= params.counts.z - first;
}

float3 translation(uint index)
{
    let n = float3(images[index].xyz);
    return n.x * params.cell0.xyz + n.y * params.cell1.xyz + n.z * params.cell2.xyz;
}

float3 qmul(Moment m, float3 v)
{
    return float3(m.q0.x * v.x + m.q0.y * v.y + m.q0.w * v.z, m.q0.y * v.x + m.q0.z * v.y + m.q1.x * v.z,
                  m.q0.w * v.x + m.q1.x * v.y + m.q1.y * v.z);
}

float qtrace(Moment m)
{
    return m.q0.x + m.q0.z + m.q1.y;
}

void add(inout Sum a, uint slot, float4 value)
{
    let adjusted = value - a.errors[slot];
    let updated = a.values[slot] + adjusted;
    a.errors[slot] = (updated - a.values[slot]) - adjusted;
    a.values[slot] = updated;
}

void add_sigma(inout Sum a, float3 g, float3 v, float weight)
{
    for (var row = 0u; row < 3u; row += 1u)
    {
        var sigma = -g[row] * v;
        if (params.counts.w != 0u)
        {
            sigma = -0.5 * (g[row] * v + v[row] * g);
        }
        add(a, 1u + row, float4(weight * sigma, 0.0));
    }
}

float3 tensor3(float3 left, float3 right, float3 v, float e2, float e3)
{
    let lv = dot(left, v);
    let rv = dot(right, v);
    return -15.0 * e3 * lv * rv * v + 3.0 * e2 * (dot(left, right) * v + lv * right + rv * left);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_aes_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = gid.x + gid.y * grid.x * 64u;
    if (index >= params.counts.x)
    {
        return;
    }
    if (index >= output_length())
    {
        status[0].or (1u);
        return;
    }
    Response result = (Response)0;
    output[index] = result;
    let n = params.counts.y;
    let mode = params.counts.w;
    if (index >= tasks_length() || n > atoms_length() || n > moments_length() ||
        params.counts.z > images_length() || mode > 2u)
    {
        status[0].or (1u);
        return;
    }
    let task = tasks[index];
    let t = task.atom_ws;
    if (t.x >= n || t.y >= n || t.x < t.y || t.w == 0u || !range_ok(t.z, t.w) ||
        !range_ok(params.ewald.x, params.ewald.y) || !range_ok(params.ewald.z, params.ewald.w))
    {
        status[0].or (1u);
        return;
    }
    let ai = atoms[t.x];
    let aj = atoms[t.y];
    let ti = moments[t.x];
    let tj = moments[t.y];
    if (!finite4(ai.position) || !finite4(aj.position) || !finite4(ai.descriptor) ||
        !finite4(aj.descriptor) || !finite4(ai.coefficients) || !finite4(aj.coefficients) ||
        !finite4(ti.dipole) || !finite4(tj.dipole) || !finite4(ti.q0) || !finite4(ti.q1) ||
        !finite4(tj.q0) || !finite4(tj.q1) || !finite4(task.parameters) || !finite4(params.damping) ||
        !finite4(params.weights) || !finite4(params.cell0) || !finite4(params.cell1) ||
        !finite4(params.cell2))
    {
        status[0].or (4u);
        return;
    }
    let determinant = dot(params.cell0.xyz, cross(params.cell1.xyz, params.cell2.xyz));
    let volume = abs(determinant);
    let alpha = params.weights.w;
    if (!finite4(float4(volume)) || volume <= EPS || alpha <= 0.0 || ai.descriptor.x < 0.0 ||
        aj.descriptor.x < 0.0 || task.parameters.x < 0.0)
    {
        status[0].or (2u);
        return;
    }
    let roots = sqrt(float2(ai.descriptor.x, aj.descriptor.x) + float2(1.0e-12));
    let cn_parameters = float2(ai.coefficients.x, aj.coefficients.x);
    let scale = float2(1.0) + cn_parameters * (roots - float2(1.0e-6));
    let ds = 0.5 * cn_parameters / roots;
    let ri = ti.dipole.xyz;
    let rj = tj.dipole.xyz;
    let mi = scale.x * ri;
    let mj = scale.y * rj;
    let qi = ai.descriptor.y;
    let qj = aj.descriptor.y;
    let a = qj * mi - qi * mj;
    let trace = qj * qtrace(ti) + qi * qtrace(tj);
    let mm = dot(mi, mj);
    let weights = params.weights.xyz;
    let asym = select(mode == 2u, float2(1.0), params.damping.xy);
    let cell_scale = 2.0 * PI / determinant;
    let b0 = cell_scale * cross(params.cell1.xyz, params.cell2.xyz);
    let b1 = cell_scale * cross(params.cell2.xyz, params.cell0.xyz);
    let b2 = cell_scale * cross(params.cell0.xyz, params.cell1.xyz);
    let fac = 4.0 * PI / volume;
    let same = t.x == t.y;
    let pair_weight = select(same, 0.5, 1.0);
    let ws_weight = pair_weight / float(t.w);
    let displacement = select(same, float3(0.0), aj.position.xyz - ai.position.xyz);
    Sum sums = (Sum)0;
    for (var ws = 0u; ws < t.w; ws += 1u)
    {
        let rij = displacement + translation(t.z + ws);
        for (var image = 0u; image < params.ewald.y; image += 1u)
        {
            let v = rij + translation(params.ewald.x + image);
            let r2 = dot(v, v);
            if (r2 < EPS * EPS)
            {
                continue;
            }
            let r = sqrt(r2);
            let inv = 1.0 / r;
            let g3 = inv * inv * inv;
            let g5 = g3 * inv * inv;
            let g7 = g5 * inv * inv;
            let arg = params.damping.zw * (r - task.parameters.x);
            let fd =
                0.5 * params.damping.xy * (float2(1.0) + float2(portable_erf(arg.x), portable_erf(arg.y)));
            let dfd = params.damping.xy * params.damping.zw / SQRT_PI * exp(-arg * arg);
            let ddmp = r * dfd - float2(3.0, 5.0) * fd;
            let expt = exp(-alpha * alpha * r2) / SQRT_PI;
            let e1 = inv * inv * (-portable_erf(alpha * r) * inv + 2.0 * alpha * expt);
            let e2 = inv * inv * (e1 + 4.0 * alpha * alpha * alpha / 3.0 * expt);
            let e3 = inv * inv * (e2 + 8.0 * alpha * alpha * alpha * alpha * alpha / 15.0 * expt);
            let sd = fd.x * g3 + asym.x * e1;
            let diag = fd.y * g3 + asym.y * e1;
            let rank = fd.y * g5 + asym.y * e2;
            let av = dot(a, v);
            let iv = dot(mi, v);
            let jv = dot(mj, v);
            let qv = qj * qmul(ti, v) + qi * qmul(tj, v);
            let vqv = dot(v, qv);
            let energy = weights.x * sd * av + weights.y * (diag * mm - 3.0 * rank * iv * jv) +
                         weights.z * (rank * vqv - diag * trace / 3.0);
            let gsd = -ddmp.x * g5 * av * v - fd.x * g3 * a + asym.x * (3.0 * e2 * av * v - e1 * a);
            let left = select(mode == 2u, ri, mi);
            let gdd = -2.0 * fd.y * g5 * mm * v + 3.0 * fd.y * g5 * (iv * mj + jv * mi) -
                      (mm * r2 - 3.0 * iv * jv) * ddmp.y * g7 * v + asym.y * tensor3(left, mj, v, e2, e3);
            var gsq = -vqv * ddmp.y * g7 * v - 2.0 * fd.y * g5 * qv +
                      asym.y * (5.0 * e3 * vqv * v - e2 * (trace * v + 2.0 * qv));
            if (mode != 2u)
            {
                gsq += trace * (r * dfd.y - 3.0 * fd.y) * g5 / 3.0 * v;
            }
            let gradient = weights.x * gsd + weights.y * gdd + weights.z * gsq;
            let endpoint = weights.x * sd * float2(qj * dot(ri, v), -qi * dot(rj, v)) +
                           weights.y * float2(diag * dot(ri, mj) - 3.0 * rank * dot(ri, v) * jv,
                                              diag * dot(mi, rj) - 3.0 * rank * iv * dot(rj, v));
            add(sums, 0u, ws_weight * float4(gradient, energy));
            add(sums, 4u, ws_weight * float4(endpoint, 0.0, 0.0));
            add_sigma(sums, gradient, v, ws_weight);
        }
        for (var image = 0u; image < params.ewald.w; image += 1u)
        {
            let m = float3(images[params.ewald.z + image].xyz);
            let g = m.x * b0 + m.y * b1 + m.z * b2;
            let g2 = dot(g, g);
            if (g2 < EPS)
            {
                continue;
            }
            let phase = dot(rij, g);
            let pref = ws_weight * fac * exp(-0.25 * g2 / (alpha * alpha)) / g2;
            let sink = sin(phase) * pref;
            let cosk = cos(phase) * pref;
            let ag = dot(a, g);
            let ig = dot(mi, g);
            let jg = dot(mj, g);
            let qg = qj * qmul(ti, g) + qi * qmul(tj, g);
            let gqg = dot(g, qg);
            // Full +/-G grid: differentiate B once for SD and twice/3 for SQ.
            // Mode 2 retains the explicitly historical coefficients.
            let sd_factor = select(mode == 2u, 2.0, 1.0);
            let sq_factor = select(mode == 2u, 1.0, -1.0 / 3.0);
            let sd = weights.x * asym.x * ag;
            let dd = weights.y * asym.y * ig * jg;
            let sq = sq_factor * weights.z * asym.y * gqg;
            let energy = sd_factor * sink * sd + cosk * (dd + sq);
            let gradient = g * (-sd_factor * cosk * sd + sink * (dd + sq));
            add(sums, 0u, float4(gradient, energy));
            let differentiable_g =
                sd_factor * weights.x * asym.x * sink * a +
                asym.y * cosk * (weights.y * (mi * jg + mj * ig) + 2.0 * sq_factor * weights.z * qg);
            for (var row = 0u; row < 3u; row += 1u)
            {
                var sigma = energy * (2.0 / g2 + 0.5 / (alpha * alpha)) * g[row] * g;
                sigma[row] -= energy;
                if (mode == 0u)
                {
                    sigma -= g[row] * differentiable_g;
                }
                if (mode == 1u)
                {
                    sigma -= 0.5 * (g[row] * differentiable_g + differentiable_g[row] * g);
                }
                add(sums, 1u + row, float4(sigma, 0.0));
            }
            if (mode != 2u)
            {
                let endpoint =
                    sd_factor * weights.x * asym.x * sink * float2(qj * dot(ri, g), -qi * dot(rj, g)) +
                    weights.y * asym.y * cosk * float2(dot(ri, g) * jg, ig * dot(rj, g));
                add(sums, 4u, float4(endpoint, 0.0, 0.0));
            }
        }
    }
    // Volume-dependent isotropic matrix and vacuum surface contributions.
    let constant = pair_weight * asym.y * fac * (0.5 * weights.y * mm - weights.z * trace / 9.0);
    add(sums, 0u, float4(0.0, 0.0, 0.0, constant));
    if (mode != 2u)
    {
        for (var axis = 0u; axis < 3u; axis += 1u)
        {
            var row = float4(0.0);
            row[axis] = -constant;
            add(sums, 1u + axis, row);
        }
    }
    if (mode != 2u)
    {
        add(sums, 4u,
            float4(pair_weight * 0.5 * weights.y * asym.y * fac * float2(dot(ri, mj), dot(mi, rj)), 0.0,
                   0.0));
    }
    if (same)
    {
        let alpha3 = alpha * alpha * alpha;
        let self_dd = -4.0 * asym.y * alpha3 / (3.0 * SQRT_PI);
        let self_sq = 4.0 * asym.y * alpha3 / (9.0 * SQRT_PI);
        add(sums, 0u,
            float4(0.0, 0.0, 0.0, 0.5 * (weights.y * self_dd * mm + weights.z * self_sq * trace)));
        add(sums, 4u, float4(0.5 * weights.y * self_dd * float2(dot(ri, mj), dot(mi, rj)), 0.0, 0.0));
    }
    let ge = sums.values[0] - sums.errors[0];
    if (!same)
    {
        result.gi = ge;
        result.gj = float4(-ge.xyz, 0.0);
    }
    else
    {
        result.gi.w = ge.w;
    }
    result.sigma0 = sums.values[1] - sums.errors[1];
    result.sigma1 = sums.values[2] - sums.errors[2];
    result.sigma2 = sums.values[3] - sums.errors[3];
    result.cn = float4(ds * (sums.values[4] - sums.errors[4]).xy, 0.0, 0.0);
    if (!finite4(result.gi) || !finite4(result.gj) || !finite4(result.sigma0) || !finite4(result.sigma1) ||
        !finite4(result.sigma2) || !finite4(result.cn))
    {
        status[0].or (8u);
        return;
    }
    output[index] = result;
}
