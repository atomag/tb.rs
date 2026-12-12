// SPDX-License-Identifier: LGPL-3.0-or-later
// Direct current-release g-xTB TB1/TB2/TB3 nuclear response.
// Sources: xtb/gxtb/charge/mod.rs; coulomb/shell.rs::{damat_dir_3d,damat_rec_3d};
// gxtb_periodic_tb_static_main.wgsl. CN laws use sqrt(CN+eps)-shift.
// No CPU dgamma/dR, dtau/dR, or geometry-dependent response coefficients.
// TB12 tasks enumerate unordered shell pairs; TB3 tasks enumerate directed pairs.
// Onsite tasks enumerate each shell once (shell_ws.x). WS records and all images
// are integer translations; reciprocal vectors and volume follow the current cell.
// Output uses the 128-byte endpoint Response ABI. Sigma is dE/d(affine strain),
// with alpha and integer-image memberships fixed; public compatibility assignment
// belongs to the caller, separate from this physical tensor.
struct Params
{
    uint4 counts;    // tasks, atoms, shells, available image records
    uint4 ewald;     // direct offset/count, reciprocal integer offset/count
    uint4 tb3;       // TB3 translation offset/count, task-window base, reserved
    float4 values;   // Ewald alpha, radial screening cutoff, Hubbard screening, CN epsilon
    float4 switches; // discontinuity strength, charge offset, erf scale, CN shift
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
}; // descriptor CN,qat,0,0
struct Shell
{
    uint4 owner;
    float4 charge;
    float4 hardness;
}; // atom; qsh,refq,mu0,kmu; U0,kU,Gamma,0
struct Task
{
    uint4 shell_ws;
}; // shell i,j,WS integer offset/count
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

struct Accumulator
{
    float4 sums[5];
    float4 corrections[5];
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<Shell> shells;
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

uint output_length()
{
    uint count, stride;
    output.GetDimensions(count, stride);
    return count;
}

uint shells_length()
{
    uint count, stride;
    shells.GetDimensions(count, stride);
    return count;
}

uint tasks_length()
{
    uint count, stride;
    tasks.GetDimensions(count, stride);
    return count;
}

static const float SQRT_PI = 1.772453850905516;
static const float PI = 3.141592653589793;
static const float EWD_TOL = 1.4901161193847656e-8;
static const float TB3_STRENGTH = 1.3;
static const float TB3_RANGE = 2.3;
static const float TB3_SELF = 0.2093327496;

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
    return first <= params.counts.w && count <= params.counts.w - first;
}

float3 translation(uint index)
{
    let n = float3(images[index].xyz);
    return n.x * params.cell0.xyz + n.y * params.cell1.xyz + n.z * params.cell2.xyz;
}

void accumulate(inout Accumulator a, uint slot, float4 value)
{
    let adjusted = value - a.corrections[slot];
    let updated = a.sums[slot] + adjusted;
    a.corrections[slot] = (updated - a.sums[slot]) - adjusted;
    a.sums[slot] = updated;
}

void add_radial(inout Accumulator a, float3 r, float energy, float radial_over_r, float2 du)
{
    let g = radial_over_r * r;
    accumulate(a, 0u, float4(g, energy));
    accumulate(a, 1u, float4(g.x * r, 0.0));
    accumulate(a, 2u, float4(g.y * r, 0.0));
    accumulate(a, 3u, float4(g.z * r, 0.0));
    accumulate(a, 4u, float4(du, 0.0, 0.0));
}

float2 smooth_cutoff(float r)
{
    let cutoff = params.values.y;
    if (r < cutoff - 1.0)
    {
        return float2(1.0, 0.0);
    }
    if (r > cutoff)
    {
        return float2(0.0);
    }
    let x = r - cutoff + 1.0;
    let x2 = x * x;
    return float2(1.0 + x2 * x * (-10.0 + x * (15.0 - 6.0 * x)), -30.0 * x2 * (1.0 - x) * (1.0 - x));
}

void store(uint index, Response v)
{
    if (!(finite4(v.gi) && finite4(v.gj) && finite4(v.gk) && finite4(v.sigma0) && finite4(v.sigma1) &&
          finite4(v.sigma2) && finite4(v.cn) && finite4(v.q)))
    {
        status[0].or (8u);
        return;
    }
    output[index] = v;
}

void evaluate(uint index, uint kind)
{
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
    if (params.tb3.z > tasks_length() || index > 0xffffffffu - params.tb3.z ||
        params.counts.y > atoms_length() || params.counts.z > shells_length() ||
        params.counts.w > images_length())
    {
        status[0].or (1u);
        return;
    }
    let task_index = params.tb3.z + index;
    if (task_index >= tasks_length())
    {
        status[0].or (1u);
        return;
    }
    let t = tasks[task_index].shell_ws;
    if (t.x >= params.counts.z || t.y >= params.counts.z || !range_ok(t.z, t.w) ||
        !range_ok(params.ewald.x, params.ewald.y) || !range_ok(params.ewald.z, params.ewald.w) ||
        !range_ok(params.tb3.x, params.tb3.y))
    {
        status[0].or (1u);
        return;
    }
    let si = shells[t.x];
    let sj = shells[t.y];
    let i = si.owner.x;
    let j = sj.owner.x;
    if (i >= params.counts.y || j >= params.counts.y)
    {
        status[0].or (1u);
        return;
    }
    let ai = atoms[i];
    let aj = atoms[j];
    if (!finite4(ai.position) || !finite4(aj.position) || !finite4(ai.descriptor) ||
        !finite4(aj.descriptor) || !finite4(si.charge) || !finite4(sj.charge) || !finite4(si.hardness) ||
        !finite4(sj.hardness) || !finite4(params.values) || !finite4(params.switches) ||
        !finite4(params.cell0) || !finite4(params.cell1) || !finite4(params.cell2))
    {
        status[0].or (4u);
        return;
    }
    if (params.values.w <= 0.0 || ai.descriptor.x + params.values.w <= 0.0 ||
        aj.descriptor.x + params.values.w <= 0.0)
    {
        status[0].or (2u);
        return;
    }
    let roots = sqrt(float2(ai.descriptor.x, aj.descriptor.x) + float2(params.values.w));
    if (kind == 2u)
    {
        let q = ai.descriptor.y;
        let s = params.switches;
        let gate = 1.0 + 0.5 * s.x * (portable_erf((q - s.y) * s.z) + portable_erf((q + s.y) * s.z));
        let factor = si.charge.x * gate;
        result.gi.w = factor * si.charge.z * (1.0 + si.charge.w * (roots.x - s.w));
        result.cn.x = factor * si.charge.z * si.charge.w * 0.5 / roots.x;
        store(index, result);
        return;
    }
    let ui = si.hardness.x * (1.0 + si.hardness.y * (roots.x - params.switches.w));
    let uj = sj.hardness.x * (1.0 + sj.hardness.y * (roots.y - params.switches.w));
    if (ui <= 0.0 || uj <= 0.0)
    {
        status[0].or (2u);
        return;
    }
    let dcn = float2(si.hardness.x * si.hardness.y, sj.hardness.x * sj.hardness.y) * 0.5 / roots;
    let h = 0.5 * (1.0 / ui + 1.0 / uj);
    let gamma = 1.0 / h;
    let displacement = select(i == j, float3(0.0), ai.position.xyz - aj.position.xyz);
    Accumulator a = (Accumulator)0;
    var factor = 0.0;
    var central_reference_factor = 0.0;
    if (kind == 1u)
    {
        factor = si.hardness.z * si.charge.x * si.charge.x * sj.charge.x / 3.0;
        for (var image = 0u; image < params.tb3.y; image += 1u)
        {
            if (images[params.tb3.x + image].w < 0)
            {
                continue;
            }
            let v = displacement - translation(params.tb3.x + image);
            let r2 = dot(v, v);
            if (r2 <= 1.0e-24)
            {
                if (i == j)
                {
                    let tau = -TB3_SELF / (h * h);
                    let du = -TB3_SELF / (h * h * h) * float2(1.0 / (ui * ui), 1.0 / (uj * uj));
                    add_radial(a, v, tau, 0.0, du);
                }
            }
            else
            {
                let r = sqrt(r2);
                let hr = h * r;
                let exponential = exp(-TB3_STRENGTH * hr);
                let tau = TB3_RANGE * hr * (1.0 - 0.5 * TB3_STRENGTH * hr) * exponential;
                let tau_shape =
                    (1.0 - 2.0 * TB3_STRENGTH * hr + 0.5 * TB3_STRENGTH * TB3_STRENGTH * hr * hr) *
                    exponential;
                let dr_over_r = TB3_RANGE * h * tau_shape / r;
                let du = -0.5 * TB3_RANGE * r * tau_shape * float2(1.0 / (ui * ui), 1.0 / (uj * uj));
                add_radial(a, v, tau, dr_over_r, du);
            }
        }
    }
    else
    {
        if (t.w == 0u || params.values.x <= 0.0 || params.values.y <= 1.0 || params.values.z < 0.0)
        {
            status[0].or (2u);
            return;
        }
        let determinant = dot(params.cell0.xyz, cross(params.cell1.xyz, params.cell2.xyz));
        let volume = abs(determinant);
        if (!finite4(float4(volume)) || volume <= EWD_TOL)
        {
            status[0].or (2u);
            return;
        }
        let reciprocal0 = 2.0 * PI / determinant * cross(params.cell1.xyz, params.cell2.xyz);
        let reciprocal1 = 2.0 * PI / determinant * cross(params.cell2.xyz, params.cell0.xyz);
        let reciprocal2 = 2.0 * PI / determinant * cross(params.cell0.xyz, params.cell1.xyz);
        let alpha = params.values.x;
        let screening = params.values.z;
        let ws_weight = 1.0 / float(t.w);
        let gamma_derivative = 2.0 / ((ui + uj) * (ui + uj)) * float2(uj * uj, ui * ui);
        let pair_weight = select(t.x == t.y, 0.5, 1.0);
        let reference_factor = pair_weight * (si.charge.x * sj.charge.y + sj.charge.x * si.charge.y);
        factor = pair_weight * si.charge.x * sj.charge.x + reference_factor;
        if (i == j)
        {
            central_reference_factor = reference_factor;
        }
        for (var ws = 0u; ws < t.w; ws += 1u)
        {
            let rij = displacement - translation(t.z + ws);
            for (var image = 0u; image < params.ewald.y; image += 1u)
            {
                let v = rij + translation(params.ewald.x + image);
                let r2 = dot(v, v);
                if (r2 < EWD_TOL * EWD_TOL)
                {
                    continue;
                }
                let r = sqrt(r2);
                let invr = 1.0 / r;
                let sw = smooth_cutoff(r);
                let screen = exp(-screening * r) / gamma;
                let ko = 1.0 / (r + screen);
                let erf_value = portable_erf(alpha * r);
                let derf = 2.0 * alpha / SQRT_PI * exp(-alpha * alpha * r2);
                let value = sw.x * ko + (1.0 - sw.x) * invr - erf_value * invr;
                let radial = sw.y * (ko - invr) - sw.x * ko * ko * (1.0 - screening * screen) -
                             (1.0 - sw.x) * invr * invr - derf * invr + erf_value * invr * invr;
                let du = sw.x * ko * ko * screen / gamma * gamma_derivative;
                add_radial(a, v, ws_weight * value, ws_weight * radial * invr, ws_weight * du);
            }
            for (var image = 0u; image < params.ewald.w; image += 1u)
            {
                let m = float3(images[params.ewald.z + image].xyz);
                let g = m.x * reciprocal0 + m.y * reciprocal1 + m.z * reciprocal2;
                let g2 = dot(g, g);
                if (g2 < EWD_TOL)
                {
                    continue;
                }
                let phase = dot(rij, g);
                let pref = ws_weight * 4.0 * PI / volume * exp(-0.25 * g2 / (alpha * alpha)) / g2;
                let value = pref * cos(phase);
                let grad = -pref * sin(phase) * g;
                accumulate(a, 0u, float4(grad, value));
                let radial = value * (2.0 / g2 + 0.5 / (alpha * alpha));
                accumulate(a, 1u, float4(radial * g.x * g - float3(value, 0.0, 0.0), 0.0));
                accumulate(a, 2u, float4(radial * g.y * g - float3(0.0, value, 0.0), 0.0));
                accumulate(a, 3u, float4(radial * g.z * g - float3(0.0, 0.0, value), 0.0));
            }
            if (i == j)
            {
                add_radial(a, float3(0.0), ws_weight * (gamma - 2.0 * alpha / SQRT_PI), 0.0,
                           ws_weight * gamma_derivative);
            }
        }
    }
    let ge = factor * (a.sums[0] - a.corrections[0]);
    if (i != j)
    {
        result.gi = ge;
        result.gj = float4(-ge.xyz, 0.0);
    }
    else
    {
        result.gi.w = ge.w;
    }
    result.sigma0 = factor * (a.sums[1] - a.corrections[1]);
    result.sigma1 = factor * (a.sums[2] - a.corrections[2]);
    result.sigma2 = factor * (a.sums[3] - a.corrections[3]);
    result.cn = float4(factor * dcn * (a.sums[4] - a.corrections[4]).xy, 0.0, 0.0);
    if (central_reference_factor != 0.0)
    {
        // The central hardness is removed once. All image and Ewald terms stay.
        let dgamma = 2.0 / ((ui + uj) * (ui + uj)) * float2(uj * uj, ui * ui);
        result.gi.w -= central_reference_factor * gamma;
        result.cn.x -= central_reference_factor * dcn.x * dgamma.x;
        result.cn.y -= central_reference_factor * dcn.y * dgamma.y;
    }
    store(index, result);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_tb12_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    evaluate(gid.x + gid.y * grid.x * 64u, 0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_tb3_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    evaluate(gid.x + gid.y * grid.x * 64u, 1u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_tb1_onsite_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    evaluate(gid.x + gid.y * grid.x * 64u, 2u);
}
