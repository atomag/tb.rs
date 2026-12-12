// SPDX-License-Identifier: LGPL-3.0-or-later
// Direct analytical geometry response. Atomic positions/descriptors/adjoints are
// device inputs; tasks contain only topology, integer images and model constants.
// Sources: repulsion/gxtb.rs::{repulsion_pair_kernel_derivatives,
// coordination_dependent_alpha_derivative}; xtb/h0/resident_anisotropy_response.rs;
// the erf counting-function chain rule used by the maintained CN owners.
// One invocation owns one record. A subsequent incidence reduction sums records.
// No floating-point atomics, readback, explicit Jacobian or CPU Term[] is needed.
// ABI: Params=64 B, Atom=64 B, Task=112 B, Response=128 B, all column-major cell.
struct Params
{
    uint4 counts; // task count, atom count, CN adjoint channel, anisotropy strain mode
    float4 cell0;
    float4 cell1;
    float4 cell2;
};

struct Atom
{
    float4 position;
    float4 descriptor;   // repulsion: CN, q, alpha0, kCN
    float4 coefficients; // repulsion: Zeff0, kq, kq2, reserved
    float4 adjoint;      // CN: four scalar channels; anisotropy: image-local dipole adjoint
};

struct Task
{
    uint4 atoms; // i, j, k (unused for pairs), arity=2
    int4 image_j;
    int4 image_k;
    float4 p0;
    float4 p1;
    float4 p2;
    float4 p3;
};

struct Response
{
    float4 gi; // gradient on i; w is the fixed-adjoint/variational pair energy
    float4 gj;
    float4 gk;
    float4 sigma0;
    float4 sigma1;
    float4 sigma2; // raw dE/dstrain, rows
    float4 cn;     // endpoint CN adjoints i,j,k
    float4 q;      // endpoint charge adjoints i,j,k (route only for external charges)
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<Task> tasks;
[[vk::binding(3, 0)]] RWStructuredBuffer<Response> output;
[[vk::binding(4, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint atoms_length()
{
    uint count, stride;
    atoms.GetDimensions(count, stride);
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

bool finite4(float4 x)
{
    return all((asuint(x) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

bool atom_finite(Atom a)
{
    return finite4(a.position) && finite4(a.descriptor) && finite4(a.coefficients) && finite4(a.adjoint);
}

float portable_erf(float x)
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

float3 displacement(Task t, Atom ai, Atom aj)
{
    let image = float3(t.image_j.xyz);
    return ai.position.xyz - aj.position.xyz - params.cell0.xyz * image.x - params.cell1.xyz * image.y -
           params.cell2.xyz * image.z;
}

Response pair_result(float3 g, float3 r, bool same, float energy, bool strain)
{
    Response v = (Response)0;
    if (!same)
    {
        v.gi = float4(g, energy);
        v.gj = float4(-g, 0.0);
    }
    else
    {
        v.gi.w = energy;
    }
    if (strain)
    {
        v.sigma0 = float4(g.x * r, 0.0);
        v.sigma1 = float4(g.y * r, 0.0);
        v.sigma2 = float4(g.z * r, 0.0);
    }
    return v;
}

void store_result(uint index, Response v)
{
    if (!(finite4(v.gi) && finite4(v.gj) && finite4(v.gk) && finite4(v.sigma0) && finite4(v.sigma1) &&
          finite4(v.sigma2) && finite4(v.cn) && finite4(v.q)))
    {
        status[0].or (8u);
        return; // destination was cleared before evaluation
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
    Response zero = (Response)0;
    output[index] = zero;
    let task_index = select(kind == 1u, index, params.counts.z + index);
    if (task_index < index || task_index >= tasks_length() || params.counts.y > atoms_length())
    {
        status[0].or (1u);
        return;
    }
    let t = tasks[task_index];
    if (t.atoms.x >= params.counts.y || t.atoms.y >= params.counts.y || t.atoms.w != 2u)
    {
        status[0].or (1u);
        return;
    }
    let ai = atoms[t.atoms.x];
    let aj = atoms[t.atoms.y];
    if (!(atom_finite(ai) && atom_finite(aj) && finite4(t.p0) && finite4(t.p1) && finite4(t.p2) &&
          finite4(t.p3) && finite4(params.cell0) && finite4(params.cell1) && finite4(params.cell2)))
    {
        status[0].or (4u);
        return;
    }
    let r = displacement(t, ai, aj);
    let r2 = dot(r, r);
    if (!finite4(float4(r, r2)) || t.p3.x <= 0.0)
    {
        status[0].or (2u);
        return;
    }
    if (r2 > t.p3.x * t.p3.x)
    {
        return;
    }
    // Match the repulsion owner's zero-image exclusion separately from CN/AES.
    let minimum_r2 = select(kind == 0u, 1.0e-12, 1.0e-24);
    if (r2 < minimum_r2)
    {
        return;
    }
    let distance = sqrt(r2);
    let same = t.atoms.x == t.atoms.y;
    if (kind == 0u)
    {
        // p0 = offset,k1,scale,k2; p1 = k3,k4,power1,power2;
        // p2 = secondary alpha scale,secondary weight,0,0; p3.x = cutoff.
        if (ai.descriptor.x < 0.0 || aj.descriptor.x < 0.0 || distance + t.p0.x <= 0.0)
        {
            status[0].or (2u);
            return;
        }
        let root_i = sqrt(ai.descriptor.x + 1.0e-12);
        let root_j = sqrt(aj.descriptor.x + 1.0e-12);
        let alpha_i = ai.descriptor.z * (1.0 + ai.descriptor.w * (root_i - 1.0e-6));
        let alpha_j = aj.descriptor.z * (1.0 + aj.descriptor.w * (root_j - 1.0e-6));
        let denominator = alpha_i + alpha_j;
        if (denominator <= 0.0)
        {
            status[0].or (2u);
            return;
        }
        let alpha = alpha_i * alpha_j / denominator;
        let ri = 1.0 / distance;
        let sr = t.p0.z * ri;
        let sr2 = sr * sr;
        let sr3 = sr2 * sr;
        let sr4 = sr2 * sr2;
        let inv = 1.0 + t.p0.y * ri + t.p0.w * sr2 + t.p1.x * sr3 + t.p1.y * sr4;
        let dinv = -ri * (t.p0.y * ri + 2.0 * t.p0.w * sr2 + 3.0 * t.p1.x * sr3 + 4.0 * t.p1.y * sr4);
        let shifted = distance + t.p0.x;
        let p = pow(shifted, t.p1.z);
        let s = pow(shifted, t.p1.w);
        let e1 = exp(-alpha * p);
        let e2 = exp(-alpha * t.p2.x * s);
        let damp = e1 + t.p2.y * e2;
        let dr = -alpha / shifted * (t.p1.z * p * e1 + t.p2.y * t.p2.x * t.p1.w * s * e2);
        let da = -inv * (p * e1 + t.p2.y * t.p2.x * s * e2);
        let qi = ai.descriptor.y;
        let qj = aj.descriptor.y;
        let zi = ai.coefficients.x * (1.0 - ai.coefficients.y * qi + ai.coefficients.z * qi * qi);
        let zj = aj.coefficients.x * (1.0 - aj.coefficients.y * qj + aj.coefficients.z * qj * qj);
        // Mode 0 differentiates the released-binary double-diagonal audit.
        // Mode 1 is the production unordered periodic-pair energy.
        if (params.counts.w > 1u)
        {
            status[0].or (2u);
            return;
        }
        let weight = select(same && params.counts.w == 1u, 0.5, 1.0);
        let factor = weight * zi * zj;
        var result =
            pair_result(factor * (dinv * damp + inv * dr) * ri * r, r, same, factor * inv * damp, true);
        let adj_alpha = factor * da / (denominator * denominator);
        result.cn = float4(adj_alpha * alpha_j * alpha_j * ai.descriptor.z * ai.descriptor.w * 0.5 / root_i,
                           adj_alpha * alpha_i * alpha_i * aj.descriptor.z * aj.descriptor.w * 0.5 / root_j,
                           0.0, 0.0);
        result.q = float4(weight * zj * inv * damp * ai.coefficients.x *
                              (-ai.coefficients.y + 2.0 * ai.coefficients.z * qi),
                          weight * zi * inv * damp * aj.coefficients.x *
                              (-aj.coefficients.y + 2.0 * aj.coefficients.z * qj),
                          0.0, 0.0);
        store_result(index, result);
    }
    else if (kind == 1u)
    {
        // Each task represents CN_i += wi*f(r), CN_j += wj*f(r).
        // p0 = reference radius, signed steepness, wi,wj. Weights include
        // chemical EN factors and directed/self-image multiplicity at the caller.
        if (t.p0.x <= 0.0 || params.counts.z >= 4u)
        {
            status[0].or (2u);
            return;
        }
        let argument = -t.p0.y * (distance / t.p0.x - 1.0);
        let count = 0.5 * (1.0 + portable_erf(argument));
        let radial = -t.p0.y / (t.p0.x * 1.772453850905516) * exp(-argument * argument);
        let adj = t.p0.z * ai.adjoint[params.counts.z] + t.p0.w * aj.adjoint[params.counts.z];
        store_result(index, pair_result(adj * radial / distance * r, r, same, adj * count, true));
    }
    else
    {
        // p0 = anisotropy scale, reference distance, steepness, reserved.
        // The established post-H0 convention omits strain (mode=0).
        // mode=1 exposes the independent energy-derived affine-strain response.
        if (same)
        {
            return;
        }
        if (params.counts.w > 1u)
        {
            status[0].or (2u);
            return;
        }
        let argument = t.p0.z * (distance - t.p0.y);
        let count = 0.5 * (1.0 + portable_erf(-argument));
        let radial = -t.p0.z / 1.772453850905516 * exp(-argument * argument);
        let adj = aj.adjoint.xyz - ai.adjoint.xyz;
        let ar = dot(adj, r);
        let g = t.p0.x * (count * adj + radial * ar / distance * r);
        store_result(index, pair_result(g, r, false, t.p0.x * ar * count, params.counts.w == 1u));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_repulsion_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    evaluate(gid.x + gid.y * grid.x * 64u, 0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_cn_reverse_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    evaluate(gid.x + gid.y * grid.x * 64u, 1u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_h0_anisotropy_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    evaluate(gid.x + gid.y * grid.x * 64u, 2u);
}
