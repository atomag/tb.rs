// SI78/80: derivative of Tr(P B W B^T), with translated overlap summed in B.
// Gaussian derivatives are supplied by the device integral recurrence.
struct Params
{
    uint4 counts;
    uint4 offsets;
    float4 cell0;
    float4 cell1;
    float4 cell2;
};

struct Jet
{
    float4 g;
    float4 q;
};

struct Pair
{
    uint4 info;
    int4 image_scale;
};

struct Shell
{
    uint4 indices;
}; // owner, AO/aux offset, spherical count, reserved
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

[[vk::binding(0, 0)]] ConstantBuffer<Params> params; // nao,naux,pairs,jet stride; P offset,0,0,0
[[vk::binding(1, 0)]] StructuredBuffer<float2> density;
[[vk::binding(2, 0)]] StructuredBuffer<float> overlap;
[[vk::binding(3, 0)]] StructuredBuffer<float4> weights;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> projected;
[[vk::binding(5, 0)]] StructuredBuffer<Jet> jets;
[[vk::binding(6, 0)]] StructuredBuffer<Pair> pairs;
[[vk::binding(7, 0)]] StructuredBuffer<Shell> shells;
[[vk::binding(8, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(9, 0)]] RWStructuredBuffer<Response> output;
[[vk::binding(10, 0)]] ConstantBuffer<uint4> window;
[[vk::binding(11, 0)]] RWStructuredBuffer<Pair> window_pairs;
[[vk::binding(12, 0)]] StructuredBuffer<float4> periodic_data;
#include "common/periodic_geometry.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_acp_window_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    if (index >= window.y)
    {
        return;
    }
    let ordinal = window.x + index;
    Pair pair = (Pair)0;
    pair.info.xy = uint2(ordinal % window.z, window.z + ordinal / window.z);
    pair.info.z = 32u;
    let parts = periodic_displacement(shells[pair.info.x].indices.x, shells[pair.info.y].indices.x, 0u);
    pair.image_scale.xyz = asint(parts[0] + parts[1]);
    window_pairs[index] = pair;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_acp_project_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    if (index >= params.counts.x * params.counts.y)
    {
        return;
    }
    let row = index / params.counts.y;
    let aux = index % params.counts.y;
    var sum = 0.0;
    var error = 0.0;
    for (var col = 0u; col < params.counts.x; col += 1u)
    {
        let p = density[params.offsets.x + row * params.counts.x + col];
        let y = (p.x + p.y) * overlap[col * params.counts.y + aux] - error;
        let t = sum + y;
        error = (t - sum) - y;
        sum = t;
    }
    projected[index] = sum - error;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_acp_contract_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    if (index >= params.counts.z)
    {
        return;
    }
    let pair = pairs[index];
    if (pair.info.z == 0xffffffffu)
    {
        Response zero = (Response)0;
        output[index] = zero;
        return;
    }
    let row = shells[pair.info.x].indices;
    let col = shells[pair.info.y].indices;
    var r = asfloat(pair.image_scale.xyz);
    if ((pair.info.z & 32u) == 0u)
    {
        let image = float3(pair.image_scale.xyz);
        r = positions[col.x].xyz - positions[row.x].xyz - params.cell0.xyz * image.x -
            params.cell1.xyz * image.y - params.cell2.xyz * image.z;
    }
    Response result = (Response)0;
    var g = float3(0.0);
    var ge = float3(0.0);
    var cn = 0.0;
    var ce = 0.0;
    var basis = 0.0;
    var be = 0.0;
    for (var i = 0u; i < row.z; i += 1u)
    {
        for (var a = 0u; a < col.z; a += 1u)
        {
            let mu = row.y + i;
            let aux = col.y + a;
            let pb = projected[mu * params.counts.y + aux];
            let w = weights[aux];
            let jet = jets[index * params.counts.w + i * col.z + a];
            let gy = 2.0 * pb * w.x * jet.g.yzw - ge;
            let gt = g + gy;
            ge = (gt - g) - gy;
            g = gt;
            let by = 2.0 * pb * w.x * jet.q.y - be;
            let bt = basis + by;
            be = (bt - basis) - by;
            basis = bt;
            let cy = pb * w.y * jet.g.x - ce;
            let ct = cn + cy;
            ce = (ct - cn) - cy;
            cn = ct;
        }
    }
    g -= ge;
    basis -= be;
    cn -= ce;
    result.gi = float4(-g, 0.0);
    result.gj = float4(g, 0.0);
    result.sigma0 = float4(g.x * r, 0.0);
    result.sigma1 = float4(g.y * r, 0.0);
    result.sigma2 = float4(g.z * r, 0.0);
    result.cn = float4(0.0, cn, 0.0, 0.0);
    result.q = float4(basis, 0.0, 0.0, 0.0);
    output[index] = result;
}
