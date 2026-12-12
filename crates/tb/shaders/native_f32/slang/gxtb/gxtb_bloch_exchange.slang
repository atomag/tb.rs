// SI148b/153 restricted exchange. Complex primitive-sized matrices per k.
// Multiplication and separable DFT are shared by all four scalar-adjoint terms.
struct Params
{
    uint4 shape;
    uint4 mesh;
    float4 values;
}; // n,nk,mode,axis; nx,ny,nz,inverse; alpha,beta
[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> left;
[[vk::binding(2, 0)]] StructuredBuffer<float2> right;
[[vk::binding(3, 0)]] RWStructuredBuffer<float2> output;

float2 mul(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_bloch_algebra_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    let n = params.shape.x;
    let square = n * n;
    if (index >= square * params.shape.y)
    {
        return;
    }
    var value = float2(0.0);
    if (params.shape.z == 0u)
    {
        let base = index / square * square;
        let i = index % square / n;
        let j = index % n;
        var error = float2(0.0);
        for (var a = 0u; a < n; a += 1u)
        {
            let v = mul(left[base + i * n + a], right[base + a * n + j]) - error;
            let t = value + v;
            error = (t - value) - v;
            value = t;
        }
        value -= error;
    }
    else if (params.shape.z == 1u)
    {
        value = mul(left[index], right[index]);
    }
    else if (params.shape.z == 3u)
    {
        value = float2(dot(left[index], right[index]), 0.0);
    }
    else
    {
        value = left[index];
    }
    let scaled = params.values.x * value;
    if (params.values.y == 0.0)
    {
        output[index] = scaled;
    }
    else
    {
        output[index] = scaled + params.values.y * output[index];
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_bloch_transform_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    let square = params.shape.x * params.shape.x;
    if (index >= square * params.shape.y)
    {
        return;
    }
    let k = index / square;
    let element = index % square;
    let dims = params.mesh.xyz;
    var coordinate = uint3(k / (dims.y * dims.z), (k / dims.z) % dims.y, k % dims.z);
    let axis = params.shape.w;
    let width = dims[axis];
    let destination = coordinate[axis];
    var sum = float2(0.0);
    var error = float2(0.0);
    for (var source = 0u; source < width; source += 1u)
    {
        coordinate[axis] = source;
        let slot = (coordinate.x * dims.y + coordinate.y) * dims.z + coordinate.z;
        let residue = (destination * source) % width;
        let signed = select(2u * residue > width, int(residue) - int(width), int(residue));
        let angle = 6.283185307179586 * float(signed) / float(width);
        let sign = select(params.mesh.w != 0u, -1.0, 1.0);
        var phase = float2(cos(angle), sign * sin(angle));
        if (residue == 0u)
        {
            phase = float2(1.0, 0.0);
        }
        else if (2u * residue == width)
        {
            phase = float2(-1.0, 0.0);
        }
        let v = mul(phase, left[slot * square + element]) - error;
        let t = sum + v;
        error = (t - sum) - v;
        sum = t;
    }
    output[index] = (sum - error) * select(params.mesh.w != 0u, 1.0 / float(width), 1.0);
}
