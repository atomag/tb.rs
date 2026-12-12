struct Atom
{
    float4 position;
    float4 p0;
    float4 p1;
    float4 p2;
};

struct Pair
{
    uint4 topology;
    float4 values;
};

[[vk::binding(0, 0)]] ConstantBuffer<uint4> dims;
[[vk::binding(1, 0)]] StructuredBuffer<float4> geometry;
[[vk::binding(2, 0)]] StructuredBuffer<float4> translations;
[[vk::binding(3, 0)]] RWStructuredBuffer<Atom> atoms;
[[vk::binding(4, 0)]] RWStructuredBuffer<Pair> pairs;
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> status;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> positions;

uint atoms_length()
{
    uint count, stride;
    atoms.GetDimensions(count, stride);
    return count;
}

uint geometry_length()
{
    uint count, stride;
    geometry.GetDimensions(count, stride);
    return count;
}

uint pairs_length()
{
    uint count, stride;
    pairs.GetDimensions(count, stride);
    return count;
}

uint positions_length()
{
    uint count, stride;
    positions.GetDimensions(count, stride);
    return count;
}

uint translations_length()
{
    uint count, stride;
    translations.GetDimensions(count, stride);
    return count;
}

float rounded(float value)
{
    return asfloat(asuint(value) ^ dims.w);
}

float2 add(float2 left, float2 right)
{
    let high = rounded(left.x + right.x);
    let shift = rounded(high - left.x);
    let low =
        rounded(rounded(left.x - rounded(high - shift)) + rounded(right.x - shift)) + left.y + right.y;
    let result = rounded(high + low);
    return float2(result, low - rounded(result - high));
}

float2 squared(float2 value)
{
    let high = rounded(value.x * value.x);
    return add(float2(high, 0.0), float2(fma(value.x, value.x, -high) + 2.0 * value.x * value.y, 0.0));
}

bool less(float2 left, float2 right)
{
    return left.x < right.x || (left.x == right.x && left.y < right.y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_eeqbc_image_mask_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    let nat = dims.x;
    if (index >= nat * nat)
    {
        return;
    }
    if (dims.z != 27u || translations_length() != 2u * dims.z || index >= pairs_length() ||
        nat > atoms_length() || nat > positions_length() || geometry_length() < 1u + 3u * nat)
    {
        status[0].or (1u);
        return;
    }
    let first = 1u + nat + 2u * (index / nat);
    let second = 1u + nat + 2u * (index % nat);
    if (index < nat)
    {
        atoms[index].position = float4(geometry[second].xyz, atoms[index].position.w);
        positions[index] = float4(geometry[second].xyz, 0.0);
    }
    float2 distances[27] = {};
    var best = float2(3.402823e38, 0.0);
    var nearest = 27u;
    for (var image = 0u; image < 27u; image++)
    {
        var distance = float2(0.0);
        for (var axis = 0u; axis < 3u; axis++)
        {
            let delta = add(float2(geometry[first][axis], geometry[first + 1u][axis]),
                            -float2(geometry[second][axis], geometry[second + 1u][axis]));
            let shift = float2(translations[2u * image][axis], translations[2u * image + 1u][axis]);
            distance = add(distance, squared(add(delta, -shift)));
        }
        distances[image] = distance;
        if (!less(distance, float2(1.4901161193847656e-8, 0.0)) && less(distance, best))
        {
            best = distance;
            nearest = image;
        }
    }
    if (nearest == 27u)
    {
        status[0].or (2u);
        return;
    }
    let upper = add(best, float2(0.01, 2.2351742e-10));
    var bits = 0u;
    for (var image = 0u; image < 27u; image++)
    {
        if (!less(distances[image], float2(1.4901161193847656e-8, 0.0)) && !less(upper, distances[image]))
        {
            bits |= 1u << image;
        }
    }
    pairs[index].topology = uint4(dims.y, countbits(bits), nearest, bits & ~(1u << nearest));
}
