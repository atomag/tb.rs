struct Species
{
    uint type_id;
    float alpha;
    float scale;
    uint pad;
};

struct Pair
{
    float4 first;
    float4 second;
    float4 damping;
};

float3 radial(float distance, float alpha, Pair pair)
{
    let inv = 1.0 / distance;
    let scaled = pair.first.z * inv;
    let squared = scaled * scaled;
    let cubic = pair.second.x * scaled * squared;
    let quartic = pair.second.y * squared * squared;
    let kernel = 1.0 + pair.first.y * inv + pair.first.w * squared + cubic + quartic;
    let shifted = distance + pair.first.x;
    let primary = pow(shifted, pair.second.z);
    let secondary = pair.damping.x * pow(shifted, pair.second.w);
    let p = exp(-alpha * primary);
    let q = pair.damping.y * exp(-alpha * secondary);
    let dkernel = -inv * (pair.first.y * inv + 2.0 * pair.first.w * squared + 3.0 * cubic + 4.0 * quartic);
    let dr = dkernel * (p + q) -
             kernel * alpha / shifted * (pair.second.z * primary * p + pair.second.w * secondary * q);
    return float3(kernel * (p + q), dr, -kernel * (primary * p + secondary * q));
}
