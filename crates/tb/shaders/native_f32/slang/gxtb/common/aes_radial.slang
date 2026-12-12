float3 aes_round(float3 v)
{
    return asfloat(asuint(v) ^ uint3(params.reserved1));
}

float3 aes_delta(float3 a, float3 b, float3 low_a, float3 low_b)
{
    let hi = aes_round(a - b);
    let back = aes_round(hi - a);
    let error = aes_round(aes_round(a - aes_round(hi - back)) + aes_round(-b - back));
    return hi + aes_round(aes_round(error + low_a) - low_b);
}

struct AesRadial
{
    float sd;
    float dd;
    float sq;
    float dq;
    float qq;
};

AesRadial aes_radial(uint i, uint j, float r2)
{
    AesRadial result;
    if (params.reserved0 != 0u)
    {
        // The two rank-five channels share the same radial coefficient.
        let base = 5u * (j * (j - 1u) / 2u + i);
        result.sd = reference_distance[base];
        result.dd = reference_distance[base + 1u];
        result.sq = result.dd;
        result.dq = reference_distance[base + 2u];
        result.qq = reference_distance[base + 3u];
    }
    else
    {
        let r = sqrt(r2);
        let r3 = r * r2;
        let r5 = r3 * r2;
        let r7 = r5 * r2;
        let r9 = r7 * r2;
        let reference = reference_distance[i * params.atom_count + j];
        let f3 = damping(params.amplitudes.x, params.slopes.x, r, reference);
        let f5 = damping(params.amplitudes.y, params.slopes.y, r, reference);
        let f7 = damping(params.amplitudes.z, params.slopes.z, r, reference);
        let f9 = damping(params.amplitudes.w, params.slopes.w, r, reference);
        result.sd = params.weights0.x * f3 / r3;
        result.dd = params.weights0.y * f5 / r5;
        result.sq = params.weights0.z * f5 / r5;
        result.dq = params.weights0.w * f7 / r7;
        result.qq = params.weights1.x * f9 / (3.0 * r9);
    }
    return result;
}
