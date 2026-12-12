typedef float FloatArray6[6];
typedef float3 Float3Array6[6];
typedef float FloatArray18[18];
// Geometry-static periodic g-xTB AES producer. Each invocation owns one
// target/source atom pair and reconstructs the sd/dd/sq Ewald operator directly
// from compact Wigner-Seitz, direct-space, and reciprocal-space geometry.
// DQ/QQ follow SI116 and multipole/periodic_higher.rs with separate 80/10-Bohr
// real-space support. Packed pair layout: SD3, DD9, SQ6, DQ18, QQ36.

static const float PI = 3.14159265358979323846;
static const float SQRT_PI = 1.7724538509055160273;
static const float EPS = 1.4901161193847656e-8;
static const float ERF_P = 0.3275911;
static const float ERF_A1 = 0.254829592;
static const float ERF_A2 = -0.284496736;
static const float ERF_A3 = 1.421413741;
static const float ERF_A4 = -1.453152027;
static const float ERF_A5 = 1.061405429;

struct Params
{
    uint4 meta0;   // nat, positions offset, reference offset, response offset
    uint4 meta1;   // direct offset/count, reciprocal offset/count
    uint4 meta2;   // WS offset, image-index base, reserved, reserved
    uint4 value0;  // alpha, volume, k3, k5 as f32 bits
    uint4 value1;  // k3s, k5s, weight_sd, weight_dd as f32 bits
    uint4 value2;  // weight_sq, reserved...
    uint4 higher0; // real-space image offset/count, k7,k9
    uint4 higher1; // k7s,k9s,weight_dq,weight_qq
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> fdata;
[[vk::binding(2, 0)]] StructuredBuffer<uint> idata;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output;

float scalar_data(uint offset, uint index)
{
    let packed = fdata[offset + index / 4u];
    let lane = index & 3u;
    if (lane == 0u)
    {
        return packed.x;
    }
    if (lane == 1u)
    {
        return packed.y;
    }
    if (lane == 2u)
    {
        return packed.z;
    }
    return packed.w;
}

float portable_erf(float value)
{
    let magnitude = abs(value);
    if (magnitude == 0.0)
    {
        return 0.0;
    }
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    let polynomial = t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    return select(value < 0.0, -result, result);
}

float damping(float amplitude, float slope, float distance, float reference)
{
    return 0.5 * amplitude * (1.0 - portable_erf(-slope * (distance - reference)));
}

void add_kahan(inout FloatArray18 sum, inout FloatArray18 correction, uint index, float value)
{
    let adjusted = value - correction[index];
    let updated = sum[index] + adjusted;
    correction[index] = (updated - sum[index]) - adjusted;
    sum[index] = updated;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_aes_static_main(uint3 gid : SV_DispatchThreadID)
{
    let nat = params.meta0.x;
    let pair = gid.x;
    if (pair >= nat * nat)
    {
        return;
    }
    let target_atom = pair / nat;
    let source_atom = pair - target_atom * nat;
    let geometry_pair = source_atom * nat + target_atom;
    let range_start = geometry_pair * params.meta2.z + 1u;
    let range_end = range_start + idata[range_start - 1u];
    if (range_end <= range_start)
    {
        return;
    }
    let image_count = range_end - range_start;
    let wsw = 1.0 / float(image_count);

    let alpha = asfloat(params.value0.x);
    let volume = asfloat(params.value0.y);
    let k3 = asfloat(params.value0.z);
    let k5 = asfloat(params.value0.w);
    let k3s = asfloat(params.value1.x);
    let k5s = asfloat(params.value1.y);
    let weight_sd = asfloat(params.value1.z);
    let weight_dd = asfloat(params.value1.w);
    let weight_sq = asfloat(params.value2.x);
    let target_scale = scalar_data(params.meta0.w, target_atom);
    let source_scale = scalar_data(params.meta0.w, source_atom);
    let reference = scalar_data(params.meta0.z, pair);
    let position_source = fdata[params.meta0.y + source_atom].xyz;
    let position_target = fdata[params.meta0.y + target_atom].xyz;
    // Preserve exact central-self geometry even when floating-point image
    // arithmetic is reassociated by the backend (tblite Ewald self exclusion).
    let atom_displacement =
        select(source_atom == target_atom, float3(0.0), position_source - position_target);
    let fac = 4.0 * PI / volume;
    let alpha2 = alpha * alpha;

    float sums[18] = {};
    float corrections[18] = {};
    for (var image_record = range_start; image_record < range_end; image_record += 1u)
    {
        let image = idata[image_record];
        let rij = atom_displacement - fdata[params.meta2.x + image].xyz;
        float local[18] = {};
        local[3u] = k5 * fac / 6.0;
        local[7u] = k5 * fac / 6.0;
        local[11u] = k5 * fac / 6.0;
        local[12u] = -k5 * fac / 9.0;
        local[14u] = -k5 * fac / 9.0;
        local[17u] = -k5 * fac / 9.0;

        for (var itr = 0u; itr < params.meta1.w; itr += 1u)
        {
            let g = fdata[params.meta1.z + itr].xyz;
            let g2 = dot(g, g);
            if (g2 < EPS)
            {
                continue;
            }
            let gv = dot(rij, g);
            let expk = fac * exp(-0.25 * g2 / alpha2) / g2;
            let sink = sin(gv) * expk;
            let cosk = cos(gv) * expk;
            // Full +/-G grid: SD=-grad(B), DD=-Hess(B), SQ=Hess(B)/3.
            // Physical coefficients match coulomb::gxtb_amat_sdq_rec_3d.
            local[0u] += k3 * g.x * sink;
            local[1u] += k3 * g.y * sink;
            local[2u] += k3 * g.z * sink;
            for (var a = 0u; a < 3u; a += 1u)
            {
                for (var b = 0u; b < 3u; b += 1u)
                {
                    local[3u + a * 3u + b] += k5 * g[a] * g[b] * cosk;
                }
            }
            local[12u] -= k5 * g.x * g.x * cosk / 3.0;
            local[13u] -= k5 * 2.0 * g.x * g.y * cosk / 3.0;
            local[14u] -= k5 * g.y * g.y * cosk / 3.0;
            local[15u] -= k5 * 2.0 * g.x * g.z * cosk / 3.0;
            local[16u] -= k5 * 2.0 * g.y * g.z * cosk / 3.0;
            local[17u] -= k5 * g.z * g.z * cosk / 3.0;
        }

        for (var itr = 0u; itr < params.meta1.y; itr += 1u)
        {
            let vec = rij + fdata[params.meta1.x + itr].xyz;
            let r2 = dot(vec, vec);
            if (r2 < EPS * EPS)
            {
                continue;
            }
            let r = sqrt(r2);
            let g1 = 1.0 / r;
            let g3 = g1 * g1 * g1;
            let g5 = g3 * g1 * g1;
            let f3 = damping(k3, k3s, r, reference);
            let f5 = damping(k5, k5s, r, reference);
            let arg = r * alpha;
            let expt = exp(-(arg * arg)) / SQRT_PI;
            let erft = -portable_erf(arg) * g1;
            let e1 = g1 * g1 * (erft + 2.0 * expt * alpha);
            let e2 = g1 * g1 * (e1 + 4.0 * expt * alpha2 * alpha / 3.0);
            let sd_term = f3 * g3 + k3 * e1;
            let diag_base = f5 * g3 + k5 * e1;
            let rank_term = f5 * g5 + k5 * e2;
            local[0u] += vec.x * sd_term;
            local[1u] += vec.y * sd_term;
            local[2u] += vec.z * sd_term;
            for (var a = 0u; a < 3u; a += 1u)
            {
                for (var b = 0u; b < 3u; b += 1u)
                {
                    let delta = select(a == b, 1.0, 0.0);
                    local[3u + a * 3u + b] += delta * diag_base - 3.0 * vec[a] * vec[b] * rank_term;
                }
            }
            let trace = diag_base / 3.0;
            local[12u] += vec.x * vec.x * rank_term - trace;
            local[13u] += 2.0 * vec.x * vec.y * rank_term;
            local[14u] += vec.y * vec.y * rank_term - trace;
            local[15u] += 2.0 * vec.x * vec.z * rank_term;
            local[16u] += 2.0 * vec.y * vec.z * rank_term;
            local[17u] += vec.z * vec.z * rank_term - trace;
        }

        for (var component = 0u; component < 18u; component += 1u)
        {
            var scaled = local[component] * wsw;
            if (component < 3u)
            {
                scaled *= target_scale;
            }
            else if (component < 12u)
            {
                scaled *= target_scale * source_scale;
            }
            add_kahan(sums, corrections, component, scaled);
        }
    }

    if (target_atom == source_atom)
    {
        let alpha3 = alpha * alpha * alpha;
        let rr_dd = -2.0 * alpha3 / (3.0 * SQRT_PI);
        let rr_sq = 4.0 * alpha3 / (9.0 * SQRT_PI);
        let scale2 = target_scale * target_scale;
        sums[3u] += 2.0 * k5 * rr_dd * scale2;
        sums[7u] += 2.0 * k5 * rr_dd * scale2;
        sums[11u] += 2.0 * k5 * rr_dd * scale2;
        sums[12u] += k5 * rr_sq;
        sums[14u] += k5 * rr_sq;
        sums[17u] += k5 * rr_sq;
    }
    let surface = 4.0 * PI / (3.0 * volume);
    let surface_dd = k5 * surface * target_scale * source_scale;
    sums[3u] += surface_dd;
    sums[7u] += surface_dd;
    sums[11u] += surface_dd;

    let base = pair * 72u;
    for (var component = 0u; component < 18u; component += 1u)
    {
        var value = sums[component] - corrections[component];
        if (component < 3u)
        {
            value *= weight_sd;
        }
        else if (component < 12u)
        {
            value *= weight_dd;
        }
        else
        {
            value *= weight_sq;
        }
        output[base + component] = value;
    }
    float high[54] = {};
    float errors[54] = {};
    for (var image = 0u; image < params.higher0.y; image += 1u)
    {
        let r = atom_displacement + fdata[params.higher0.x + image].xyz;
        let r2 = dot(r, r);
        if (r2 < 1e-20)
        {
            continue;
        }
        let distance = sqrt(r2);
        if (distance >= 80.0)
        {
            continue;
        }
        var window = 1.0;
        if (distance > 70.0)
        {
            let z = (80.0 - distance) / 10.0;
            window = z * z * z * (10.0 + z * (-15.0 + 6.0 * z));
        }
        let f7 =
            window * damping(asfloat(params.higher0.z), asfloat(params.higher1.x), distance, reference);
        let f9 =
            window * damping(asfloat(params.higher0.w), asfloat(params.higher1.y), distance, reference);
        let ir = 1.0 / distance;
        let ir2 = ir * ir;
        let ir7 = ir * ir2 * ir2 * ir2;
        let ir9 = ir7 * ir2;
        let v = Float3Array6(float3(r.x, 0.0, 0.0), float3(r.y, r.x, 0.0), float3(0.0, r.y, 0.0),
                             float3(r.z, 0.0, r.x), float3(0.0, r.z, r.y), float3(0.0, 0.0, r.z));
        let u =
            FloatArray6(r.x * r.x, 2.0 * r.x * r.y, r.y * r.y, 2.0 * r.x * r.z, 2.0 * r.y * r.z, r.z * r.z);
        for (var a = 0u; a < 3u; a += 1u)
        {
            for (var b = 0u; b < 6u; b += 1u)
            {
                let index = a * 6u + b;
                let value = target_scale * asfloat(params.higher1.z) * f7 * ir7 *
                            (5.0 * r[a] * u[b] - 2.0 * r2 * v[b][a]);
                let y = value - errors[index];
                let t = high[index] + y;
                errors[index] = (t - high[index]) - y;
                high[index] = t;
            }
        }
        for (var a = 0u; a < 6u; a += 1u)
        {
            for (var b = 0u; b < 6u; b += 1u)
            {
                var trace = 0.0;
                if (a == b)
                {
                    trace = select(a == 1u || a == 3u || a == 4u, 2.0, 1.0);
                }
                let index = 18u + a * 6u + b;
                let value = asfloat(params.higher1.w) * f9 * ir9 / 3.0 *
                            (35.0 * u[a] * u[b] - 20.0 * r2 * dot(v[a], v[b]) + 3.0 * r2 * r2 * trace);
                let y = value - errors[index];
                let t = high[index] + y;
                errors[index] = (t - high[index]) - y;
                high[index] = t;
            }
        }
    }
    for (var c = 0u; c < 54u; c += 1u)
    {
        output[base + 18u + c] = high[c] - errors[c];
    }
}
