// Periodic g-xTB TB1/TB2/TB3 static producer. One shell-pair invocation writes
// the SI Eq. 101/tblite Ewald matrix and the current-release TB3 tau matrix;
// TB1 then contracts Eq. 101 with fixed reference shell charges.

static const float PI = 3.14159265358979323846;
static const float SQRT_PI = 1.7724538509055160273;
static const float EWD_TOL = 1.4901161193847656e-8;
static const float ERF_P = 0.3275911;
static const float ERF_A1 = 0.254829592;
static const float ERF_A2 = -0.284496736;
static const float ERF_A3 = 1.421413741;
static const float ERF_A4 = -1.453152027;
static const float ERF_A5 = 1.061405429;
static const float TB3_KERNEL_STRENGTH = 1.3;
static const float TB3_SCREENING_EXPONENT = 0.2093327496;
static const float TB3_CONSTRUCTOR_RANGE = 2.3;
static const float TB3_ZERO_R2 = 1.0e-24;

struct Params
{
    uint4 meta0;  // nsh, nat, offsite float offset, second float offset
    uint4 meta1;  // positions, hardness, reference-charge, direct offsets in fdata
    uint4 meta2;  // direct count, reciprocal offset/count, WS offset in fdata
    uint4 meta3;  // pair-offset base, image-index base, shell-atom base in idata, reserved
    uint4 values; // alpha, volume, rcut, screening as f32 bits
    uint4 meta4;  // TB3 translation offset/count, tau float offset, reserved
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> fdata;
[[vk::binding(2, 0)]] StructuredBuffer<uint> idata;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> static_output;

[[vk::binding(4, 0)]] StructuredBuffer<uint> membership;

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

float smooth_cutoff(float r, float rcut)
{
    if (r < rcut - 1.0)
    {
        return 1.0;
    }
    if (r > rcut)
    {
        return 0.0;
    }
    let x = r - (rcut - 1.0);
    let x2 = x * x;
    let x3 = x2 * x;
    return -6.0 * x3 * x2 + 15.0 * x2 * x2 - 10.0 * x3 + 1.0;
}

float harmonic_hubbard(float lhs, float rhs)
{
    return max(2.0 * lhs * rhs / (lhs + rhs), 1.0e-12);
}

float direct_kernel(float3 rij, float gamma, float alpha, float rcut, float screening)
{
    var sum = 0.0;
    var correction = 0.0;
    for (var itr = 0u; itr < params.meta2.x; itr += 1u)
    {
        let vec = rij + fdata[params.meta1.w + itr].xyz;
        let r2 = dot(vec, vec);
        if (r2 < EWD_TOL * EWD_TOL)
        {
            continue;
        }
        let r = sqrt(r2);
        let fcut = smooth_cutoff(r, rcut);
        let screened_inverse = exp(-screening * r) / gamma;
        let ko = 1.0 / (r + screened_inverse);
        let value = fcut * ko + (1.0 - fcut) / r - portable_erf(alpha * r) / r;
        let adjusted = value - correction;
        let updated = sum + adjusted;
        correction = (updated - sum) - adjusted;
        sum = updated;
    }
    return sum - correction;
}

float reciprocal_kernel(float3 rij, float alpha, float volume)
{
    let fac = 4.0 * PI / volume;
    let alpha2 = alpha * alpha;
    var sum = 0.0;
    var correction = 0.0;
    for (var itr = 0u; itr < params.meta2.z; itr += 1u)
    {
        let g = fdata[params.meta2.y + itr].xyz;
        let g2 = dot(g, g);
        if (g2 < EWD_TOL)
        {
            continue;
        }
        let value = cos(dot(rij, g)) * fac * exp(-0.25 * g2 / alpha2) / g2;
        let adjusted = value - correction;
        let updated = sum + adjusted;
        correction = (updated - sum) - adjusted;
        sum = updated;
    }
    return sum - correction;
}

float tb3_tau(float3 displacement, float gamma, bool same_atom)
{
    let inverse_average = 1.0 / gamma;
    var sum = 0.0;
    var correction = 0.0;
    for (var itr = 0u; itr < params.meta4.y; itr += 1u)
    {
        if (fdata[params.meta4.x + itr].w < 0.0)
        {
            continue;
        }
        let vec = displacement + fdata[params.meta4.x + itr].xyz;
        let r2 = dot(vec, vec);
        var value = 0.0;
        if (r2 <= TB3_ZERO_R2)
        {
            if (same_atom)
            {
                value = -TB3_SCREENING_EXPONENT * gamma * gamma;
            }
        }
        else
        {
            let distance = sqrt(r2);
            let scaled_distance = inverse_average * distance;
            value = (TB3_CONSTRUCTOR_RANGE * inverse_average * distance -
                     0.5 * TB3_KERNEL_STRENGTH * TB3_CONSTRUCTOR_RANGE * inverse_average * inverse_average *
                         distance * distance) *
                    exp(-TB3_KERNEL_STRENGTH * scaled_distance);
        }
        let adjusted = value - correction;
        let updated = sum + adjusted;
        correction = (updated - sum) - adjusted;
        sum = updated;
    }
    return sum - correction;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_tb2_static_main(uint3 gid : SV_DispatchThreadID)
{
    let nsh = params.meta0.x;
    let pair = gid.x;
    if (pair >= nsh * nsh)
    {
        return;
    }
    let source_shell = pair / nsh;
    let target_shell = pair - source_shell * nsh;
    let source_atom = idata[params.meta3.z + source_shell];
    let target_atom = idata[params.meta3.z + target_shell];
    let nat = params.meta0.y;
    let atom_pair = source_atom * nat + target_atom;
    let begin = atom_pair * params.meta3.w + 1u;
    let end = begin + membership[begin - 1u];
    if (end <= begin)
    {
        return;
    }

    let alpha = asfloat(params.values.x);
    let volume = asfloat(params.values.y);
    let rcut = asfloat(params.values.z);
    let screening = asfloat(params.values.w);
    let gamma = harmonic_hubbard(scalar_data(params.meta1.y, source_shell),
                                 scalar_data(params.meta1.y, target_shell));
    let source_position = fdata[params.meta1.x + source_atom].xyz;
    let target_position = fdata[params.meta1.x + target_atom].xyz;
    let atom_displacement =
        select(source_atom == target_atom, float3(0.0), source_position - target_position);
    let image_count = end - begin;
    let wsw = 1.0 / float(image_count);
    var sum = 0.0;
    var correction = 0.0;
    for (var record = begin; record < end; record += 1u)
    {
        let image = membership[record];
        let translation = fdata[params.meta2.w + image].xyz;
        let rij = atom_displacement - translation;
        var value =
            direct_kernel(rij, gamma, alpha, rcut, screening) + reciprocal_kernel(rij, alpha, volume);
        if (source_atom == target_atom)
        {
            value += gamma - 2.0 * alpha / SQRT_PI;
        }
        let adjusted = value * wsw - correction;
        let updated = sum + adjusted;
        correction = (updated - sum) - adjusted;
        sum = updated;
    }
    static_output[params.meta0.w + source_shell * nsh + target_shell] = sum - correction;
    static_output[params.meta4.z + target_shell * nsh + source_shell] =
        tb3_tau(atom_displacement, gamma, source_atom == target_atom);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_tb1_static_main(uint3 gid : SV_DispatchThreadID)
{
    let target_shell = gid.x;
    let nsh = params.meta0.x;
    if (target_shell >= nsh)
    {
        return;
    }
    let target_atom = idata[params.meta3.z + target_shell];
    var sum = 0.0;
    var correction = 0.0;
    for (var source_shell = 0u; source_shell < nsh; source_shell += 1u)
    {
        var coupling = static_output[params.meta0.w + source_shell * nsh + target_shell];
        // Eq.86 excludes only the central onsite term; retain translated sites.
        if (idata[params.meta3.z + source_shell] == target_atom)
        {
            coupling -= harmonic_hubbard(scalar_data(params.meta1.y, source_shell),
                                         scalar_data(params.meta1.y, target_shell));
        }
        let value = coupling * scalar_data(params.meta1.z, source_shell);
        let adjusted = value - correction;
        let updated = sum + adjusted;
        correction = (updated - sum) - adjusted;
        sum = updated;
    }
    static_output[params.meta0.z + target_shell] = sum - correction;
}
