// SPDX-License-Identifier: LGPL-3.0-or-later
typedef uint UintArray6[6];
// Direct dual-basis H0, Pulay and moment-potential contraction.
// Sources: xtb/h0/resident_response.rs, h0/assembly.rs, final_derivatives.rs.
// Normal and H0-scaled integral Jets are produced on device from independent
// primitive buffers. Sources are the existing ResidentSources [hi,lo] layout;
// W includes the resident exchange overlap adjoint, and Vs its shell handoff.
// Potentials in sources default to internal xx,xy,xz,yy,yz,zz order (more.y=0).
// Set more.y=1 for explicit xx,xy,yy,xz,yz,zz. No implicit packing assumption.
// Output size 160 B: common Response plus image-local dipole adjoints for i,j.
// q = normal qeff i,j and H0 qeff i,j; cn = internal CN i,j.
// Compact pair metadata retains row/column shells, mode flags, multiplicity,
// integer image and hscale. Jet offsets are fixed-stride and derived from the pair index.
// Mode bits: 1=EHT,2=normal terms,4=Cartesian/strain,8=central onsite normal
// (one moment endpoint),16=image-local anisotropy. Anisotropy central tasks are
// the lower shell triangle; ordinary central normal tasks are the full triangle.
// Raw dE/dstrain is output when more.z=0; more.z=1 symmetrizes as the CPU H0 writer.
struct Jet
{
    float4 g;
    float4 q;
};

struct Params
{
    uint4 counts;
    uint4 offsets;
    uint4 more;
    float4 cell0;
    float4 cell1;
    float4 cell2;
    uint4 magnetic; // P alpha minus beta, scalar, dipole and quadrupole offsets
}; // pairs,shells,atoms,nao; P,W,Vs,VD; VQ,quad order,strain mode,0
struct Atom
{
    float4 position_cn;
    float4 field;
};

struct Shell
{
    uint4 indices;
    float4 parameters;
    float4 polynomial;
}; // atom,AO first,l,source shell; Hbase,dH/dCN,radius,0; sqrt,linear,quadratic,0
struct Pair
{
    uint4 info;
    int4 image_scale;
}; // row shell,col shell,mode,multiplicity bits; image xyz,hscale bits
struct Output
{
    float4 gi;
    float4 gj;
    float4 gk;
    float4 sigma0;
    float4 sigma1;
    float4 sigma2;
    float4 cn;
    float4 q;
    float4 anis_i;
    float4 anis_j;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<Shell> shells;
[[vk::binding(3, 0)]] StructuredBuffer<Pair> pairs;
[[vk::binding(4, 0)]] StructuredBuffer<float2> sources;
[[vk::binding(5, 0)]] StructuredBuffer<Jet> normal;
[[vk::binding(6, 0)]] StructuredBuffer<Jet> scaled;
[[vk::binding(7, 0)]] RWStructuredBuffer<Output> output;
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> status;

struct Column
{
    uint4 indices; // atom, angular momentum, cumulative pair count, reserved
    float4 scales;
};

[[vk::binding(9, 0)]] ConstantBuffer<uint4> window;
[[vk::binding(10, 0)]] StructuredBuffer<Column> columns;
[[vk::binding(11, 0)]] StructuredBuffer<uint> ranges;
[[vk::binding(12, 0)]] StructuredBuffer<float4> angular_scale;
[[vk::binding(13, 0)]] RWStructuredBuffer<Pair> window_pairs;
[[vk::binding(14, 0)]] StructuredBuffer<float4> periodic_data;
#include "common/periodic_geometry.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_h0_window_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    if (index >= window.y)
    {
        return;
    }
    let ordinal = window.x + index;
    var lo = 0u;
    var hi = window.z;
    while (lo < hi)
    {
        let mid = lo + (hi - lo) / 2u;
        if (columns[mid].indices.z <= ordinal)
        {
            lo = mid + 1u;
        }
        else
        {
            hi = mid;
        }
    }
    let col = lo;
    var row = ordinal;
    if (col != 0u)
    {
        row -= columns[col - 1u].indices.z;
    }
    let i = columns[col].indices;
    let j = columns[row].indices;
    Pair pair = (Pair)0;
    pair.info = uint4(row, col, 0xffffffffu, 0u);
    if (i.x == j.x)
    {
        // The normal derivative uses both directions. H1 needs one shell triangle.
        pair.info.z = 32u | 10u | select(row <= col, 16u, 0u);
    }
    else
    {
        let slot = i.x * (i.x + 1u) + 2u * j.x;
        let h0 = slot + window.w * (window.w + 1u);
        let normal_live = ranges[slot] != ranges[slot + 1u];
        let eht_live = ranges[h0] != ranges[h0 + 1u];
        if (normal_live || eht_live)
        {
            pair.info.z = 32u | 4u | select(normal_live, 18u, 0u) | select(eht_live, 1u, 0u);
            pair.info.w = asuint(2.0);
            let parts = periodic_displacement(j.x, i.x, 0u);
            pair.image_scale.xyz = asint(parts[0] + parts[1]);
            pair.image_scale.w = asint(angular_scale[j.y][i.y]);
        }
    }
    window_pairs[index] = pair;
}

uint atoms_length()
{
    uint count, stride;
    atoms.GetDimensions(count, stride);
    return count;
}

uint normal_length()
{
    uint count, stride;
    normal.GetDimensions(count, stride);
    return count;
}

uint output_length()
{
    uint count, stride;
    output.GetDimensions(count, stride);
    return count;
}

uint pairs_length()
{
    uint count, stride;
    pairs.GetDimensions(count, stride);
    return count;
}

uint scaled_length()
{
    uint count, stride;
    scaled.GetDimensions(count, stride);
    return count;
}

uint shells_length()
{
    uint count, stride;
    shells.GetDimensions(count, stride);
    return count;
}

uint sources_length()
{
    uint count, stride;
    sources.GetDimensions(count, stride);
    return count;
}

groupshared float4 gradients[64];
groupshared float4 basis_adjoints[64];
groupshared float4 cn_adjoints[64];
groupshared float4 anis_i[64];
groupshared float4 anis_j[64];

bool finite4(float4 x)
{
    return all((asuint(x) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

float value(uint index)
{
    let v = sources[index];
    return v.x + v.y;
}

bool source_range(uint offset, uint count)
{
    return offset <= sources_length() && count <= sources_length() - offset;
}

Atom atom_state(uint index)
{
    return Atom(atoms[1u + params.counts.z + 2u * index], atoms[1u + index]);
}

bool layout_valid()
{
    let n = params.counts.w;
    return n > 0u && n <= sources_length() / n && params.counts.y <= shells_length() &&
           atoms_length() > 0u && params.counts.z <= (atoms_length() - 1u) / 3u &&
           source_range(params.offsets.x, n * n) && source_range(params.offsets.y, n * n) &&
           source_range(params.offsets.z, params.counts.y) &&
           source_range(params.offsets.w, 3u * params.counts.z) &&
           source_range(params.more.x, 6u * params.counts.z) && params.more.y <= 1u &&
           params.more.z <= 1u && params.more.w > 0u &&
           (params.magnetic.x == 0u ||
            (source_range(params.magnetic.x, n * n) &&
             source_range(params.magnetic.y, params.counts.y) &&
             source_range(params.magnetic.z, 3u * params.counts.z) &&
             source_range(params.magnetic.w, 6u * params.counts.z)));
}

bool shell_valid(Shell s)
{
    return s.indices.x < params.counts.z && s.indices.z <= 3u && s.indices.w < params.counts.y &&
           s.indices.y <= params.counts.w && 2u * s.indices.z + 1u <= params.counts.w - s.indices.y &&
           finite4(s.parameters) && finite4(s.polynomial);
}

float moment_weight(uint atom, uint component, bool quadrupole, float p, float magnet)
{
    if (!quadrupole)
    {
        let slot = 3u * atom + component;
        // The static H1 field couples to the total density only.
        var weight = -0.5 * p * (value(params.offsets.w + slot) + atom_state(atom).field[component]);
        if (params.magnetic.x != 0u)
        {
            weight -= 0.5 * magnet * value(params.magnetic.z + slot);
        }
        return weight;
    }
    var c = component;
    if (params.more.y == 0u)
    {
        c = UintArray6(0u, 1u, 3u, 2u, 4u, 5u)[component];
    }
    let slot = 6u * atom + c;
    var weight = -0.5 * p * value(params.more.x + slot);
    if (params.magnetic.x != 0u)
    {
        weight -= 0.5 * magnet * value(params.magnetic.w + slot);
    }
    return weight;
}

float2 polynomial(Shell s, float r, float rad)
{
    let root = sqrt(r / rad);
    let p = s.polynomial.xyz;
    return float2(1.0 + p.x * root + p.y * r / rad + p.z * r * r / rad,
                  p.x * 0.5 / (rad * root) + p.y / rad + 2.0 * p.z * r / rad);
}

void add_jet(inout Jet sum, Jet v, float coefficient)
{
    sum.g += coefficient * v.g;
    sum.q += coefficient * v.q;
}

void store(uint index, Output o)
{
    if (!finite4(o.gi) || !finite4(o.gj) || !finite4(o.sigma0) || !finite4(o.sigma1) ||
        !finite4(o.sigma2) || !finite4(o.cn) || !finite4(o.q) || !finite4(o.anis_i) || !finite4(o.anis_j))
    {
        status[0].or (8u);
        Output zero = (Output)0;
        output[index] = zero;
        return;
    }
    output[index] = o;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_h0_contract_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                    uint lane : SV_GroupIndex)
{
    let index = group.x + group.y * grid.x;
    if (index >= params.counts.x)
    {
        return;
    }
    if (index >= pairs_length() || index >= output_length() || !layout_valid())
    {
        status[0].or (1u);
        return;
    }
    let pair = pairs[index];
    if (pair.info.z == 0xffffffffu)
    {
        if (lane == 0u)
        {
            Output zero = (Output)0;
            output[index] = zero;
        }
        return;
    }
    if (pair.info.x >= params.counts.y || pair.info.y >= params.counts.y)
    {
        status[0].or (1u);
        return;
    }
    let sj = shells[pair.info.x];
    let si = shells[pair.info.y];
    if (!shell_valid(si) || !shell_valid(sj))
    {
        status[0].or (1u);
        return;
    }
    let i = si.indices.x;
    let j = sj.indices.x;
    let ni = 2u * si.indices.z + 1u;
    let nj = 2u * sj.indices.z + 1u;
    let count = ni * nj;
    if (index > 0xffffffffu / params.more.w || index > 0xffffffffu / (19u * params.more.w))
    {
        status[0].or (1u);
        return;
    }
    let normal_base = index * 19u * params.more.w;
    let scaled_base = index * params.more.w;
    if (normal_base > normal_length() || 19u * count > normal_length() - normal_base ||
        scaled_base > scaled_length() || count > scaled_length() - scaled_base)
    {
        status[0].or (1u);
        return;
    }
    var r = asfloat(pair.image_scale.xyz);
    if ((pair.info.z & 32u) == 0u)
    {
        let image = float3(pair.image_scale.xyz);
        r = atom_state(i).position_cn.xyz - atom_state(j).position_cn.xyz - params.cell0.xyz * image.x -
            params.cell1.xyz * image.y - params.cell2.xyz * image.z;
    }
    let distance = length(r);
    let central = distance < 1.0e-12;
    let m = asfloat(pair.info.w);
    let hscale0 = asfloat(pair.image_scale.w);
    let flags = pair.info.z;
    let normal_weight = select((flags & 8u) != 0u, 2.0, m);
    var ge = float4(0.0);
    var ba = float4(0.0);
    var ca = float4(0.0);
    var adi = float4(0.0);
    var adj = float4(0.0);
    if (lane < count)
    {
        let row = sj.indices.y + lane / ni;
        let col = si.indices.y + lane % ni;
        let matrix_value = row * params.counts.w + col;
        let p = value(params.offsets.x + matrix_value);
        let w = value(params.offsets.y + matrix_value);
        let vs = value(params.offsets.z + si.indices.w) + value(params.offsets.z + sj.indices.w);
        if (!finite4(float4(p, w, vs, distance)) || !finite4(float4(m, hscale0, 0.0, 0.0)) ||
            !finite4(atom_state(i).position_cn) || !finite4(atom_state(j).position_cn) ||
            !finite4(atom_state(i).field) || !finite4(atom_state(j).field))
        {
            status[0].or (4u);
        }
        if ((flags & 1u) != 0u && !central)
        {
            let rad = max(si.parameters.z + sj.parameters.z, 1e-12);
            let pi = polynomial(si, distance, rad);
            let pj = polynomial(sj, distance, rad);
            let hi = si.parameters.x + si.parameters.y * atom_state(i).position_cn.w;
            let hj = sj.parameters.x + sj.parameters.y * atom_state(j).position_cn.w;
            let hscale = hscale0 * pi.x * pj.x;
            let h = 0.5 * (hi + hj) * hscale;
            let dh = 0.5 * (hi + hj) * hscale0 * (pi.y * pj.x + pi.x * pj.y);
            let s = scaled[scaled_base + lane];
            ge += m * p * float4(h * s.g.yzw + s.g.x * dh * r / distance, h * s.g.x);
            ba += float4(0.0, 0.0, m * p * h * s.q.xy);
            ca += float4(0.5 * m * p * s.g.x * hscale * float2(si.parameters.y, sj.parameters.y), 0.0, 0.0);
        }
        if ((flags & 2u) != 0u)
        {
            let base = normal_base + 19u * lane;
            Jet contraction = (Jet)0;
            var magnet = 0.0;
            var overlap = -0.5 * p * vs - w;
            if (params.magnetic.x != 0u)
            {
                magnet = value(params.magnetic.x + matrix_value);
                let vm = value(params.magnetic.y + si.indices.w) + value(params.magnetic.y + sj.indices.w);
                overlap -= 0.5 * magnet * vm;
            }
            add_jet(contraction, normal[base], overlap);
            for (var c = 0u; c < 3u; c += 1u)
            {
                add_jet(contraction, normal[base + 1u + c], moment_weight(i, c, false, p, magnet));
                if ((flags & 8u) == 0u)
                {
                    add_jet(contraction, normal[base + 10u + c], moment_weight(j, c, false, p, magnet));
                }
            }
            for (var c = 0u; c < 6u; c += 1u)
            {
                add_jet(contraction, normal[base + 4u + c], moment_weight(i, c, true, p, magnet));
                if ((flags & 8u) == 0u)
                {
                    add_jet(contraction, normal[base + 13u + c], moment_weight(j, c, true, p, magnet));
                }
            }
            ge += m * float4(contraction.g.yzw, contraction.g.x);
            ba += float4(normal_weight * contraction.q.xy, 0.0, 0.0);
        }
        if ((flags & 16u) != 0u)
        {
            let base = normal_base + 19u * lane;
            if (!central)
            {
                // Translated self images write one AO block in the forward H1.
                var weight = p;
                if (i != j)
                {
                    weight += value(params.offsets.x + col * params.counts.w + row);
                }
                let factor = -0.5 * weight;
                for (var c = 0u; c < 3u; c += 1u)
                {
                    adi[c] = factor * normal[base + 1u + c].g.x;
                    adj[c] = factor * normal[base + 10u + c].g.x;
                }
            }
            else
            {
                let factor = -p * select(pair.info.x != pair.info.y, 2.0, 1.0);
                for (var c = 0u; c < 3u; c += 1u)
                {
                    adi[c] = factor * normal[base + 1u + c].g.x;
                }
            }
        }
    }
    gradients[lane] = ge;
    basis_adjoints[lane] = ba;
    cn_adjoints[lane] = ca;
    anis_i[lane] = adi;
    anis_j[lane] = adj;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            gradients[lane] += gradients[lane + stride];
            basis_adjoints[lane] += basis_adjoints[lane + stride];
            cn_adjoints[lane] += cn_adjoints[lane + stride];
            anis_i[lane] += anis_i[lane + stride];
            anis_j[lane] += anis_j[lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        Output o = (Output)0;
        let g = gradients[0].xyz;
        o.gi.w = gradients[0].w;
        if ((flags & 4u) != 0u)
        {
            if (i != j)
            {
                o.gi = gradients[0];
                o.gj = float4(-g, 0.0);
            }
            var sigma0 = g.x * r;
            var sigma1 = g.y * r;
            var sigma2 = g.z * r;
            if (params.more.z == 1u)
            {
                sigma0 = 0.5 * (sigma0 + r.x * g);
                sigma1 = 0.5 * (sigma1 + r.y * g);
                sigma2 = 0.5 * (sigma2 + r.z * g);
            }
            o.sigma0 = float4(sigma0, 0.0);
            o.sigma1 = float4(sigma1, 0.0);
            o.sigma2 = float4(sigma2, 0.0);
        }
        o.q = basis_adjoints[0];
        o.cn = cn_adjoints[0];
        o.anis_i = anis_i[0];
        o.anis_j = anis_j[0];
        store(index, o);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_h0_onsite_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let shell = gid.x + gid.y * grid.x * 64u;
    if (shell >= params.counts.y)
    {
        return;
    }
    if (!layout_valid() || shell >= output_length())
    {
        status[0].or (1u);
        return;
    }
    let s = shells[shell];
    if (!shell_valid(s))
    {
        status[0].or (1u);
        return;
    }
    var sum = 0.0;
    for (var c = 0u; c < 2u * s.indices.z + 1u; c += 1u)
    {
        let ao = s.indices.y + c;
        sum += value(params.offsets.x + ao * params.counts.w + ao);
    }
    Output o = (Output)0;
    o.gi.w = sum * (s.parameters.x + s.parameters.y * atom_state(s.indices.x).position_cn.w);
    o.cn.x = sum * s.parameters.y;
    store(shell, o);
}
