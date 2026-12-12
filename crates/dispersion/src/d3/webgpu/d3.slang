// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common.slang"

// Each atom owns one row of the ATM adjacency mask.
// The two arrays hold the 64 positions and properties for the current tile.
groupshared float4 tile[64];
groupshared float tile_aux[64];

// One lane per atom i, 64 atoms per workgroup; j positions stream through 64-atom tiles.
// Computes CN, Gaussian reference weights, the ATM adjacency row of i and the species
// projections of i. Invalid coordinates or a close pair set the explicit device error.
[shader("compute")]
[numthreads(64, 1, 1)]
void coordination_weights(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    let n = cfg.dims.x;
    let words = (n + 31u) / 32u;
    let i = gid.x * 64u + lane;
    let live = i < n;
    let ii = min(i, n - 1u);
    let pi = pos[ii].xyz;
    let rci = atoms[ii].radial.x;
    var cn = 0.0;
    var error = select(valid_position(pi), 0.0, 1.0);
    for (var base = 0u; base < n; base += 64u)
    {
        let jl = base + lane;
        if (jl < n)
        {
            let pj = pos[jl].xyz;
            tile[lane] = float4(pj, select(valid_position(pj), atoms[jl].radial.x, -1.0));
        }
        GroupMemoryBarrierWithGroupSync();
        let count = min(64u, n - base);
        var lo = 0u;
        var hi = 0u;
        for (var t = 0u; t < count; t++)
        {
            let other = tile[t];
            if (other.w < 0.0)
            {
                error = 1.0;
                continue;
            }
            if (base + t == i)
            {
                continue;
            }
            let v = pi - other.xyz;
            let rr = dot(v, v);
            // Explicit GPU numerical-domain error, never silently omit a close pair.
            if (rr < 1e-4)
            {
                error = 1.0;
                continue;
            }
            if (rr <= cfg.cutoffs.x)
            {
                cn += sigmoid(16.0 * ((rci + other.w) * inverse_sqrt(rr) - 1.0)).x;
            }
            if (rr <= cfg.cutoffs.z)
            {
                if (t < 32u)
                {
                    lo |= 1u << t;
                }
                else
                {
                    hi |= 1u << (t - 32u);
                }
            }
        }
        if (live)
        {
            let w0 = base / 32u;
            link[i * words + w0] = lo;
            if (w0 + 1u < words)
            {
                link[i * words + w0 + 1u] = hi;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (!live)
    {
        return;
    }
    float w[7] = {};
    float dw[7] = {};
    let nref = atoms[i].info.y;
    if (error == 0.0)
    {
        float logs[7] = {};
        var largest = -1e30;
        for (var r = 0u; r < nref; r++)
        {
            let delta = cn - ref_cn(i, r);
            logs[r] = -4.0 * delta * delta;
            largest = max(largest, logs[r]);
        }
        // Explicitly reject the extreme double-precision-underflow regime.
        if (largest < -700.0)
        {
            error = 1.0;
        }
        else
        {
            var norm = 0.0;
            var mean_cn = 0.0;
            for (var r = 0u; r < nref; r++)
            {
                logs[r] = exp(logs[r] - largest);
                norm += logs[r];
                mean_cn += logs[r] * ref_cn(i, r);
            }
            mean_cn /= norm;
            for (var r = 0u; r < nref; r++)
            {
                w[r] = logs[r] / norm;
                dw[r] = 8.0 * w[r] * (ref_cn(i, r) - mean_cn);
            }
        }
    }
    for (var r = 0u; r < 7u; r++)
    {
        weights[16u * i + r] = w[r];
        weights[16u * i + 7u + r] = dw[r];
    }
    weights[16u * i + 14u] = cn;
    weights[16u * i + 15u] = error;
    // Species projections: one multiply-add per reference pair, zero where weights are invalid.
    let ns = cfg.dims.y;
    let si = atoms[i].info.x;
    for (var s = 0u; s < ns; s++)
    {
        let block = si * ns + s;
        let start = ns * ns + 49u * block;
        var ylo = float4(0.0);
        var yhi = float4(0.0);
        for (var a = 0u; a < nref; a++)
        {
            let o = start + 7u * a;
            ylo += w[a] * float4(tables[o], tables[o + 1u], tables[o + 2u], tables[o + 3u]);
            yhi += w[a] * float4(tables[o + 4u], tables[o + 5u], tables[o + 6u], 0.0);
        }
        yhi.w = (4.0 / 3.0) * tables[block];
        let p = proj_base(i, s);
        partial[p] = ylo;
        partial[p + 1u] = yhi;
    }
}

// Two-body energy, gradient and owner dE/dCN for pairs inside the two-body cutoff.
// C6_ij = Y_j^{s_i} . w_i and dC6_ij/dCN_i = Y_j^{s_i} . dw_i with w_i, dw_i in registers.
[shader("compute")]
[numthreads(64, 1, 1)]
void two_body(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    let n = cfg.dims.x;
    let ns = cfg.dims.y;
    let i = gid.x * 64u + lane;
    let live = i < n;
    let ii = min(i, n - 1u);
    let pi = pos[ii].xyz;
    let si = atoms[ii].info.x;
    let r4i = 3.0 * atoms[ii].radial.y;
    let w = load_ref8(ii, 0u);
    let dw = load_ref8(ii, 7u);
    var bj = 0.0;
    var grad = float3(0.0);
    var dedcn = 0.0;
    for (var base = 0u; base < n; base += 64u)
    {
        let jl = base + lane;
        if (jl < n)
        {
            tile[lane] = float4(pos[jl].xyz, asfloat(atoms[jl].info.x));
            tile_aux[lane] = atoms[jl].radial.y;
        }
        GroupMemoryBarrierWithGroupSync();
        let count = min(64u, n - base);
        for (var t = 0u; t < count; t++)
        {
            let j = base + t;
            let other = tile[t];
            let v = other.xyz - pi;
            let x = dot(v, v);
            if (!live || j == i || x < 1e-4 || x > cfg.cutoffs.y)
            {
                continue;
            }
            let p = proj_base(j, si);
            let ylo = partial[p];
            let yhi = partial[p + 1u];
            let c6 = dot8(ylo, yhi, w);
            if (c6 <= 0.0)
            {
                continue;
            }
            let block = si * ns + asuint(other.w);
            let damp = pair_damping(i, j, x, r4i * tile_aux[t], tables[block], c6);
            bj -= 0.5 * c6 * damp.x;
            grad += c6 * damp.y * v;
            dedcn += dot8(ylo, yhi, dw) * damp.z;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (live)
    {
        partial[2u * i] = float4(bj, bj, 0.0, 0.0);
        partial[2u * i + 1u] = float4(grad, dedcn);
    }
}

// ATM for owner i (one workgroup). Lanes take every 64th set bit j of the adjacency row of i,
// hoist all ij quantities, then visit only k > j with k in N(i) & N(j) by AND-ing mask rows.
[shader("compute")]
[numthreads(64, 1, 1)]
void bj_atm(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (cfg.scales.z == 0.0)
    {
        return;
    }
    let i = gid.x;
    let n = cfg.dims.x;
    let words = (n + 31u) / 32u;
    let row = i * words;
    let pi = pos[i].xyz;
    let si = atoms[i].info.x;
    let w = load_ref8(i, 0u);
    let dw = load_ref8(i, 7u);
    let s9 = cfg.scales.z;
    var energy = 0.0;
    var dedcn = 0.0;
    var grad = float3(0.0);
    // Lane l owns set bits l, l + 64, ... of row i. Locating the next owned bit is a short
    // divergent scan; the triangle loops then run with all lanes busy on distinct j.

    var wj = 0u;
    var before = 0u;
    for (uint goal = lane;; goal += 64u)
    {
        var word = 0u;
        while (true)
        {
            if (wj >= words)
            {
                break;
            }
            word = link[row + wj];
            let pc = countbits(word);
            if (goal < before + pc)
            {
                break;
            }
            before += pc;
            wj++;
        }
        if (wj >= words)
        {
            break;
        }
        for (var t = before; t < goal; t++)
        {
            word &= word - 1u;
        }
        let j = 32u * wj + uint(firstbitlow(word));
        let pj = pos[j].xyz;
        let sj = atoms[j].info.x;
        let pij = proj_base(j, si);
        let yij_lo = partial[pij];
        let yij_hi = partial[pij + 1u];
        let c6ij = dot8(yij_lo, yij_hi, w);
        if (c6ij <= 0.0)
        {
            continue;
        }
        let rsij = inverse_sqrt(c6ij);
        let s9s = s9 * (c6ij * rsij);
        let s9d = 0.5 * s9 * dot8(yij_lo, yij_hi, dw) * rsij;
        let vij = pj - pi;
        let x = dot(vij, vij);
        let irij = inverse_sqrt(x);
        let r0ij = yij_hi.w;
        let wj8 = load_ref8(j, 0u);
        let rowj = j * words;
        var cx = 0.0;
        let first = (j + 1u) / 32u;
        for (var wk = first; wk < words; wk++)
        {
            var bits = link[row + wk] & link[rowj + wk];
            if (wk == first)
            {
                bits &= ~((1u << ((j + 1u) & 31u)) - 1u);
            }
            while (true)
            {
                if (bits == 0u)
                {
                    break;
                }
                let k = 32u * wk + uint(firstbitlow(bits));
                bits &= bits - 1u;
                let pk = pos[k].xyz;
                let vik = pk - pi;
                let y = dot(vik, vik);
                let vjk = pk - pj;
                let z = dot(vjk, vjk);
                let irik = inverse_sqrt(y);
                let pik = proj_base(k, si);
                let yik_lo = partial[pik];
                let yik_hi = partial[pik + 1u];
                let pjk = proj_base(k, sj);
                let yjk_lo = partial[pjk];
                let yjk_hi = partial[pjk + 1u];
                let c6ik = dot8(yik_lo, yik_hi, w);
                let rsik = inverse_sqrt(max(c6ik, 1e-30));
                let c6jk = dot8(yjk_lo, yjk_hi, wj8);
                let term = atm_triangle(x, y, z, irij, irik, inverse_sqrt(z), r0ij * yik_hi.w * yjk_hi.w, s9s, s9d,
                                        c6ik * rsik, dot8(yik_lo, yik_hi, dw) * rsik, sqrt(max(c6jk, 0.0)));
                energy += term.energy;
                dedcn += term.dedcn;
                cx += term.wlx;
                grad -= (2.0 * term.wly * irik) * (vik * irik);
            }
        }
        grad -= (2.0 * cx * irij) * (vij * irij);
    }
    red0[lane] = float4(energy / 3.0, 0.0, energy / 3.0, 0.0);
    red1[lane] = float4(grad, dedcn);
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            red0[lane] += red0[lane + stride];
            red1[lane] += red1[lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        partial[2u * i] += red0[0];
        partial[2u * i + 1u] += red1[0];
    }
}

// CN chain rule over pairs inside the CN cutoff with nonzero dE/dCN_i + dE/dCN_j.
[shader("compute")]
[numthreads(64, 1, 1)]
void cn_gradient(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    let n = cfg.dims.x;
    let i = gid.x * 64u + lane;
    let live = i < n;
    let ii = min(i, n - 1u);
    let pi = pos[ii].xyz;
    let rci = atoms[ii].radial.x;
    let ok_i = live && weights[16u * ii + 15u] == 0.0;
    let di = select(ok_i, partial[2u * ii + 1u].w, 0.0);
    var grad = float3(0.0);
    for (var base = 0u; base < n; base += 64u)
    {
        let jl = base + lane;
        if (jl < n)
        {
            let ok_j = weights[16u * jl + 15u] == 0.0;
            tile[lane] = float4(pos[jl].xyz, select(ok_j, partial[2u * jl + 1u].w, 0.0));
            tile_aux[lane] = select(ok_j, atoms[jl].radial.x, -1.0);
        }
        GroupMemoryBarrierWithGroupSync();
        let count = min(64u, n - base);
        for (var t = 0u; t < count; t++)
        {
            let other = tile[t];
            let dsum = di + other.w;
            if (!ok_i || tile_aux[t] < 0.0 || base + t == i || dsum == 0.0)
            {
                continue;
            }
            let v = pi - other.xyz;
            let rr = dot(v, v);
            if (rr < 1e-4 || rr > cfg.cutoffs.x)
            {
                continue;
            }
            let ir = inverse_sqrt(rr);
            let rc = rci + tile_aux[t];
            let radial = -16.0 * rc * ir * ir * ir * sigmoid(16.0 * (rc * ir - 1.0)).y;
            grad += (radial * dsum) * v;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (live)
    {
        output[5u + 2u * i] = float4(partial[2u * i].xyz, weights[16u * i + 14u]);
        output[6u + 2u * i] = partial[2u * i + 1u] + float4(grad, 0.0);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void reduce_result(uint lane : SV_GroupIndex)
{
    var e = float4(0.0);
    var sx = float4(0.0);
    var sy = float4(0.0);
    var sz = float4(0.0);
    var net = float4(0.0);
    for (var i = lane; i < cfg.dims.x; i += 64u)
    {
        e += float4(output[5u + 2u * i].xyz, weights[16u * i + 15u]);
        let g = output[6u + 2u * i].xyz;
        // Molecular deformation derivative: sigma_ab = sum_i g_ia R_ib.
        // Relative coordinates avoid cancellation from an arbitrary origin.
        let r = pos[i].xyz - pos[0].xyz;
        sx += float4(g.x * r, 0.0);
        sy += float4(g.y * r, 0.0);
        sz += float4(g.z * r, 0.0);
        net += float4(g, 0.0);
    }
    red0[lane] = e;
    red1[lane] = sx;
    red2[lane] = sy;
    red3[lane] = sz;
    red4[lane] = net;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            red0[lane] += red0[lane + stride];
            red1[lane] += red1[lane + stride];
            red2[lane] += red2[lane + stride];
            red3[lane] += red3[lane + stride];
            red4[lane] += red4[lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        output[0] = red0[0];
        output[1] = red1[0];
        output[2] = red2[0];
        output[3] = red3[0];
        output[4] = red4[0];
    }
}
