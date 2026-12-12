// SPDX-License-Identifier: LGPL-3.0-or-later
// Accepted-state adapter for direct nuclear-response owners.
// Static records contain geometry/model constants only. Dynamic q/qsh/multipoles
// are read from the resident source buffer after SCF acceptance.
struct Params
{
    uint4 counts;
    uint4 offsets;
}; // nat,nsh; qat,qsh,dipole,quadrupole
struct StaticAtom
{
    float4 position_internal; // xyz, internal CN
    float4 rep0;              // alpha0,kCN,Zeff0,kq
    float4 rep1;              // kq2,D4 CN,r4r2,AES dipole coefficient
    float4 d4_charge;         // a,b,c,d
};

struct StaticShell
{
    uint4 owner;
    float4 charge;   // reserved,refq,mu0,kmu
    float4 hardness; // U0,kU,Gamma,0
};

struct Atom
{
    float4 position;
    float4 descriptor;
    float4 coefficients;
    float4 adjoint;
};

struct Shell
{
    uint4 owner;
    float4 charge;
    float4 hardness;
};

struct Moment
{
    float4 dipole;
    float4 q0;
    float4 q1;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> sources;
[[vk::binding(2, 0)]] StructuredBuffer<StaticAtom> static_atoms;
[[vk::binding(3, 0)]] StructuredBuffer<StaticShell> static_shells;
[[vk::binding(4, 0)]] RWStructuredBuffer<Atom> repulsion_atoms;
[[vk::binding(5, 0)]] RWStructuredBuffer<Atom> d4_atoms;
[[vk::binding(6, 0)]] RWStructuredBuffer<Atom> tb_atoms;
[[vk::binding(7, 0)]] RWStructuredBuffer<Shell> tb_shells;
[[vk::binding(8, 0)]] RWStructuredBuffer<Atom> aes_atoms;
[[vk::binding(9, 0)]] RWStructuredBuffer<Moment> aes_moments;
[[vk::binding(10, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint aes_atoms_length()
{
    uint count, stride;
    aes_atoms.GetDimensions(count, stride);
    return count;
}

uint aes_moments_length()
{
    uint count, stride;
    aes_moments.GetDimensions(count, stride);
    return count;
}

uint d4_atoms_length()
{
    uint count, stride;
    d4_atoms.GetDimensions(count, stride);
    return count;
}

uint repulsion_atoms_length()
{
    uint count, stride;
    repulsion_atoms.GetDimensions(count, stride);
    return count;
}

uint sources_length()
{
    uint count, stride;
    sources.GetDimensions(count, stride);
    return count;
}

uint static_atoms_length()
{
    uint count, stride;
    static_atoms.GetDimensions(count, stride);
    return count;
}

uint static_shells_length()
{
    uint count, stride;
    static_shells.GetDimensions(count, stride);
    return count;
}

uint tb_atoms_length()
{
    uint count, stride;
    tb_atoms.GetDimensions(count, stride);
    return count;
}

uint tb_shells_length()
{
    uint count, stride;
    tb_shells.GetDimensions(count, stride);
    return count;
}

bool finite4(float4 v)
{
    return all((asuint(v) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

float source(uint index)
{
    let v = sources[index];
    return v.x + v.y;
}

bool range_ok(uint first, uint count)
{
    return first <= sources_length() && count <= sources_length() - first;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_state_pack_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = gid.x + gid.y * grid.x * 64u;
    let n = params.counts.x;
    let nsh = params.counts.y;
    if (n > static_atoms_length() || n > repulsion_atoms_length() || n > d4_atoms_length() ||
        n > tb_atoms_length() || n > aes_atoms_length() || n > aes_moments_length() ||
        !range_ok(params.offsets.x, n) || !range_ok(params.offsets.z, 3u * n) ||
        !range_ok(params.offsets.w, 6u * n))
    {
        status[0].or (1u);
        return;
    }
    if (index < n)
    {
        let s = static_atoms[index];
        let q = source(params.offsets.x + index);
        Atom rep = (Atom)0;
        rep.position = float4(s.position_internal.xyz, 0.0);
        rep.descriptor = float4(s.position_internal.w, q, s.rep0.x, s.rep0.y);
        rep.coefficients = float4(s.rep0.z, s.rep0.w, s.rep1.x, 0.0);
        Atom d4 = (Atom)0;
        d4.position = rep.position;
        d4.descriptor = float4(s.rep1.y, q, s.rep1.z, 0.0);
        d4.coefficients = s.d4_charge;
        Atom tb = (Atom)0;
        tb.position = rep.position;
        tb.descriptor = float4(s.position_internal.w, q, 0.0, 0.0);
        Atom aes = (Atom)0;
        aes.position = rep.position;
        aes.descriptor = float4(s.position_internal.w, q, 0.0, 0.0);
        aes.coefficients = float4(s.rep1.w, 0.0, 0.0, 0.0);
        Moment m = (Moment)0;
        m.dipole = float4(source(params.offsets.z + 3u * index), source(params.offsets.z + 3u * index + 1u),
                          source(params.offsets.z + 3u * index + 2u), 0.0);
        // Accepted qpat is already xx,xy,yy,xz,yz,zz. Preserve its owner order.
        m.q0 =
            float4(source(params.offsets.w + 6u * index), source(params.offsets.w + 6u * index + 1u),
                   source(params.offsets.w + 6u * index + 2u), source(params.offsets.w + 6u * index + 3u));
        m.q1 = float4(source(params.offsets.w + 6u * index + 4u),
                      source(params.offsets.w + 6u * index + 5u), 0.0, 0.0);
        if (!finite4(rep.position) || !finite4(rep.descriptor) || !finite4(rep.coefficients) ||
            !finite4(d4.descriptor) || !finite4(d4.coefficients) || !finite4(tb.descriptor) ||
            !finite4(aes.coefficients) || !finite4(m.dipole) || !finite4(m.q0) || !finite4(m.q1))
        {
            status[0].or (4u);
            return;
        }
        repulsion_atoms[index] = rep;
        d4_atoms[index] = d4;
        tb_atoms[index] = tb;
        aes_atoms[index] = aes;
        aes_moments[index] = m;
    }
}

// Shell packing is a separate pass so each entry stays within eight storage bindings.

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_shell_pack_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = gid.x + gid.y * grid.x * 64u;
    let nsh = params.counts.y;
    if (index >= nsh)
    {
        return;
    }
    if (nsh > static_shells_length() || nsh > tb_shells_length() || !range_ok(params.offsets.y, nsh))
    {
        status[0].or (1u);
        return;
    }
    Shell out_value = (Shell)0;
    tb_shells[index] = out_value;
    let s = static_shells[index];
    out_value.owner = s.owner;
    out_value.charge = s.charge;
    out_value.charge.x = source(params.offsets.y + index);
    out_value.hardness = s.hardness;
    if (s.owner.x >= params.counts.x || !finite4(out_value.charge) || !finite4(out_value.hardness))
    {
        status[0].or (4u);
        return;
    }
    tb_shells[index] = out_value;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_d4_geometry_neutral_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = id.x + grid.x * 64u * id.y;
    if (i >= params.counts.x)
    {
        return;
    }
    let s = static_atoms[i];
    Atom atom = (Atom)0;
    atom.position = float4(s.position_internal.xyz, 0.0);
    atom.descriptor = float4(s.rep1.y, 0.0, s.rep1.z, 0.0);
    atom.coefficients = s.d4_charge;
    // Finite coordinates use position.xyz and adjoint.xyz for the first
    // two words. The three w lanes carry the signed tails in x,y,z order.
    if (params.counts.z != 0u)
    {
        atom.position.w = s.position_internal.w;
        atom.adjoint = s.rep0;
        atom.descriptor.w = s.rep1.w;
    }
    d4_atoms[i] = atom;
}
