// Generated from Slang source `gxtb_response_state_pack.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct StaticAtom_std430_0
{
    @align(16) position_internal_0 : vec4<f32>,
    @align(16) rep0_0 : vec4<f32>,
    @align(16) rep1_0 : vec4<f32>,
    @align(16) d4_charge_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> static_atoms_0 : array<StaticAtom_std430_0>;

struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read_write> repulsion_atoms_0 : array<Atom_std430_0>;

@binding(5) @group(0) var<storage, read_write> d4_atoms_0 : array<Atom_std430_0>;

@binding(6) @group(0) var<storage, read_write> tb_atoms_0 : array<Atom_std430_0>;

@binding(8) @group(0) var<storage, read_write> aes_atoms_0 : array<Atom_std430_0>;

struct Moment_std430_0
{
    @align(16) dipole_0 : vec4<f32>,
    @align(16) q0_0 : vec4<f32>,
    @align(16) q1_0 : vec4<f32>,
};

@binding(9) @group(0) var<storage, read_write> aes_moments_0 : array<Moment_std430_0>;

@binding(1) @group(0) var<storage, read> sources_0 : array<vec2<f32>>;

@binding(10) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct StaticShell_std430_0
{
    @align(16) owner_0 : vec4<u32>,
    @align(16) charge_0 : vec4<f32>,
    @align(16) hardness_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> static_shells_0 : array<StaticShell_std430_0>;

struct Shell_std430_0
{
    @align(16) owner_1 : vec4<u32>,
    @align(16) charge_1 : vec4<f32>,
    @align(16) hardness_1 : vec4<f32>,
};

@binding(7) @group(0) var<storage, read_write> tb_shells_0 : array<Shell_std430_0>;

fn static_atoms_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&static_atoms_0), 64);
    return _S1.x;
}

fn repulsion_atoms_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&repulsion_atoms_0), 64);
    return _S2.x;
}

fn d4_atoms_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&d4_atoms_0), 64);
    return _S3.x;
}

fn tb_atoms_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&tb_atoms_0), 64);
    return _S4.x;
}

fn aes_atoms_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&aes_atoms_0), 64);
    return _S5.x;
}

fn aes_moments_length_0() -> u32
{
    var _S6 : vec2<u32> = vec2<u32>(arrayLength(&aes_moments_0), 48);
    return _S6.x;
}

fn sources_length_0() -> u32
{
    var _S7 : vec2<u32> = vec2<u32>(arrayLength(&sources_0), 8);
    return _S7.x;
}

fn range_ok_0( first_0 : u32,  count_0 : u32) -> bool
{
    var _S8 : u32 = sources_length_0();
    var _S9 : bool;
    if(first_0 <= _S8)
    {
        _S9 = count_0 <= (_S8 - first_0);
    }
    else
    {
        _S9 = false;
    }
    return _S9;
}

fn source_0( index_0 : u32) -> f32
{
    var _S10 : vec2<f32> = sources_0[index_0];
    return _S10.x + _S10.y;
}

fn finite4_0( v_0 : vec4<f32>) -> bool
{
    var _S11 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((v_0))) & (_S11))) != _S11)));
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

struct Atom_0
{
     position_0 : vec4<f32>,
     descriptor_0 : vec4<f32>,
     coefficients_0 : vec4<f32>,
     adjoint_0 : vec4<f32>,
};

struct Moment_0
{
     dipole_0 : vec4<f32>,
     q0_0 : vec4<f32>,
     q1_0 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_state_pack_main( _S12 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S13 : u32 = gid_0.x + gid_0.y * _S12.grid_0.x * u32(64);
    var _S14 : u32 = params_0.counts_0.x;
    var _S15 : bool;
    if(_S14 > (static_atoms_length_0()))
    {
        _S15 = true;
    }
    else
    {
        var _S16 : u32 = repulsion_atoms_length_0();
        _S15 = _S14 > _S16;
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        var _S17 : u32 = d4_atoms_length_0();
        _S15 = _S14 > _S17;
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        var _S18 : u32 = tb_atoms_length_0();
        _S15 = _S14 > _S18;
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        var _S19 : u32 = aes_atoms_length_0();
        _S15 = _S14 > _S19;
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        var _S20 : u32 = aes_moments_length_0();
        _S15 = _S14 > _S20;
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = !range_ok_0(params_0.offsets_0.x, _S14);
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = !range_ok_0(params_0.offsets_0.z, u32(3) * _S14);
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = !range_ok_0(params_0.offsets_0.w, u32(6) * _S14);
    }
    if(_S15)
    {
        var _S21 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    if(_S13 < _S14)
    {
        var _S22 : StaticAtom_std430_0 = static_atoms_0[_S13];
        var _S23 : f32 = source_0(params_0.offsets_0.x + _S13);
        var _S24 : vec4<f32> = vec4<f32>(0.0f);
        var rep_0 : Atom_0;
        rep_0.position_0 = _S24;
        rep_0.descriptor_0 = _S24;
        rep_0.coefficients_0 = _S24;
        rep_0.adjoint_0 = _S24;
        var _S25 : vec4<f32> = vec4<f32>(_S22.position_internal_0.xyz, 0.0f);
        rep_0.position_0 = _S25;
        var _S26 : f32 = _S22.position_internal_0.w;
        rep_0.descriptor_0 = vec4<f32>(_S26, _S23, _S22.rep0_0.x, _S22.rep0_0.y);
        rep_0.coefficients_0 = vec4<f32>(_S22.rep0_0.z, _S22.rep0_0.w, _S22.rep1_0.x, 0.0f);
        var d4_0 : Atom_0;
        d4_0.position_0 = _S24;
        d4_0.descriptor_0 = _S24;
        d4_0.coefficients_0 = _S24;
        d4_0.adjoint_0 = _S24;
        d4_0.position_0 = _S25;
        d4_0.descriptor_0 = vec4<f32>(_S22.rep1_0.y, _S23, _S22.rep1_0.z, 0.0f);
        d4_0.coefficients_0 = _S22.d4_charge_0;
        var tb_0 : Atom_0;
        tb_0.position_0 = _S24;
        tb_0.descriptor_0 = _S24;
        tb_0.coefficients_0 = _S24;
        tb_0.adjoint_0 = _S24;
        tb_0.position_0 = _S25;
        var _S27 : vec4<f32> = vec4<f32>(_S26, _S23, 0.0f, 0.0f);
        tb_0.descriptor_0 = _S27;
        var aes_0 : Atom_0;
        aes_0.position_0 = _S24;
        aes_0.descriptor_0 = _S24;
        aes_0.coefficients_0 = _S24;
        aes_0.adjoint_0 = _S24;
        aes_0.position_0 = _S25;
        aes_0.descriptor_0 = _S27;
        aes_0.coefficients_0 = vec4<f32>(_S22.rep1_0.w, 0.0f, 0.0f, 0.0f);
        var m_0 : Moment_0;
        m_0.dipole_0 = _S24;
        m_0.q0_0 = _S24;
        m_0.q1_0 = _S24;
        var _S28 : u32 = u32(3) * _S13;
        m_0.dipole_0 = vec4<f32>(source_0(params_0.offsets_0.z + _S28), source_0(params_0.offsets_0.z + _S28 + u32(1)), source_0(params_0.offsets_0.z + _S28 + u32(2)), 0.0f);
        var _S29 : u32 = u32(6) * _S13;
        m_0.q0_0 = vec4<f32>(source_0(params_0.offsets_0.w + _S29), source_0(params_0.offsets_0.w + _S29 + u32(1)), source_0(params_0.offsets_0.w + _S29 + u32(2)), source_0(params_0.offsets_0.w + _S29 + u32(3)));
        m_0.q1_0 = vec4<f32>(source_0(params_0.offsets_0.w + _S29 + u32(4)), source_0(params_0.offsets_0.w + _S29 + u32(5)), 0.0f, 0.0f);
        if(!finite4_0(_S25))
        {
            _S15 = true;
        }
        else
        {
            _S15 = !finite4_0(rep_0.descriptor_0);
        }
        if(_S15)
        {
            _S15 = true;
        }
        else
        {
            _S15 = !finite4_0(rep_0.coefficients_0);
        }
        if(_S15)
        {
            _S15 = true;
        }
        else
        {
            _S15 = !finite4_0(d4_0.descriptor_0);
        }
        if(_S15)
        {
            _S15 = true;
        }
        else
        {
            _S15 = !finite4_0(d4_0.coefficients_0);
        }
        if(_S15)
        {
            _S15 = true;
        }
        else
        {
            _S15 = !finite4_0(tb_0.descriptor_0);
        }
        if(_S15)
        {
            _S15 = true;
        }
        else
        {
            _S15 = !finite4_0(aes_0.coefficients_0);
        }
        if(_S15)
        {
            _S15 = true;
        }
        else
        {
            _S15 = !finite4_0(m_0.dipole_0);
        }
        if(_S15)
        {
            _S15 = true;
        }
        else
        {
            _S15 = !finite4_0(m_0.q0_0);
        }
        if(_S15)
        {
            _S15 = true;
        }
        else
        {
            _S15 = !finite4_0(m_0.q1_0);
        }
        if(_S15)
        {
            var _S30 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return;
        }
        repulsion_atoms_0[_S13].position_0 = rep_0.position_0;
        repulsion_atoms_0[_S13].descriptor_0 = rep_0.descriptor_0;
        repulsion_atoms_0[_S13].coefficients_0 = rep_0.coefficients_0;
        repulsion_atoms_0[_S13].adjoint_0 = rep_0.adjoint_0;
        d4_atoms_0[_S13].position_0 = d4_0.position_0;
        d4_atoms_0[_S13].descriptor_0 = d4_0.descriptor_0;
        d4_atoms_0[_S13].coefficients_0 = d4_0.coefficients_0;
        d4_atoms_0[_S13].adjoint_0 = d4_0.adjoint_0;
        tb_atoms_0[_S13].position_0 = tb_0.position_0;
        tb_atoms_0[_S13].descriptor_0 = tb_0.descriptor_0;
        tb_atoms_0[_S13].coefficients_0 = tb_0.coefficients_0;
        tb_atoms_0[_S13].adjoint_0 = tb_0.adjoint_0;
        aes_atoms_0[_S13].position_0 = aes_0.position_0;
        aes_atoms_0[_S13].descriptor_0 = aes_0.descriptor_0;
        aes_atoms_0[_S13].coefficients_0 = aes_0.coefficients_0;
        aes_atoms_0[_S13].adjoint_0 = aes_0.adjoint_0;
        aes_moments_0[_S13].dipole_0 = m_0.dipole_0;
        aes_moments_0[_S13].q0_0 = m_0.q0_0;
        aes_moments_0[_S13].q1_0 = m_0.q1_0;
    }
    return;
}

fn static_shells_length_0() -> u32
{
    var _S31 : vec2<u32> = vec2<u32>(arrayLength(&static_shells_0), 48);
    return _S31.x;
}

fn tb_shells_length_0() -> u32
{
    var _S32 : vec2<u32> = vec2<u32>(arrayLength(&tb_shells_0), 48);
    return _S32.x;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

struct Shell_0
{
     owner_1 : vec4<u32>,
     charge_1 : vec4<f32>,
     hardness_1 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_shell_pack_main( _S33 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S34 : u32 = gid_1.x + gid_1.y * _S33.grid_1.x * u32(64);
    var _S35 : u32 = params_0.counts_0.y;
    if(_S34 >= _S35)
    {
        return;
    }
    var _S36 : bool;
    if(_S35 > (static_shells_length_0()))
    {
        _S36 = true;
    }
    else
    {
        var _S37 : u32 = tb_shells_length_0();
        _S36 = _S35 > _S37;
    }
    if(_S36)
    {
        _S36 = true;
    }
    else
    {
        _S36 = !range_ok_0(params_0.offsets_0.y, _S35);
    }
    if(_S36)
    {
        var _S38 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S39 : vec4<u32> = vec4<u32>(u32(0));
    var _S40 : vec4<f32> = vec4<f32>(0.0f);
    var out_value_0 : Shell_0;
    out_value_0.owner_1 = _S39;
    out_value_0.charge_1 = _S40;
    out_value_0.hardness_1 = _S40;
    tb_shells_0[_S34].owner_1 = _S39;
    tb_shells_0[_S34].charge_1 = _S40;
    tb_shells_0[_S34].hardness_1 = _S40;
    var _S41 : StaticShell_std430_0 = static_shells_0[_S34];
    out_value_0.owner_1 = _S41.owner_0;
    out_value_0.charge_1 = _S41.charge_0;
    out_value_0.charge_1[i32(0)] = source_0(params_0.offsets_0.y + _S34);
    out_value_0.hardness_1 = _S41.hardness_0;
    if((_S41.owner_0.x) >= (params_0.counts_0.x))
    {
        _S36 = true;
    }
    else
    {
        _S36 = !finite4_0(out_value_0.charge_1);
    }
    if(_S36)
    {
        _S36 = true;
    }
    else
    {
        _S36 = !finite4_0(out_value_0.hardness_1);
    }
    if(_S36)
    {
        var _S42 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    tb_shells_0[_S34].owner_1 = out_value_0.owner_1;
    tb_shells_0[_S34].charge_1 = out_value_0.charge_1;
    tb_shells_0[_S34].hardness_1 = out_value_0.hardness_1;
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_d4_geometry_neutral_main( _S43 : computeInput_2, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S44 : u32 = id_0.x + _S43.grid_2.x * u32(64) * id_0.y;
    if(_S44 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S45 : StaticAtom_std430_0 = static_atoms_0[_S44];
    var _S46 : vec4<f32> = vec4<f32>(0.0f);
    var atom_0 : Atom_0;
    atom_0.position_0 = _S46;
    atom_0.descriptor_0 = _S46;
    atom_0.coefficients_0 = _S46;
    atom_0.adjoint_0 = _S46;
    atom_0.position_0 = vec4<f32>(_S45.position_internal_0.xyz, 0.0f);
    atom_0.descriptor_0 = vec4<f32>(_S45.rep1_0.y, 0.0f, _S45.rep1_0.z, 0.0f);
    atom_0.coefficients_0 = _S45.d4_charge_0;
    if((params_0.counts_0.z) != u32(0))
    {
        atom_0.position_0[i32(3)] = _S45.position_internal_0.w;
        atom_0.adjoint_0 = _S45.rep0_0;
        atom_0.descriptor_0[i32(3)] = _S45.rep1_0.w;
    }
    d4_atoms_0[_S44].position_0 = atom_0.position_0;
    d4_atoms_0[_S44].descriptor_0 = atom_0.descriptor_0;
    d4_atoms_0[_S44].coefficients_0 = atom_0.coefficients_0;
    d4_atoms_0[_S44].adjoint_0 = atom_0.adjoint_0;
    return;
}
