// Generated from Slang source `gxtb_response_adjoint_pack.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) bases_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read_write> atoms_0 : array<Atom_std430_0>;

@binding(4) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(2) @group(0) var<storage, read> positions_0 : array<Atom_std430_0>;

@binding(5) @group(0) var<storage, read> basis_response_0 : array<vec4<f32>>;

@binding(1) @group(0) var<storage, read> rows_0 : array<vec2<f32>>;

fn atoms_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    return _S1.x;
}

fn positions_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&positions_0), 64);
    return _S2.x;
}

fn basis_response_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&basis_response_0), 16);
    return _S3.x;
}

fn finite4_0( v_0 : vec4<f32>) -> bool
{
    var _S4 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((v_0))) & (_S4))) != _S4)));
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

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_basis_cn_pack_main( _S5 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S6 : u32 = gid_0.x + gid_0.y * _S5.grid_0.x * u32(64);
    var _S7 : u32 = params_0.counts_0.x;
    if(_S6 >= _S7)
    {
        return;
    }
    var _S8 : u32 = atoms_length_0();
    if(_S6 >= _S8)
    {
        var _S9 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S10 : vec4<f32> = vec4<f32>(0.0f);
    var a_0 : Atom_0;
    a_0.position_0 = _S10;
    a_0.descriptor_0 = _S10;
    a_0.coefficients_0 = _S10;
    a_0.adjoint_0 = _S10;
    atoms_0[_S6].position_0 = _S10;
    atoms_0[_S6].descriptor_0 = _S10;
    atoms_0[_S6].coefficients_0 = _S10;
    atoms_0[_S6].adjoint_0 = _S10;
    var _S11 : bool;
    if(_S7 > (positions_length_0()))
    {
        _S11 = true;
    }
    else
    {
        _S11 = _S7 > (basis_response_length_0());
    }
    if(_S11)
    {
        var _S12 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S13 : Atom_std430_0 = positions_0[_S6];
    a_0.position_0 = _S13.position_0;
    a_0.adjoint_0[i32(0)] = basis_response_0[_S6].y;
    if(!finite4_0(_S13.position_0))
    {
        _S11 = true;
    }
    else
    {
        _S11 = !finite4_0(basis_response_0[_S6]);
    }
    if(_S11)
    {
        var _S14 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    atoms_0[_S6].position_0 = a_0.position_0;
    atoms_0[_S6].descriptor_0 = a_0.descriptor_0;
    atoms_0[_S6].coefficients_0 = a_0.coefficients_0;
    atoms_0[_S6].adjoint_0 = a_0.adjoint_0;
    return;
}

fn rows_length_0() -> u32
{
    var _S15 : vec2<u32> = vec2<u32>(arrayLength(&rows_0), 8);
    return _S15.x;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_adjoint_pack_main( _S16 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S17 : u32 = gid_1.x + gid_1.y * _S16.grid_1.x * u32(64);
    var _S18 : u32 = params_0.counts_0.x;
    if(_S17 >= _S18)
    {
        return;
    }
    var _S19 : u32 = atoms_length_0();
    if(_S17 >= _S19)
    {
        var _S20 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S21 : vec4<f32> = vec4<f32>(0.0f);
    var a_1 : Atom_0;
    a_1.position_0 = _S21;
    a_1.descriptor_0 = _S21;
    a_1.coefficients_0 = _S21;
    a_1.adjoint_0 = _S21;
    atoms_0[_S17].position_0 = _S21;
    atoms_0[_S17].descriptor_0 = _S21;
    atoms_0[_S17].coefficients_0 = _S21;
    atoms_0[_S17].adjoint_0 = _S21;
    var _S22 : u32 = rows_length_0();
    var _S23 : bool;
    if(_S18 > (positions_length_0()))
    {
        _S23 = true;
    }
    else
    {
        _S23 = (any(((params_0.bases_0.xyz) > vec3<u32>(_S22))));
    }
    if(_S23)
    {
        var _S24 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    if((any((vec3<u32>(_S18) > (vec3<u32>(_S22) - params_0.bases_0.xyz)))))
    {
        var _S25 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    a_1.position_0 = positions_0[_S17].position_0;
    var c_0 : u32 = u32(0);
    for(;;)
    {
        if(c_0 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S26 : vec2<f32> = rows_0[params_0.bases_0[c_0] + _S17];
        a_1.adjoint_0[c_0] = _S26.x + _S26.y;
        c_0 = c_0 + u32(1);
    }
    if(!finite4_0(a_1.position_0))
    {
        _S23 = true;
    }
    else
    {
        _S23 = !finite4_0(a_1.adjoint_0);
    }
    if(_S23)
    {
        var _S27 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    atoms_0[_S17].position_0 = a_1.position_0;
    atoms_0[_S17].descriptor_0 = a_1.descriptor_0;
    atoms_0[_S17].coefficients_0 = a_1.coefficients_0;
    atoms_0[_S17].adjoint_0 = a_1.adjoint_0;
    return;
}
