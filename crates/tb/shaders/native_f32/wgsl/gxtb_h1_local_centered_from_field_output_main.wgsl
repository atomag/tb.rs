// Generated from Slang source `gxtb_h1_local_centered_from_field_output_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct H1Params_std140_0
{
    @align(16) nao_0 : u32,
    @align(4) atom_count_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : H1Params_std140_0;
@binding(1) @group(0) var<storage, read> ao_atoms_0 : array<u32>;

@binding(5) @group(0) var<storage, read> integrals_0 : array<array<f32, i32(10)>>;

@binding(4) @group(0) var<storage, read> overlap_0 : array<f32>;

@binding(2) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> field_0 : array<vec4<f32>>;

@binding(6) @group(0) var<storage, read_write> directed_h1_0 : array<f32>;

fn integrals_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&integrals_0), 40);
    return _S1.x;
}

fn has_integral_tile_0( row_0 : u32,  col_0 : u32) -> bool
{
    if((integrals_length_0()) == (params_0.nao_0 * params_0.nao_0))
    {
        return true;
    }
    var _S2 : u32 = ((row_0 >> (u32(4)))) * (bitcast<u32>((integrals_0[i32(0)][i32(0)]))) + ((col_0 >> (u32(4))));
    return (bitcast<u32>((integrals_0[u32(1) + _S2 / u32(10)][_S2 % u32(10)]))) != u32(0);
}

fn read_integral_record_0( index_0 : u32,  _S3 : ptr<function, array<f32, i32(10)>>)
{
    var _S4 : u32 = params_0.nao_0;
    if((integrals_length_0()) == (params_0.nao_0 * params_0.nao_0))
    {
        (*_S3) = integrals_0[index_0];
        return;
    }
    var _S5 : u32 = index_0 / _S4;
    var _S6 : u32 = index_0 % _S4;
    var _S7 : u32 = ((_S5 >> (u32(4)))) * (bitcast<u32>((integrals_0[i32(0)][i32(0)]))) + ((_S6 >> (u32(4))));
    var _S8 : u32 = (bitcast<u32>((integrals_0[u32(1) + _S7 / u32(10)][_S7 % u32(10)])));
    if(_S8 == u32(0))
    {
        (*_S3)[i32(0)] = 0.0f;
        (*_S3)[i32(1)] = 0.0f;
        (*_S3)[i32(2)] = 0.0f;
        (*_S3)[i32(3)] = 0.0f;
        (*_S3)[i32(4)] = 0.0f;
        (*_S3)[i32(5)] = 0.0f;
        (*_S3)[i32(6)] = 0.0f;
        (*_S3)[i32(7)] = 0.0f;
        (*_S3)[i32(8)] = 0.0f;
        (*_S3)[i32(9)] = 0.0f;
        return;
    }
    (*_S3) = integrals_0[_S8 + ((_S5 & (u32(15)))) * u32(16) + ((_S6 & (u32(15))))];
    return;
}

fn evaluate_directed_h1_0( row_1 : u32,  col_1 : u32,  row_atom_0 : u32,  col_atom_0 : u32) -> f32
{
    var _S9 : u32 = row_1 * params_0.nao_0 + col_1;
    var _S10 : f32 = overlap_0[_S9];
    var _S11 : array<f32, i32(10)>;
    read_integral_record_0(_S9, &(_S11));
    var _S12 : vec3<f32> = vec3<f32>(_S11[i32(1)], _S11[i32(2)], _S11[i32(3)]);
    return -0.5f * (dot(field_0[col_atom_0].xyz, _S12) + dot(field_0[row_atom_0].xyz, fma(positions_0[col_atom_0].xyz - positions_0[row_atom_0].xyz, vec3<f32>(_S10), _S12)));
}

@compute
@workgroup_size(8, 8, 1)
fn gxtb_h1_local_centered_from_field_output_main(@builtin(global_invocation_id) invocation_0 : vec3<u32>)
{
    var _S13 : u32 = invocation_0.x;
    var _S14 : u32 = invocation_0.y;
    var _S15 : bool;
    if(_S14 >= (params_0.nao_0))
    {
        _S15 = true;
    }
    else
    {
        _S15 = _S13 >= (params_0.nao_0);
    }
    if(_S15)
    {
        return;
    }
    var _S16 : u32 = ao_atoms_0[_S14];
    var _S17 : u32 = ao_atoms_0[_S13];
    var _S18 : u32 = _S14 * params_0.nao_0 + _S13;
    if((params_0.reserved0_0) != u32(0))
    {
        if(!has_integral_tile_0(_S14, _S13))
        {
            _S15 = !has_integral_tile_0(_S13, _S14);
        }
        else
        {
            _S15 = false;
        }
        if(_S15)
        {
            return;
        }
        var _S19 : f32 = evaluate_directed_h1_0(_S14, _S13, _S16, _S17);
        var _S20 : f32 = evaluate_directed_h1_0(_S13, _S14, _S17, _S16);
        directed_h1_0[_S18] = directed_h1_0[_S18] + 0.5f * (_S19 + _S20);
    }
    else
    {
        var _S21 : f32 = evaluate_directed_h1_0(_S14, _S13, _S16, _S17);
        directed_h1_0[_S18] = _S21;
    }
    return;
}
