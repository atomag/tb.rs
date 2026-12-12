// Generated from Slang source `gxtb_kfock_source_matmul_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct MatrixParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) m_0 : u32,
    @align(8) inner_0 : u32,
    @align(4) cols_0 : u32,
    @align(16) diagonal_floor_0 : f32,
    @align(4) reserved0_0 : f32,
    @align(8) reserved1_0 : f32,
    @align(4) reserved2_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : MatrixParams_std140_0;
@binding(1) @group(0) var<storage, read> left_0 : array<f32>;

@binding(2) @group(0) var<storage, read> right_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> output_0 : array<f32>;

@binding(3) @group(0) var<storage, read> overlap_density_terms_0 : array<f32>;

@binding(4) @group(0) var<storage, read> onsite_0 : array<vec4<f32>>;

var<workgroup> left_tile_0 : array<f32, i32(256)>;

var<workgroup> right_tile_0 : array<f32, i32(256)>;

fn epilogue_0( value_0 : f32,  row_0 : u32,  col_0 : u32) -> f32
{
    var _S1 : u32 = row_0 * params_0.n_0 + col_0;
    return overlap_density_terms_0[_S1] + 0.5f * (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((bitcast<u32>((params_0.reserved0_0)))))))) + 0.25f * onsite_0[col_0].x * left_0[_S1];
}

@compute
@workgroup_size(8, 8, 1)
fn gxtb_kfock_source_matmul_main(@builtin(workgroup_id) group_id_0 : vec3<u32>, @builtin(local_invocation_id) local_id_0 : vec3<u32>)
{
    var _S2 : bool;
    var _S3 : u32 = local_id_0.y;
    var _S4 : u32 = local_id_0.x;
    var _S5 : u32 = _S3 * u32(8) + _S4;
    var _S6 : u32 = group_id_0.y * u32(16);
    var _S7 : u32 = _S6 + _S3 * u32(2);
    var _S8 : u32 = _S7 + u32(1);
    var _S9 : u32 = group_id_0.x * u32(16);
    var _S10 : u32 = _S4 * u32(2);
    var _S11 : u32 = _S9 + _S10;
    var _S12 : u32 = _S11 + u32(1);
    var _S13 : u32 = (params_0.n_0 + u32(15)) / u32(16);
    var tile_0 : u32 = u32(0);
    var value00_0 : f32 = 0.0f;
    var value01_0 : f32 = 0.0f;
    var value10_0 : f32 = 0.0f;
    var value11_0 : f32 = 0.0f;
    for(;;)
    {
        if(tile_0 < _S13)
        {
        }
        else
        {
            break;
        }
        var load_slot_0 : u32 = u32(0);
        for(;;)
        {
            if(load_slot_0 < u32(4))
            {
            }
            else
            {
                break;
            }
            var _S14 : u32 = _S5 + load_slot_0 * u32(64);
            var _S15 : u32 = _S14 / u32(16);
            var _S16 : u32 = _S14 - _S15 * u32(16);
            var _S17 : u32 = _S6 + _S15;
            var _S18 : u32 = tile_0 * u32(16);
            var _S19 : u32 = _S18 + _S16;
            var _S20 : u32 = _S18 + _S15;
            var _S21 : u32 = _S9 + _S16;
            if(_S17 < (params_0.n_0))
            {
                _S2 = _S19 < (params_0.n_0);
            }
            else
            {
                _S2 = false;
            }
            if(_S2)
            {
                left_tile_0[_S14] = left_0[_S17 * params_0.n_0 + _S19];
            }
            else
            {
                left_tile_0[_S14] = 0.0f;
            }
            var _S22 : bool;
            if(_S20 < (params_0.n_0))
            {
                _S22 = _S21 < (params_0.n_0);
            }
            else
            {
                _S22 = false;
            }
            if(_S22)
            {
                right_tile_0[_S14] = right_0[_S20 * params_0.n_0 + _S21];
            }
            else
            {
                right_tile_0[_S14] = 0.0f;
            }
            load_slot_0 = load_slot_0 + u32(1);
        }
        workgroupBarrier();
        var k_0 : u32 = u32(0);
        for(;;)
        {
            if(k_0 < u32(16))
            {
            }
            else
            {
                break;
            }
            var _S23 : u32 = _S3 * u32(32);
            var _S24 : u32 = k_0 * u32(16) + _S10;
            var _S25 : f32 = fma(left_tile_0[_S23 + k_0], right_tile_0[_S24], value00_0);
            var _S26 : f32 = fma(left_tile_0[_S23 + k_0], right_tile_0[_S24 + u32(1)], value01_0);
            var _S27 : f32 = fma(left_tile_0[_S23 + u32(16) + k_0], right_tile_0[_S24], value10_0);
            var _S28 : f32 = fma(left_tile_0[_S23 + u32(16) + k_0], right_tile_0[_S24 + u32(1)], value11_0);
            k_0 = k_0 + u32(1);
            value00_0 = _S25;
            value01_0 = _S26;
            value10_0 = _S27;
            value11_0 = _S28;
        }
        workgroupBarrier();
        tile_0 = tile_0 + u32(1);
    }
    if(_S7 < (params_0.n_0))
    {
        _S2 = _S11 < (params_0.n_0);
    }
    else
    {
        _S2 = false;
    }
    if(_S2)
    {
        output_0[_S7 * params_0.n_0 + _S11] = epilogue_0(value00_0, _S7, _S11);
    }
    if(_S7 < (params_0.n_0))
    {
        _S2 = _S12 < (params_0.n_0);
    }
    else
    {
        _S2 = false;
    }
    if(_S2)
    {
        output_0[_S7 * params_0.n_0 + _S12] = epilogue_0(value01_0, _S7, _S12);
    }
    if(_S8 < (params_0.n_0))
    {
        _S2 = _S11 < (params_0.n_0);
    }
    else
    {
        _S2 = false;
    }
    if(_S2)
    {
        output_0[_S8 * params_0.n_0 + _S11] = epilogue_0(value10_0, _S8, _S11);
    }
    if(_S8 < (params_0.n_0))
    {
        _S2 = _S12 < (params_0.n_0);
    }
    else
    {
        _S2 = false;
    }
    if(_S2)
    {
        output_0[_S8 * params_0.n_0 + _S12] = epilogue_0(value11_0, _S8, _S12);
    }
    return;
}
