// Generated from Slang source `gxtb_diatomic_scaled_overlap_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct DiatomicParams_std140_0
{
    @align(16) block_count_0 : u32,
    @align(4) value_count_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : DiatomicParams_std140_0;
struct DiatomicBlock_std430_0
{
    @align(16) offset_dimensions_0 : vec4<u32>,
    @align(16) shell_counts_0 : vec4<u32>,
    @align(16) scales_reserved_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> blocks_0 : array<DiatomicBlock_std430_0>;

@binding(2) @group(0) var<storage, read> block_geometry_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> input_values_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> output_values_0 : array<f32>;

var<workgroup> transform_0 : array<f32, i32(256)>;

var<workgroup> stage0_0 : array<f32, i32(256)>;

var<workgroup> stage1_0 : array<f32, i32(256)>;

fn transform_index_0( row_0 : u32,  col_0 : u32) -> u32
{
    return row_0 * u32(16) + col_0;
}

fn set_transform_0( row_1 : u32,  col_1 : u32,  value_0 : f32)
{
    transform_0[transform_index_0(row_1, col_1)] = value_0;
    return;
}

fn build_gxtb_ordered_transform_0( shell_count_0 : u32,  maximum_dimension_0 : u32,  displacement_0 : vec3<f32>)
{
    set_transform_0(u32(0), u32(0), 1.0f);
    if(shell_count_0 == u32(1))
    {
        return;
    }
    var _S1 : vec3<f32> = displacement_0 / vec3<f32>(sqrt(dot(displacement_0, displacement_0)));
    var cost_0 : f32 = _S1.z;
    var _S2 : bool;
    if((displacement_0.x) == 0.0f)
    {
        _S2 = (displacement_0.y) == 0.0f;
    }
    else
    {
        _S2 = false;
    }
    var sint_0 : f32;
    var cosp_0 : f32;
    var sinp_0 : f32;
    var cost_1 : f32;
    if(_S2)
    {
        var _S3 : f32 = f32((i32(sign((displacement_0.z)))));
        sint_0 = 0.0f;
        cosp_0 = 1.0f;
        sinp_0 = 0.0f;
        cost_1 = _S3;
    }
    else
    {
        var _S4 : f32 = abs(cost_0);
        if(_S4 == 1.0f)
        {
            sint_0 = 0.0f;
            cosp_0 = 1.0f;
            sinp_0 = 0.0f;
        }
        else
        {
            if(_S4 == 0.0f)
            {
                var _S5 : f32 = _S1.x;
                var _S6 : f32 = _S1.y;
                sint_0 = 1.0f;
                cosp_0 = _S5;
                sinp_0 = _S6;
            }
            else
            {
                var _S7 : f32 = _S1.x;
                var _S8 : f32 = _S1.y;
                var sint_1 : f32 = sqrt(fma(_S7, _S7, _S8 * _S8));
                var _S9 : f32 = _S7 / sint_1;
                var _S10 : f32 = _S8 / sint_1;
                sint_0 = sint_1;
                cosp_0 = _S9;
                sinp_0 = _S10;
            }
        }
        cost_1 = cost_0;
    }
    set_transform_0(u32(3), u32(2), sint_0 * cosp_0);
    var _S11 : f32 = sint_0 * sinp_0;
    set_transform_0(u32(1), u32(2), _S11);
    set_transform_0(u32(2), u32(2), cost_1);
    var _S12 : f32 = cost_1 * cosp_0;
    set_transform_0(u32(3), u32(3), _S12);
    set_transform_0(u32(1), u32(3), cost_1 * sinp_0);
    var _S13 : f32 = - sint_0;
    set_transform_0(u32(2), u32(3), _S13);
    set_transform_0(u32(3), u32(1), - sinp_0);
    set_transform_0(u32(1), u32(1), cosp_0);
    var _S14 : bool = shell_count_0 >= u32(3);
    if(_S14)
    {
        var _S15 : f32 = cost_1 * cost_1;
        var _S16 : f32 = _S15 - sint_0 * sint_0;
        var _S17 : f32 = 2.0f * sint_0 * cost_1;
        var _S18 : f32 = cosp_0 * cosp_0 - sinp_0 * sinp_0;
        var _S19 : f32 = 2.0f * sinp_0 * cosp_0;
        var _S20 : f32 = sqrt(3.0f);
        set_transform_0(u32(6), u32(6), 0.5f * (3.0f * cost_1 * cost_1 - 1.0f));
        var _S21 : f32 = 0.5f * _S20;
        var _S22 : f32 = _S21 * _S17;
        set_transform_0(u32(7), u32(6), _S22 * cosp_0);
        set_transform_0(u32(5), u32(6), _S22 * sinp_0);
        var _S23 : f32 = _S21 * sint_0 * sint_0;
        set_transform_0(u32(8), u32(6), _S23 * _S18);
        set_transform_0(u32(4), u32(6), _S23 * _S19);
        set_transform_0(u32(6), u32(7), -0.5f * _S20 * _S17);
        set_transform_0(u32(7), u32(7), _S16 * cosp_0);
        set_transform_0(u32(5), u32(7), _S16 * sinp_0);
        var _S24 : f32 = 0.5f * _S17;
        set_transform_0(u32(8), u32(7), _S24 * _S18);
        set_transform_0(u32(4), u32(7), _S24 * _S19);
        var _S25 : f32 = - cost_1;
        set_transform_0(u32(7), u32(5), _S25 * sinp_0);
        set_transform_0(u32(5), u32(5), _S12);
        set_transform_0(u32(8), u32(5), _S13 * _S19);
        set_transform_0(u32(4), u32(5), sint_0 * _S18);
        set_transform_0(u32(6), u32(8), _S23);
        var _S26 : f32 = -0.5f * _S17;
        set_transform_0(u32(7), u32(8), _S26 * cosp_0);
        set_transform_0(u32(5), u32(8), _S26 * sinp_0);
        var _S27 : f32 = 0.5f * (1.0f + _S15);
        set_transform_0(u32(8), u32(8), _S27 * _S18);
        set_transform_0(u32(4), u32(8), _S27 * _S19);
        set_transform_0(u32(7), u32(4), _S11);
        set_transform_0(u32(5), u32(4), _S13 * cosp_0);
        set_transform_0(u32(8), u32(4), _S25 * _S19);
        set_transform_0(u32(4), u32(4), cost_1 * _S18);
    }
    var row_2 : u32;
    if(shell_count_0 >= u32(4))
    {
        row_2 = u32(9);
        for(;;)
        {
            if(row_2 < u32(16))
            {
            }
            else
            {
                break;
            }
            set_transform_0(row_2, row_2, 1.0f);
            row_2 = row_2 + u32(1);
        }
    }
    if(_S14)
    {
        row_2 = u32(0);
        for(;;)
        {
            if(row_2 < maximum_dimension_0)
            {
            }
            else
            {
                break;
            }
            var _S28 : f32 = transform_0[transform_index_0(row_2, u32(4))];
            transform_0[transform_index_0(row_2, u32(4))] = transform_0[transform_index_0(row_2, u32(8))];
            transform_0[transform_index_0(row_2, u32(8))] = _S28;
            row_2 = row_2 + u32(1);
        }
    }
    return;
}

fn diatomic_element_scale_0( row_3 : u32,  col_2 : u32,  row_shell_count_0 : u32,  col_shell_count_0 : u32,  scales_0 : vec3<f32>) -> f32
{
    var _S29 : bool = row_3 == u32(0);
    var _S30 : bool;
    if(_S29)
    {
        _S30 = col_2 == u32(0);
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(1))
        {
            _S30 = row_3 == u32(2);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = col_2 == u32(0);
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(col_shell_count_0 > u32(1))
        {
            _S30 = _S29;
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = col_2 == u32(2);
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(1))
        {
            _S30 = col_shell_count_0 > u32(1);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = row_3 == u32(2);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = col_2 == u32(2);
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(2))
        {
            _S30 = col_shell_count_0 > u32(1);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = row_3 == u32(6);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = col_2 == u32(2);
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(1))
        {
            _S30 = col_shell_count_0 > u32(2);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = row_3 == u32(2);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = col_2 == u32(6);
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(2))
        {
            _S30 = row_3 == u32(6);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = col_2 == u32(0);
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(col_shell_count_0 > u32(2))
        {
            _S30 = _S29;
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = col_2 == u32(6);
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(2))
        {
            _S30 = col_shell_count_0 > u32(2);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = row_3 == u32(6);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = col_2 == u32(6);
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        return scales_0.x;
    }
    var _S31 : bool = row_shell_count_0 > u32(1);
    if(_S31)
    {
        _S30 = col_shell_count_0 > u32(1);
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        if(row_3 == u32(3))
        {
            _S30 = col_2 == u32(3);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = true;
        }
        else
        {
            if(row_3 == u32(1))
            {
                _S30 = col_2 == u32(1);
            }
            else
            {
                _S30 = false;
            }
        }
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(2))
        {
            _S30 = col_shell_count_0 > u32(1);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            if(row_3 == u32(7))
            {
                _S30 = col_2 == u32(3);
            }
            else
            {
                _S30 = false;
            }
            if(_S30)
            {
                _S30 = true;
            }
            else
            {
                if(row_3 == u32(5))
                {
                    _S30 = col_2 == u32(1);
                }
                else
                {
                    _S30 = false;
                }
            }
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(_S31)
        {
            _S30 = col_shell_count_0 > u32(2);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            if(row_3 == u32(3))
            {
                _S30 = col_2 == u32(7);
            }
            else
            {
                _S30 = false;
            }
            if(_S30)
            {
                _S30 = true;
            }
            else
            {
                if(row_3 == u32(1))
                {
                    _S30 = col_2 == u32(5);
                }
                else
                {
                    _S30 = false;
                }
            }
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(2))
        {
            _S30 = col_shell_count_0 > u32(2);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            if(row_3 == u32(7))
            {
                _S30 = col_2 == u32(7);
            }
            else
            {
                _S30 = false;
            }
            if(_S30)
            {
                _S30 = true;
            }
            else
            {
                if(row_3 == u32(5))
                {
                    _S30 = col_2 == u32(5);
                }
                else
                {
                    _S30 = false;
                }
            }
        }
        else
        {
            _S30 = false;
        }
    }
    if(_S30)
    {
        return scales_0.y;
    }
    if(row_shell_count_0 > u32(2))
    {
        _S30 = col_shell_count_0 > u32(2);
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        if(row_3 == u32(8))
        {
            _S30 = col_2 == u32(8);
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            _S30 = true;
        }
        else
        {
            if(row_3 == u32(4))
            {
                _S30 = col_2 == u32(4);
            }
            else
            {
                _S30 = false;
            }
        }
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        return scales_0.z;
    }
    return 1.0f;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_diatomic_scaled_overlap_main(@builtin(workgroup_id) workgroup_id_0 : vec3<u32>, @builtin(local_invocation_index) local_index_0 : u32)
{
    var depth_0 : u32;
    var sum_0 : f32;
    var _S32 : u32 = workgroup_id_0.x + workgroup_id_0.y * u32(65535);
    if(_S32 >= (params_0.block_count_0))
    {
        return;
    }
    var _S33 : DiatomicBlock_std430_0 = blocks_0[_S32];
    var _S34 : u32 = _S33.offset_dimensions_0.x;
    var _S35 : u32 = _S33.offset_dimensions_0.y;
    var _S36 : u32 = _S33.offset_dimensions_0.z;
    var _S37 : u32 = _S33.offset_dimensions_0.w;
    var _S38 : u32 = _S35 * _S36;
    var initialization_index_0 : u32 = local_index_0;
    for(;;)
    {
        if(initialization_index_0 < u32(256))
        {
        }
        else
        {
            break;
        }
        transform_0[initialization_index_0] = 0.0f;
        stage0_0[initialization_index_0] = 0.0f;
        stage1_0[initialization_index_0] = 0.0f;
        initialization_index_0 = initialization_index_0 + u32(64);
    }
    workgroupBarrier();
    if(local_index_0 == u32(0))
    {
        build_gxtb_ordered_transform_0(max(_S33.shell_counts_0.x, _S33.shell_counts_0.y), _S37, block_geometry_0[_S32].xyz);
    }
    workgroupBarrier();
    var element_0 : u32 = local_index_0;
    for(;;)
    {
        if(element_0 < _S38)
        {
        }
        else
        {
            break;
        }
        var _S39 : u32 = element_0 / _S36;
        var _S40 : u32 = element_0 - _S39 * _S36;
        sum_0 = 0.0f;
        depth_0 = u32(0);
        for(;;)
        {
            if(depth_0 < _S35)
            {
            }
            else
            {
                break;
            }
            var depth_1 : u32 = depth_0 + u32(1);
            sum_0 = fma(transform_0[transform_index_0(depth_0, _S39)], input_values_0[_S34 + depth_0 * _S36 + _S40], sum_0);
            depth_0 = depth_1;
        }
        stage0_0[element_0] = sum_0;
        element_0 = element_0 + u32(64);
    }
    workgroupBarrier();
    element_0 = local_index_0;
    for(;;)
    {
        if(element_0 < _S38)
        {
        }
        else
        {
            break;
        }
        var _S41 : u32 = element_0 / _S36;
        var _S42 : u32 = _S41 * _S36;
        var _S43 : u32 = element_0 - _S42;
        sum_0 = 0.0f;
        depth_0 = u32(0);
        for(;;)
        {
            if(depth_0 < _S36)
            {
            }
            else
            {
                break;
            }
            var depth_2 : u32 = depth_0 + u32(1);
            sum_0 = fma(stage0_0[_S42 + depth_0], transform_0[transform_index_0(depth_0, _S43)], sum_0);
            depth_0 = depth_2;
        }
        stage1_0[element_0] = sum_0 * diatomic_element_scale_0(_S41, _S43, _S33.shell_counts_0.x, _S33.shell_counts_0.y, _S33.scales_reserved_0.xyz);
        element_0 = element_0 + u32(64);
    }
    workgroupBarrier();
    element_0 = local_index_0;
    for(;;)
    {
        if(element_0 < _S38)
        {
        }
        else
        {
            break;
        }
        var _S44 : u32 = element_0 / _S36;
        var _S45 : u32 = element_0 - _S44 * _S36;
        sum_0 = 0.0f;
        depth_0 = u32(0);
        for(;;)
        {
            if(depth_0 < _S35)
            {
            }
            else
            {
                break;
            }
            var depth_3 : u32 = depth_0 + u32(1);
            sum_0 = fma(transform_0[transform_index_0(_S44, depth_0)], stage1_0[depth_0 * _S36 + _S45], sum_0);
            depth_0 = depth_3;
        }
        stage0_0[element_0] = sum_0;
        element_0 = element_0 + u32(64);
    }
    workgroupBarrier();
    element_0 = local_index_0;
    for(;;)
    {
        if(element_0 < _S38)
        {
        }
        else
        {
            break;
        }
        var _S46 : u32 = element_0 / _S36;
        var _S47 : u32 = _S46 * _S36;
        var _S48 : u32 = element_0 - _S47;
        sum_0 = 0.0f;
        depth_0 = u32(0);
        for(;;)
        {
            if(depth_0 < _S36)
            {
            }
            else
            {
                break;
            }
            var depth_4 : u32 = depth_0 + u32(1);
            sum_0 = fma(stage0_0[_S47 + depth_0], transform_0[transform_index_0(_S48, depth_0)], sum_0);
            depth_0 = depth_4;
        }
        output_values_0[_S34 + element_0] = sum_0;
        element_0 = element_0 + u32(64);
    }
    return;
}
