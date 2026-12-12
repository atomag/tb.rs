// Generated from Slang source `gxtb_periodic_basis.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

@binding(0) @group(0) var<uniform> dims_0 : vec4<u32>;
struct Terms_std430_0
{
    @align(16) high_0 : vec4<f32>,
    @align(16) low_0 : vec4<f32>,
};

@binding(5) @group(0) var<storage, read> raw_0 : array<Terms_std430_0>;

@binding(12) @group(0) var<storage, read_write> bounds_0 : array<vec4<f32>>;

@binding(2) @group(0) var<storage, read> shells_0 : array<vec4<u32>>;

@binding(13) @group(0) var<storage, read_write> repulsion_0 : array<vec4<u32>>;

@binding(8) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(9) @group(0) var<storage, read_write> normalized_0 : array<Terms_std430_0>;

@binding(10) @group(0) var<storage, read_write> scaled_0 : array<Terms_std430_0>;

@binding(11) @group(0) var<storage, read_write> moments_0 : array<Terms_std430_0>;

@binding(7) @group(0) var<storage, read_write> response_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> templates_0 : array<vec2<u32>>;

struct Atom_std430_0
{
    @align(16) charge_cn_0 : vec4<f32>,
    @align(16) k_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> atoms_0 : array<Atom_std430_0>;

@binding(4) @group(0) var<storage, read> grams_0 : array<Terms_std430_0>;

@binding(6) @group(0) var<storage, read_write> forward_0 : array<vec4<f32>>;

fn smaller_0( a_0 : vec2<f32>,  b_0 : vec2<f32>) -> vec2<f32>
{
    var _S1 : f32 = a_0.x;
    var _S2 : f32 = b_0.x;
    var _S3 : bool;
    if(_S1 < _S2)
    {
        _S3 = true;
    }
    else
    {
        if(_S1 == _S2)
        {
            _S3 = (a_0.y) < (b_0.y);
        }
        else
        {
            _S3 = false;
        }
    }
    return select(b_0, a_0, _S3);
}

fn pround_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((dims_0.w))))));
}

fn psum_0( a_1 : f32,  b_1 : f32) -> vec2<f32>
{
    var _S4 : f32 = pround_0(a_1 + b_1);
    var _S5 : f32 = pround_0(_S4 - a_1);
    return vec2<f32>(_S4, pround_0(pround_0(a_1 - pround_0(_S4 - _S5)) + pround_0(b_1 - _S5)));
}

fn pmul_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S6 : f32 = a_2.x;
    var _S7 : f32 = b_2.x;
    var _S8 : f32 = pround_0(_S6 * _S7);
    return psum_0(_S8, pround_0(pround_0(fma(_S6, _S7, - _S8) + _S6 * b_2.y) + a_2.y * _S7));
}

fn padd_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    var _S9 : vec2<f32> = psum_0(a_3.x, b_3.x);
    return psum_0(_S9.x, pround_0(pround_0(_S9.y + a_3.y) + b_3.y));
}

fn pinv_0( a_4 : vec2<f32>) -> vec2<f32>
{
    var _S10 : f32 = pround_0(1.0f / a_4.x);
    var _S11 : vec2<f32> = padd_0(vec2<f32>(1.0f, 0.0f), (vec2<f32>(0) - pmul_0(a_4, vec2<f32>(_S10, 0.0f))));
    return psum_0(_S10, pround_0((_S11.x + _S11.y) * _S10));
}

fn support_0( minimum_0 : vec2<f32>,  cutoff_0 : f32) -> vec4<f32>
{
    var _S12 : vec2<f32> = smaller_0(vec2<f32>(1600.0f, 0.0f), pmul_0(vec2<f32>(2.0f * cutoff_0, 0.0f), pinv_0(minimum_0)));
    var _S13 : f32 = _S12.x;
    var power_0 : u32 = ((bitcast<u32>((_S13))) & (u32(2139095040)));
    var _S14 : bool;
    if(_S13 == (bitcast<f32>((power_0))))
    {
        _S14 = (_S12.y) < 0.0f;
    }
    else
    {
        _S14 = false;
    }
    var power_1 : u32;
    if(_S14)
    {
        power_1 = power_0 - u32(8388608);
    }
    else
    {
        power_1 = power_0;
    }
    return vec4<f32>(_S12, (bitcast<f32>((power_1 - u32(436207616)))), 0.0f);
}

fn psqrt_0( a_5 : vec2<f32>) -> vec2<f32>
{
    var _S15 : f32 = a_5.x;
    var _S16 : f32 = pround_0(sqrt(_S15));
    return psum_0(_S16, pround_0((fma(- _S16, _S16, _S15) + a_5.y) / (2.0f * _S16)));
}

fn radial_power_0( x_0 : vec2<f32>,  l_0 : u32) -> vec2<f32>
{
    var power_2 : vec2<f32> = pmul_0(x_0, psqrt_0(x_0));
    var i_0 : u32 = u32(0);
    for(;;)
    {
        if(i_0 < l_0)
        {
        }
        else
        {
            break;
        }
        var _S17 : vec2<f32> = pmul_0(power_2, x_0);
        var _S18 : u32 = i_0 + u32(1);
        power_2 = _S17;
        i_0 = _S18;
    }
    return power_2;
}

fn overlap_factor_0( l_1 : u32) -> vec2<f32>
{
    return pmul_0(vec2<f32>(5.56832790374755859f, 9.30841466129095352e-08f), vec2<f32>(vec4<f32>(1.0f, 0.5f, 0.75f, 1.875f)[l_1], 0.0f));
}

fn primitive_norm_0( exponent_0 : vec2<f32>,  l_2 : u32) -> vec2<f32>
{
    return psqrt_0(pmul_0(radial_power_0(vec2<f32>(2.0f) * exponent_0, l_2), pinv_0(overlap_factor_0(l_2))));
}

fn finite_0( value_1 : vec4<f32>) -> bool
{
    var _S19 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((value_1))) & (_S19))) != _S19)));
}

struct Terms_0
{
     high_0 : vec4<f32>,
     low_0 : vec4<f32>,
};

fn Terms_x24init_0( high_1 : vec4<f32>,  low_1 : vec4<f32>) -> Terms_0
{
    var _S20 : Terms_0;
    _S20.high_0 = high_1;
    _S20.low_0 = low_1;
    return _S20;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_basis_templates_main( _S21 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S22 : u32 = id_0.x + id_0.y * _S21.grid_0.x * u32(64);
    var _S23 : vec4<u32> = dims_0;
    if(_S22 >= (dims_0.x))
    {
        return;
    }
    var cc_0 : vec2<f32>;
    var cd_0 : vec2<f32>;
    var i_1 : u32;
    if(_S22 == u32(0))
    {
        const minimum_1 : vec2<f32> = vec2<f32>(3.4028234663852886e+38f, 0.0f);
        cc_0 = minimum_1;
        cd_0 = minimum_1;
        i_1 = u32(0);
        for(;;)
        {
            if(i_1 < (_S23.y))
            {
            }
            else
            {
                break;
            }
            var _S24 : Terms_std430_0 = raw_0[i_1];
            var _S25 : vec2<f32> = vec2<f32>(_S24.high_0.x, _S24.low_0.x);
            var _S26 : vec2<f32> = smaller_0(cc_0, _S25);
            var _S27 : vec2<f32> = smaller_0(cd_0, pmul_0(_S25, vec2<f32>(_S24.high_0.w, _S24.low_0.w)));
            var _S28 : u32 = i_1 + u32(1);
            cc_0 = _S26;
            cd_0 = _S27;
            i_1 = _S28;
        }
        bounds_0[i32(0)] = support_0(cc_0, (bitcast<f32>((_S23.z))));
        bounds_0[i32(1)] = support_0(cd_0, (bitcast<f32>((shells_0[i32(0)].w))));
        var _S29 : vec2<f32> = (bitcast<vec2<f32>>((repulsion_0[i32(1)].xy)));
        repulsion_0[i32(1)] = vec4<u32>((bitcast<vec2<u32>>((pmul_0(_S29, _S29)))), u32(1), u32(0));
    }
    var _S30 : vec4<u32> = shells_0[_S22];
    var _S31 : u32 = _S30.x;
    var _S32 : Terms_std430_0 = raw_0[_S31];
    var _S33 : vec2<f32> = vec2<f32>(_S32.high_0.w, _S32.low_0.w);
    var _S34 : u32 = _S30.z;
    var _S35 : vec2<f32> = psqrt_0(radial_power_0(_S33, _S34));
    var _S36 : vec2<f32> = overlap_factor_0(_S34);
    var _S37 : vec2<f32> = vec2<f32>(0.0f);
    cc_0 = _S37;
    cd_0 = _S37;
    var dd_0 : vec2<f32> = _S37;
    i_1 = _S31;
    for(;;)
    {
        if(i_1 < (_S31 + _S30.y))
        {
        }
        else
        {
            break;
        }
        var _S38 : Terms_std430_0 = raw_0[i_1];
        var _S39 : f32 = _S38.high_0.x;
        var _S40 : f32 = _S38.low_0.x;
        var _S41 : vec2<f32> = vec2<f32>(_S39, _S40);
        var _S42 : vec2<f32> = vec2<f32>(_S38.high_0.y, _S38.low_0.y);
        var _S43 : vec2<f32> = vec2<f32>(_S38.high_0.z, _S38.low_0.z);
        var _S44 : vec2<f32> = primitive_norm_0(_S41, _S34);
        var _S45 : vec2<f32> = pmul_0(_S42, _S44);
        var _S46 : vec2<f32> = pmul_0(_S43, _S44);
        var _S47 : vec2<f32> = pmul_0(_S41, _S33);
        var _S48 : vec2<f32> = pmul_0(_S45, _S35);
        var _S49 : vec2<f32> = pmul_0(_S46, _S35);
        var _S50 : bool;
        if(_S39 > 0.0f)
        {
            _S50 = (_S47.x) > 0.0f;
        }
        else
        {
            _S50 = false;
        }
        var _S51 : bool;
        if(!_S50)
        {
            _S51 = true;
        }
        else
        {
            _S51 = !finite_0(vec4<f32>(_S45, _S46));
        }
        var _S52 : bool;
        if(_S51)
        {
            _S52 = true;
        }
        else
        {
            _S52 = !finite_0(vec4<f32>(_S48, _S49));
        }
        if(_S52)
        {
            var _S53 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        var _S54 : Terms_0 = Terms_x24init_0(vec4<f32>(_S39, _S45.x, _S46.x, 0.0f), vec4<f32>(_S40, _S45.y, _S46.y, 0.0f));
        normalized_0[i_1].high_0 = _S54.high_0;
        normalized_0[i_1].low_0 = _S54.low_0;
        var _S55 : Terms_0 = Terms_x24init_0(vec4<f32>(_S47.x, _S48.x, _S49.x, 0.0f), vec4<f32>(_S47.y, _S48.y, _S49.y, 0.0f));
        scaled_0[i_1].high_0 = _S55.high_0;
        scaled_0[i_1].low_0 = _S55.low_0;
        var _S56 : vec2<f32> = padd_0(cd_0, pmul_0(_S42, _S43));
        var _S57 : vec2<f32> = padd_0(dd_0, pmul_0(_S43, _S43));
        cc_0 = padd_0(cc_0, pmul_0(_S42, _S42));
        cd_0 = _S56;
        dd_0 = _S57;
        var j_0 : u32 = _S31;
        for(;;)
        {
            if(j_0 < i_1)
            {
            }
            else
            {
                break;
            }
            var _S58 : vec2<f32> = pmul_0(_S36, pinv_0(radial_power_0(padd_0(_S41, vec2<f32>(normalized_0[j_0].high_0.x, normalized_0[j_0].low_0.x)), _S34)));
            var _S59 : vec2<f32> = vec2<f32>(normalized_0[j_0].high_0.y, normalized_0[j_0].low_0.y);
            var _S60 : vec2<f32> = vec2<f32>(normalized_0[j_0].high_0.z, normalized_0[j_0].low_0.z);
            var _S61 : vec2<f32> = vec2<f32>(2.0f) * _S58;
            var _S62 : vec2<f32> = padd_0(cc_0, pmul_0(pmul_0(_S61, _S45), _S59));
            var _S63 : vec2<f32> = padd_0(cd_0, pmul_0(_S58, padd_0(pmul_0(_S45, _S60), pmul_0(_S46, _S59))));
            var _S64 : vec2<f32> = padd_0(dd_0, pmul_0(pmul_0(_S61, _S46), _S60));
            var _S65 : u32 = j_0 + u32(1);
            cc_0 = _S62;
            cd_0 = _S63;
            dd_0 = _S64;
            j_0 = _S65;
        }
        i_1 = i_1 + u32(1);
    }
    var _S66 : Terms_0 = Terms_x24init_0(vec4<f32>(cc_0.x, cd_0.x, dd_0.x, 0.0f), vec4<f32>(cc_0.y, cd_0.y, dd_0.y, 0.0f));
    moments_0[_S22].high_0 = _S66.high_0;
    moments_0[_S22].low_0 = _S66.low_0;
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_acp_templates_main( _S67 : computeInput_1, @builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var _S68 : u32 = id_1.x + id_1.y * _S67.grid_1.x * u32(64);
    var _S69 : vec4<u32> = dims_0;
    if(_S68 >= (dims_0.x))
    {
        return;
    }
    var _S70 : vec4<u32> = shells_0[_S69.y + _S68];
    var _S71 : u32 = _S70.x;
    var _S72 : vec2<f32> = response_0[_S71].xy;
    var _S73 : vec2<f32> = primitive_norm_0(_S72, _S70.z);
    var _S74 : f32 = _S72.x;
    var _S75 : bool;
    if(!(_S74 > 0.0f))
    {
        _S75 = true;
    }
    else
    {
        _S75 = !finite_0(vec4<f32>(_S72, _S73));
    }
    if(_S75)
    {
        var _S76 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    response_0[_S71] = vec4<f32>(_S74, _S73.x, 0.0f, 0.0f);
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_basis_main( _S77 : computeInput_2, @builtin(global_invocation_id) id_2 : vec3<u32>)
{
    var _S78 : u32 = id_2.x + id_2.y * _S77.grid_2.x * u32(64);
    var _S79 : vec4<u32> = dims_0;
    var _S80 : bool;
    if(_S78 >= (dims_0.x))
    {
        _S80 = true;
    }
    else
    {
        var _S81 : u32 = atomicLoad(&(status_0[i32(0)]));
        _S80 = _S81 != u32(0);
    }
    if(_S80)
    {
        return;
    }
    var _S82 : vec4<u32> = shells_0[_S78];
    var _S83 : vec2<u32> = templates_0[_S78];
    var _S84 : Atom_std430_0 = atoms_0[_S82.w];
    var q_0 : vec2<f32> = vec2<f32>(_S84.charge_cn_0.w, 0.0f);
    if((_S79.y) == u32(0))
    {
        var _S85 : f32 = _S84.charge_cn_0.x;
        var _S86 : f32 = _S84.charge_cn_0.y;
        q_0[i32(0)] = _S84.k_0.x * (_S85 - _S84.k_0.y * _S85 * _S85) + _S84.k_0.z * (sqrt(_S86 + 9.999999960041972e-13f) - 9.99999997475242708e-07f) + _S84.k_0.w * _S86 * _S84.charge_cn_0.z;
    }
    var _S87 : Terms_std430_0 = grams_0[_S83.y];
    var _S88 : vec2<f32> = vec2<f32>(_S87.high_0.y, _S87.low_0.y);
    var _S89 : vec2<f32> = padd_0(_S88, pmul_0(q_0, vec2<f32>(_S87.high_0.z, _S87.low_0.z)));
    var _S90 : vec2<f32> = padd_0(vec2<f32>(_S87.high_0.x, _S87.low_0.x), pmul_0(q_0, padd_0(_S88, _S89)));
    if(!((_S90.x) > 0.0f))
    {
        var _S91 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    var _S92 : vec2<f32> = pinv_0(psqrt_0(_S90));
    var _S93 : vec2<f32> = (vec2<f32>(0) - pmul_0(_S92, pmul_0(_S89, pinv_0(_S90))));
    var offset_0 : u32 = u32(0);
    for(;;)
    {
        if(offset_0 < (_S82.y))
        {
        }
        else
        {
            break;
        }
        var _S94 : Terms_std430_0 = raw_0[_S83.x + offset_0];
        var _S95 : vec2<f32> = vec2<f32>(_S94.high_0.z, _S94.low_0.z);
        var _S96 : vec2<f32> = padd_0(vec2<f32>(_S94.high_0.y, _S94.low_0.y), pmul_0(q_0, _S95));
        var _S97 : vec2<f32> = pmul_0(_S92, _S96);
        var _S98 : vec2<f32> = padd_0(pmul_0(_S93, _S96), pmul_0(_S92, _S95));
        if(!finite_0(vec4<f32>(_S97, _S98)))
        {
            var _S99 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        var _S100 : u32 = _S82.x + offset_0;
        var _S101 : f32 = _S94.high_0.x;
        var _S102 : f32 = _S97.x;
        forward_0[_S100] = vec4<f32>(_S101, _S102, _S94.low_0.x, _S97.y);
        response_0[_S100] = vec4<f32>(_S101, _S102, _S98.x, 0.0f);
        offset_0 = offset_0 + u32(1);
    }
    return;
}
