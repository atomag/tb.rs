// Generated from Slang source `gxtb_periodic_basis.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

@binding(0) @group(0) var<uniform> dims_0 : vec4<u32>;
@binding(8) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(2) @group(0) var<storage, read> shells_0 : array<vec4<u32>>;

@binding(3) @group(0) var<storage, read> templates_0 : array<vec2<u32>>;

struct Atom_std430_0
{
    @align(16) charge_cn_0 : vec4<f32>,
    @align(16) k_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> atoms_0 : array<Atom_std430_0>;

struct Terms_std430_0
{
    @align(16) high_0 : vec4<f32>,
    @align(16) low_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read> grams_0 : array<Terms_std430_0>;

@binding(5) @group(0) var<storage, read> raw_0 : array<Terms_std430_0>;

@binding(6) @group(0) var<storage, read_write> forward_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read_write> response_0 : array<vec4<f32>>;

fn pround_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((dims_0.w))))));
}

fn psum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = pround_0(a_0 + b_0);
    var _S2 : f32 = pround_0(_S1 - a_0);
    return vec2<f32>(_S1, pround_0(pround_0(a_0 - pround_0(_S1 - _S2)) + pround_0(b_0 - _S2)));
}

fn pmul_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S3 : f32 = a_1.x;
    var _S4 : f32 = b_1.x;
    var _S5 : f32 = pround_0(_S3 * _S4);
    return psum_0(_S5, pround_0(pround_0(fma(_S3, _S4, - _S5) + _S3 * b_1.y) + a_1.y * _S4));
}

fn padd_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S6 : vec2<f32> = psum_0(a_2.x, b_2.x);
    return psum_0(_S6.x, pround_0(pround_0(_S6.y + a_2.y) + b_2.y));
}

fn psqrt_0( a_3 : vec2<f32>) -> vec2<f32>
{
    var _S7 : f32 = a_3.x;
    var _S8 : f32 = pround_0(sqrt(_S7));
    return psum_0(_S8, pround_0((fma(- _S8, _S8, _S7) + a_3.y) / (2.0f * _S8)));
}

fn pinv_0( a_4 : vec2<f32>) -> vec2<f32>
{
    var _S9 : f32 = pround_0(1.0f / a_4.x);
    var _S10 : vec2<f32> = padd_0(vec2<f32>(1.0f, 0.0f), (vec2<f32>(0) - pmul_0(a_4, vec2<f32>(_S9, 0.0f))));
    return psum_0(_S9, pround_0((_S10.x + _S10.y) * _S9));
}

fn finite_0( value_1 : vec4<f32>) -> bool
{
    var _S11 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((value_1))) & (_S11))) != _S11)));
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_basis_main( _S12 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S13 : u32 = id_0.x + id_0.y * _S12.grid_0.x * u32(64);
    var _S14 : bool;
    if(_S13 >= (dims_0.x))
    {
        _S14 = true;
    }
    else
    {
        var _S15 : u32 = atomicLoad(&(status_0[i32(0)]));
        _S14 = _S15 != u32(0);
    }
    if(_S14)
    {
        return;
    }
    var _S16 : vec4<u32> = shells_0[_S13];
    var _S17 : vec2<u32> = templates_0[_S13];
    var _S18 : Atom_std430_0 = atoms_0[_S16.w];
    var _S19 : f32 = _S18.charge_cn_0.x;
    var _S20 : f32 = _S18.charge_cn_0.y;
    var _S21 : vec2<f32> = vec2<f32>(_S18.k_0.x * (_S19 - _S18.k_0.y * _S19 * _S19) + _S18.k_0.z * (sqrt(_S20 + 9.999999960041972e-13f) - 9.99999997475242708e-07f) + _S18.k_0.w * _S20 * _S18.charge_cn_0.z, 0.0f);
    var _S22 : Terms_std430_0 = grams_0[_S17.y];
    var _S23 : vec2<f32> = vec2<f32>(_S22.high_0.y, _S22.low_0.y);
    var _S24 : vec2<f32> = padd_0(_S23, pmul_0(_S21, vec2<f32>(_S22.high_0.z, _S22.low_0.z)));
    var _S25 : vec2<f32> = padd_0(vec2<f32>(_S22.high_0.x, _S22.low_0.x), pmul_0(_S21, padd_0(_S23, _S24)));
    if(!((_S25.x) > 0.0f))
    {
        var _S26 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    var _S27 : vec2<f32> = pinv_0(psqrt_0(_S25));
    var _S28 : vec2<f32> = (vec2<f32>(0) - pmul_0(_S27, pmul_0(_S24, pinv_0(_S25))));
    var offset_0 : u32 = u32(0);
    for(;;)
    {
        if(offset_0 < (_S16.y))
        {
        }
        else
        {
            break;
        }
        var _S29 : Terms_std430_0 = raw_0[_S17.x + offset_0];
        var _S30 : vec2<f32> = vec2<f32>(_S29.high_0.z, _S29.low_0.z);
        var _S31 : vec2<f32> = padd_0(vec2<f32>(_S29.high_0.y, _S29.low_0.y), pmul_0(_S21, _S30));
        var _S32 : vec2<f32> = pmul_0(_S27, _S31);
        var _S33 : vec2<f32> = padd_0(pmul_0(_S28, _S31), pmul_0(_S27, _S30));
        if(!finite_0(vec4<f32>(_S32, _S33)))
        {
            var _S34 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        var _S35 : u32 = _S16.x + offset_0;
        var _S36 : f32 = _S29.high_0.x;
        var _S37 : f32 = _S32.x;
        forward_0[_S35] = vec4<f32>(_S36, _S37, _S29.low_0.x, _S32.y);
        response_0[_S35] = vec4<f32>(_S36, _S37, _S33.x, 0.0f);
        offset_0 = offset_0 + u32(1);
    }
    return;
}
