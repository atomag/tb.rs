// Generated from Slang source `electronic.slang`, entry `scc_potential_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ElectronicParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) atomCount_0 : u32,
    @align(8) potentialCount_0 : u32,
    @align(4) elementCount_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : ElectronicParams_std140_0;
@binding(6) @group(0) var<storage, read> chargeInput_0 : array<f32>;

@binding(7) @group(0) var<storage, read> localPotentialCoefficients_0 : array<vec4<f32>>;

@binding(5) @group(0) var<storage, read> responseKernel_0 : array<f32>;

@binding(15) @group(0) var<storage, read_write> potentialOutput_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn scc_potential_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var row_0 : u32 = dispatchThreadID_0.x;
    if(row_0 >= (params_0.potentialCount_0))
    {
        return;
    }
    var q_0 : f32 = chargeInput_0[row_0];
    var coefficients_0 : vec4<f32> = localPotentialCoefficients_0[row_0];
    var value_0 : f32 = coefficients_0.x + coefficients_0.y * q_0 * q_0 + coefficients_0.z * q_0 * q_0 * q_0;
    var col_0 : u32 = u32(0);
    for(;;)
    {
        if(col_0 < (params_0.potentialCount_0))
        {
        }
        else
        {
            break;
        }
        var _S1 : f32 = fma(responseKernel_0[row_0 * params_0.potentialCount_0 + col_0], chargeInput_0[col_0], value_0);
        var col_1 : u32 = col_0 + u32(1);
        value_0 = _S1;
        col_0 = col_1;
    }
    potentialOutput_0[row_0] = value_0;
    return;
}
