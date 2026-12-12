// Finalize the last physical spin channel and its complete SCF Fock.
// Each upper invocation completes one canonical pair after its own raw store.
struct KfockParams
{
    uint n;
    uint shell_count;
    uint atom_count;
    uint nspin;
    float spin_scale;
    float r0;
    float r1;
    float r2;
};

[[vk::binding(0, 0)]] ConstantBuffer<KfockParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> sandwiched_density_terms;
[[vk::binding(2, 0)]] StructuredBuffer<float> source_overlap;
[[vk::binding(3, 0)]] StructuredBuffer<float> overlap;
[[vk::binding(4, 0)]] StructuredBuffer<float4> onsite_vectors;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> kfock;
[[vk::binding(6, 0)]] StructuredBuffer<float> base_fock;
[[vk::binding(7, 0)]] StructuredBuffer<uint> ao_to_shell;
[[vk::binding(8, 0)]] StructuredBuffer<float> scalar_response;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> combined_fock;

float raw_value(uint row, uint col)
{
    let i = row * params.n + col;
    var v = sandwiched_density_terms[i] + source_overlap[i] + 0.5 * onsite_vectors[row].y * overlap[i];
    if (row == col)
    {
        v = v + 0.25 * onsite_vectors[row].z;
    }
    return v;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_finalize_complete_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let index = (group.x + group.y * 65535u) * 64u + lane;
    let square = params.n * params.n;
    if (index >= square)
    {
        return;
    }
    let row = index / params.n;
    let col = index - row * params.n;
    let forward = raw_value(row, col);
    float raw = (float)0;
    if (row == col)
    {
        raw = -0.5 * params.spin_scale * forward;
    }
    else
    {
        let reverse = raw_value(col, row);
        raw = -0.25 * params.spin_scale * (forward + reverse);
    }
    // Preserve each physical raw entry: native contraction can leave different
    // low bits in its two orientations, and the energy consumer uses both.
    kfock[index] = raw;
    if (row > col)
    {
        return;
    }

    // One upper invocation owns both complete entries and reloads its own
    // stored raw entry. No invocation reads another invocation's raw output.
    let canonical_row = min(row, col);
    let canonical_col = max(row, col);
    let canonical_index = canonical_row * params.n + canonical_col;
    let row_shell = ao_to_shell[canonical_row];
    let col_shell = ao_to_shell[canonical_col];
    let lowering =
        0.5 * overlap[canonical_index] * (scalar_response[row_shell] + scalar_response[col_shell]);
    // Keep the original combine expression and its f32 store/load boundary.
    let complete = base_fock[canonical_index] + kfock[canonical_index] - lowering;
    combined_fock[index] = complete;
    if (row != col)
    {
        combined_fock[col * params.n + row] = complete;
    }
}
