// Finalize the last physical spin channel and its complete SCF Fock.
// Each upper invocation completes one canonical pair after its own raw store.
struct KfockParams {
    n: u32, shell_count: u32, atom_count: u32, nspin: u32,
    spin_scale: f32, r0: f32, r1: f32, r2: f32,
};
@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> sandwiched_density_terms: array<f32>;
@group(0) @binding(2) var<storage, read> source_overlap: array<f32>;
@group(0) @binding(3) var<storage, read> overlap: array<f32>;
@group(0) @binding(4) var<storage, read> onsite_vectors: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> kfock: array<f32>;
@group(0) @binding(6) var<storage, read> base_fock: array<f32>;
@group(0) @binding(7) var<storage, read> ao_to_shell: array<u32>;
@group(0) @binding(8) var<storage, read> scalar_response: array<f32>;
@group(0) @binding(9) var<storage, read_write> combined_fock: array<f32>;

fn raw_value(row: u32, col: u32) -> f32 {
    let i = row * params.n + col;
    var v = sandwiched_density_terms[i] + source_overlap[i]
        + 0.5 * onsite_vectors[row].y * overlap[i];
    if row == col {
        v = v + 0.25 * onsite_vectors[row].z;
    }
    return v;
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_kfock_finalize_complete_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let index = (group.x + group.y * 65535u) * 64u + lane;
    let square = params.n * params.n;
    if index >= square {
        return;
    }
    let row = index / params.n;
    let col = index - row * params.n;
    let forward = raw_value(row, col);
    var raw: f32;
    if row == col {
        raw = -0.5 * params.spin_scale * forward;
    } else {
        let reverse = raw_value(col, row);
        raw = -0.25 * params.spin_scale * (forward + reverse);
    }
    // Preserve each physical raw entry: native contraction can leave different
    // low bits in its two orientations, and the energy consumer uses both.
    kfock[index] = raw;
    if row > col {
        return;
    }

    // One upper invocation owns both complete entries and reloads its own
    // stored raw entry. No invocation reads another invocation's raw output.
    let canonical_row = min(row, col);
    let canonical_col = max(row, col);
    let canonical_index = canonical_row * params.n + canonical_col;
    let row_shell = ao_to_shell[canonical_row];
    let col_shell = ao_to_shell[canonical_col];
    let lowering = 0.5 * overlap[canonical_index]
        * (scalar_response[row_shell] + scalar_response[col_shell]);
    // Keep the original combine expression and its f32 store/load boundary.
    let complete = base_fock[canonical_index] + kfock[canonical_index] - lowering;
    combined_fock[index] = complete;
    if row != col {
        combined_fock[col * params.n + row] = complete;
    }
}
