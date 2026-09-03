struct Params {
    vector_len: u32,
    max_vectors: u32,
    first_history_cycle: u32,
    start_cycle: u32,
    simple_damping: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
};

struct State {
    cycle: u32,
    history_len: u32,
    head: u32,
    flags: u32,
    error_rmsd: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> state: State;
@group(0) @binding(2) var<storage, read_write> current_fock: array<f32>;
@group(0) @binding(3) var<storage, read_write> previous_mixed_fock: array<f32>;
@group(0) @binding(4) var<storage, read_write> latest_error: array<f32>;
@group(0) @binding(5) var<storage, read_write> raw_history: array<f32>;
@group(0) @binding(6) var<storage, read_write> error_history: array<f32>;
@group(0) @binding(7) var<storage, read_write> coefficients: array<f32>;

var<workgroup> reduction: array<f32, 256>;
var<workgroup> augmented: array<f32, 64>;
var<workgroup> rhs: array<f32, 8>;
var<workgroup> solved_coefficients: array<f32, 7>;
var<workgroup> one_based_cycle_shared: u32;
var<workgroup> history_len_shared: u32;
var<workgroup> history_head_shared: u32;
var<workgroup> history_destination_shared: u32;
var<workgroup> commit_history_shared: u32;
var<workgroup> solve_ok_shared: u32;

fn physical_history_index(logical: u32) -> u32 {
    return (history_head_shared + logical) % params.max_vectors;
}

@compute @workgroup_size(256)
fn resident_fock_diis_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    if (lane == 0u) {
        one_based_cycle_shared = state.cycle + 1u;
        history_len_shared = state.history_len;
        history_head_shared = state.head;
        history_destination_shared = 0u;
        commit_history_shared = 0u;
        solve_ok_shared = 1u;
        state.flags = 0u;
        for (var i = 0u; i < 7u; i = i + 1u) {
            solved_coefficients[i] = 0.0;
            coefficients[i] = 0.0;
        }
        if (one_based_cycle_shared >= params.first_history_cycle) {
            commit_history_shared = 1u;
            if (history_len_shared < params.max_vectors) {
                history_destination_shared =
                    (history_head_shared + history_len_shared) % params.max_vectors;
                history_len_shared = history_len_shared + 1u;
            } else {
                history_destination_shared = history_head_shared;
                history_head_shared = (history_head_shared + 1u) % params.max_vectors;
            }
            state.history_len = history_len_shared;
            state.head = history_head_shared;
        }
    }
    workgroupBarrier();

    if (one_based_cycle_shared == 1u) {
        var index = lane;
        loop {
            if (index >= params.vector_len) {
                break;
            }
            let value = current_fock[index];
            previous_mixed_fock[index] = value;
            latest_error[index] = 0.0;
            index = index + 256u;
        }
        reduction[lane] = 0.0;
        workgroupBarrier();
        if (lane == 0u) {
            state.error_rmsd = 0.0;
            state.cycle = one_based_cycle_shared;
        }
        return;
    }

    var local_error_square = 0.0;
    var element = lane;
    loop {
        if (element >= params.vector_len) {
            break;
        }
        let error = current_fock[element] - previous_mixed_fock[element];
        latest_error[element] = error;
        local_error_square = error * error + local_error_square;
        if (commit_history_shared != 0u) {
            let history_offset = history_destination_shared * params.vector_len + element;
            raw_history[history_offset] = current_fock[element];
            error_history[history_offset] = error;
        }
        element = element + 256u;
    }
    reduction[lane] = local_error_square;
    storageBarrier();
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            reduction[lane] = reduction[lane] + reduction[lane + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lane == 0u) {
        state.error_rmsd = sqrt(reduction[0] / f32(params.vector_len));
    }
    workgroupBarrier();

    if (one_based_cycle_shared < params.start_cycle) {
        element = lane;
        loop {
            if (element >= params.vector_len) {
                break;
            }
            let mixed = previous_mixed_fock[element]
                + params.simple_damping * latest_error[element];
            previous_mixed_fock[element] = mixed;
            current_fock[element] = mixed;
            element = element + 256u;
        }
        if (lane == 0u) {
            state.cycle = one_based_cycle_shared;
        }
        return;
    }

    let gram_extent = history_len_shared * history_len_shared;
    if (lane < gram_extent) {
        let logical_i = lane / history_len_shared;
        let logical_j = lane - logical_i * history_len_shared;
        let physical_i = physical_history_index(logical_i);
        let physical_j = physical_history_index(logical_j);
        var sum = 0.0;
        var correction = 0.0;
        var k = 0u;
        loop {
            if (k >= params.vector_len) {
                break;
            }
            let product = error_history[physical_i * params.vector_len + k]
                * error_history[physical_j * params.vector_len + k];
            let adjusted = product - correction;
            let updated = sum + adjusted;
            correction = (updated - sum) - adjusted;
            sum = updated;
            k = k + 1u;
        }
        augmented[logical_i * 8u + logical_j] = sum - correction;
    }
    workgroupBarrier();

    if (lane == 0u) {
        let dimension = history_len_shared + 1u;
        for (var row = 0u; row < 8u; row = row + 1u) {
            rhs[row] = 0.0;
            for (var col = 0u; col < 8u; col = col + 1u) {
                if (row >= history_len_shared || col >= history_len_shared) {
                    augmented[row * 8u + col] = 0.0;
                }
            }
        }
        for (var i = 0u; i < history_len_shared; i = i + 1u) {
            augmented[i * 8u + history_len_shared] = 1.0;
            augmented[history_len_shared * 8u + i] = 1.0;
        }
        rhs[history_len_shared] = 1.0;

        for (var pivot_col = 0u; pivot_col < dimension; pivot_col = pivot_col + 1u) {
            var pivot_row = pivot_col;
            var pivot_abs = abs(augmented[pivot_col * 8u + pivot_col]);
            for (var candidate = pivot_col + 1u; candidate < dimension; candidate = candidate + 1u) {
                let candidate_abs = abs(augmented[candidate * 8u + pivot_col]);
                if (candidate_abs > pivot_abs) {
                    pivot_abs = candidate_abs;
                    pivot_row = candidate;
                }
            }
            if (!(pivot_abs > 1.0e-30)) {
                solve_ok_shared = 0u;
                state.flags = 1u;
                break;
            }
            if (pivot_row != pivot_col) {
                for (var col = 0u; col < dimension; col = col + 1u) {
                    let first = pivot_col * 8u + col;
                    let second = pivot_row * 8u + col;
                    let temporary = augmented[first];
                    augmented[first] = augmented[second];
                    augmented[second] = temporary;
                }
                let rhs_temporary = rhs[pivot_col];
                rhs[pivot_col] = rhs[pivot_row];
                rhs[pivot_row] = rhs_temporary;
            }
            let diagonal = augmented[pivot_col * 8u + pivot_col];
            for (var row = pivot_col + 1u; row < dimension; row = row + 1u) {
                let factor = augmented[row * 8u + pivot_col] / diagonal;
                augmented[row * 8u + pivot_col] = 0.0;
                for (var col = pivot_col + 1u; col < dimension; col = col + 1u) {
                    augmented[row * 8u + col] = augmented[row * 8u + col]
                        - factor * augmented[pivot_col * 8u + col];
                }
                rhs[row] = rhs[row] - factor * rhs[pivot_col];
            }
        }

        if (solve_ok_shared != 0u) {
            var reverse = dimension;
            loop {
                if (reverse == 0u) {
                    break;
                }
                let row = reverse - 1u;
                var value = rhs[row];
                for (var col = row + 1u; col < dimension; col = col + 1u) {
                    value = value - augmented[row * 8u + col] * rhs[col];
                }
                rhs[row] = value / augmented[row * 8u + row];
                reverse = row;
            }
            for (var i = 0u; i < history_len_shared; i = i + 1u) {
                solved_coefficients[i] = rhs[i];
                coefficients[i] = rhs[i];
            }
        }
    }
    workgroupBarrier();

    element = lane;
    loop {
        if (element >= params.vector_len) {
            break;
        }
        var mixed = previous_mixed_fock[element]
            + params.simple_damping * latest_error[element];
        if (solve_ok_shared != 0u) {
            mixed = 0.0;
            for (var logical = 0u; logical < history_len_shared; logical = logical + 1u) {
                let physical = physical_history_index(logical);
                mixed = solved_coefficients[logical]
                    * raw_history[physical * params.vector_len + element]
                    + mixed;
            }
        }
        previous_mixed_fock[element] = mixed;
        current_fock[element] = mixed;
        element = element + 256u;
    }
    if (lane == 0u) {
        state.cycle = one_based_cycle_shared;
    }
}
