// Canonical direct WGSL source: gxtb_diatomic_scaled_overlap_main.wgsl
// g-xTB SI Sec. 1.3, Eqs. 29-38: diatomic-frame overlap transformation.
// The d-column permutation preserves the separately named released g-xTB
// accumulation boundary pinned by component_boundary/mno2_diat_trafo_dd.json.

const MAX_DIMENSION: u32 = 16u;
const MAX_VALUES: u32 = 256u;

struct DiatomicParams {
    block_count: u32,
    value_count: u32,
    reserved0: u32,
    reserved1: u32,
};

struct DiatomicBlock {
    // packed offset, row dimension, column dimension, maximum dimension
    offset_dimensions: vec4<u32>,
    // row shell count, column shell count, reserved, reserved
    shell_counts: vec4<u32>,
    // displacement xyz and sigma scale
    displacement_sigma: vec4<f32>,
    // pi scale, delta scale, reserved, reserved
    pi_delta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: DiatomicParams;
@group(0) @binding(1) var<storage, read> blocks: array<DiatomicBlock>;
@group(0) @binding(2) var<storage, read> input_values: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_values: array<f32>;

var<workgroup> transform: array<f32, 256>;
var<workgroup> stage0: array<f32, 256>;
var<workgroup> stage1: array<f32, 256>;

fn transform_index(row: u32, col: u32) -> u32 {
    return row * MAX_DIMENSION + col;
}

fn set_transform(row: u32, col: u32, value: f32) {
    transform[transform_index(row, col)] = value;
}

fn build_released_gxtb_transform(
    shell_count: u32,
    maximum_dimension: u32,
    displacement: vec3<f32>,
) {
    set_transform(0u, 0u, 1.0);
    if shell_count == 1u {
        return;
    }

    let length = sqrt(dot(displacement, displacement));
    let normalized = displacement / length;
    var cost = normalized.z;
    var sint = 0.0;
    var cosp = 1.0;
    var sinp = 0.0;
    // Exact axial geometry must be classified before testing the rounded
    // normalized cosine. WGSL sqrt/division allow an ulp error, so z/sqrt(z*z)
    // can differ from +/-1 even with x=y=0 (caffeine-8's 7 Angstrom translation).
    // The existing tblite harmonic-transform polar gauge is cos(phi)=1.
    if displacement.x == 0.0 && displacement.y == 0.0 {
        cost = sign(displacement.z);
    } else if abs(cost) == 1.0 {
        sint = 0.0;
        cosp = 1.0;
        sinp = 0.0;
    } else if abs(cost) == 0.0 {
        sint = 1.0;
        cosp = normalized.x;
        sinp = normalized.y;
    } else {
        sint = sqrt(fma(normalized.x, normalized.x, normalized.y * normalized.y));
        cosp = normalized.x / sint;
        sinp = normalized.y / sint;
    }

    set_transform(3u, 2u, sint * cosp);
    set_transform(1u, 2u, sint * sinp);
    set_transform(2u, 2u, cost);
    set_transform(3u, 3u, cost * cosp);
    set_transform(1u, 3u, cost * sinp);
    set_transform(2u, 3u, -sint);
    set_transform(3u, 1u, -sinp);
    set_transform(1u, 1u, cosp);

    if shell_count >= 3u {
        let cos2t = cost * cost - sint * sint;
        let sin2t = 2.0 * sint * cost;
        let cos2p = cosp * cosp - sinp * sinp;
        let sin2p = 2.0 * sinp * cosp;
        let sqrt3 = sqrt(3.0);
        let dxy = 4u;
        let dyz = 5u;
        let dz2 = 6u;
        let dxz = 7u;
        let dx2y2 = 8u;

        set_transform(dz2, dz2, 0.5 * (3.0 * cost * cost - 1.0));
        set_transform(dxz, dz2, 0.5 * sqrt3 * sin2t * cosp);
        set_transform(dyz, dz2, 0.5 * sqrt3 * sin2t * sinp);
        set_transform(dx2y2, dz2, 0.5 * sqrt3 * sint * sint * cos2p);
        set_transform(dxy, dz2, 0.5 * sqrt3 * sint * sint * sin2p);

        set_transform(dz2, dxz, -0.5 * sqrt3 * sin2t);
        set_transform(dxz, dxz, cos2t * cosp);
        set_transform(dyz, dxz, cos2t * sinp);
        set_transform(dx2y2, dxz, 0.5 * sin2t * cos2p);
        set_transform(dxy, dxz, 0.5 * sin2t * sin2p);

        set_transform(dxz, dyz, -cost * sinp);
        set_transform(dyz, dyz, cost * cosp);
        set_transform(dx2y2, dyz, -sint * sin2p);
        set_transform(dxy, dyz, sint * cos2p);

        set_transform(dz2, dx2y2, 0.5 * sqrt3 * sint * sint);
        set_transform(dxz, dx2y2, -0.5 * sin2t * cosp);
        set_transform(dyz, dx2y2, -0.5 * sin2t * sinp);
        set_transform(dx2y2, dx2y2, 0.5 * (1.0 + cost * cost) * cos2p);
        set_transform(dxy, dx2y2, 0.5 * (1.0 + cost * cost) * sin2p);

        set_transform(dxz, dxy, sint * sinp);
        set_transform(dyz, dxy, -sint * cosp);
        set_transform(dx2y2, dxy, -cost * sin2p);
        set_transform(dxy, dxy, cost * cos2p);
    }

    if shell_count >= 4u {
        var harmonic = 9u;
        while harmonic < 16u {
            set_transform(harmonic, harmonic, 1.0);
            harmonic += 1u;
        }
    }

    if shell_count >= 3u {
        var row = 0u;
        while row < maximum_dimension {
            let lhs_index = transform_index(row, 4u);
            let rhs_index = transform_index(row, 8u);
            let temporary = transform[lhs_index];
            transform[lhs_index] = transform[rhs_index];
            transform[rhs_index] = temporary;
            row += 1u;
        }
    }
}

fn diatomic_element_scale(
    row: u32,
    col: u32,
    row_shell_count: u32,
    col_shell_count: u32,
    scales: vec3<f32>,
) -> f32 {
    let sigma = (row == 0u && col == 0u)
        || (row_shell_count > 1u && row == 2u && col == 0u)
        || (col_shell_count > 1u && row == 0u && col == 2u)
        || (row_shell_count > 1u && col_shell_count > 1u && row == 2u && col == 2u)
        || (row_shell_count > 2u && col_shell_count > 1u && row == 6u && col == 2u)
        || (row_shell_count > 1u && col_shell_count > 2u && row == 2u && col == 6u)
        || (row_shell_count > 2u && row == 6u && col == 0u)
        || (col_shell_count > 2u && row == 0u && col == 6u)
        || (row_shell_count > 2u && col_shell_count > 2u && row == 6u && col == 6u);
    if sigma {
        return scales.x;
    }

    let pi = (row_shell_count > 1u
        && col_shell_count > 1u
        && ((row == 3u && col == 3u) || (row == 1u && col == 1u)))
        || (row_shell_count > 2u
            && col_shell_count > 1u
            && ((row == 7u && col == 3u) || (row == 5u && col == 1u)))
        || (row_shell_count > 1u
            && col_shell_count > 2u
            && ((row == 3u && col == 7u) || (row == 1u && col == 5u)))
        || (row_shell_count > 2u
            && col_shell_count > 2u
            && ((row == 7u && col == 7u) || (row == 5u && col == 5u)));
    if pi {
        return scales.y;
    }

    let delta = row_shell_count > 2u
        && col_shell_count > 2u
        && ((row == 8u && col == 8u) || (row == 4u && col == 4u));
    if delta {
        return scales.z;
    }
    return 1.0;
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_diatomic_scaled_overlap_main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let block_index = workgroup_id.x + workgroup_id.y * 65535u;
    if block_index >= params.block_count {
        return;
    }
    let block = blocks[block_index];
    let offset = block.offset_dimensions.x;
    let row_dimension = block.offset_dimensions.y;
    let col_dimension = block.offset_dimensions.z;
    let maximum_dimension = block.offset_dimensions.w;
    let element_count = row_dimension * col_dimension;

    var initialization_index = local_index;
    while initialization_index < MAX_VALUES {
        transform[initialization_index] = 0.0;
        stage0[initialization_index] = 0.0;
        stage1[initialization_index] = 0.0;
        initialization_index += 64u;
    }
    workgroupBarrier();

    if local_index == 0u {
        build_released_gxtb_transform(
            max(block.shell_counts.x, block.shell_counts.y),
            maximum_dimension,
            block.displacement_sigma.xyz,
        );
    }
    workgroupBarrier();

    var element = local_index;
    while element < element_count {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        var sum = 0.0;
        var depth = 0u;
        while depth < row_dimension {
            sum = fma(
                transform[transform_index(depth, row)],
                input_values[offset + depth * col_dimension + col],
                sum,
            );
            depth += 1u;
        }
        stage0[element] = sum;
        element += 64u;
    }
    workgroupBarrier();

    element = local_index;
    while element < element_count {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        var sum = 0.0;
        var depth = 0u;
        while depth < col_dimension {
            sum = fma(
                stage0[row * col_dimension + depth],
                transform[transform_index(depth, col)],
                sum,
            );
            depth += 1u;
        }
        let scales = vec3<f32>(
            block.displacement_sigma.w,
            block.pi_delta.x,
            block.pi_delta.y,
        );
        stage1[element] = sum * diatomic_element_scale(
            row,
            col,
            block.shell_counts.x,
            block.shell_counts.y,
            scales,
        );
        element += 64u;
    }
    workgroupBarrier();

    element = local_index;
    while element < element_count {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        var sum = 0.0;
        var depth = 0u;
        while depth < row_dimension {
            sum = fma(
                transform[transform_index(row, depth)],
                stage1[depth * col_dimension + col],
                sum,
            );
            depth += 1u;
        }
        stage0[element] = sum;
        element += 64u;
    }
    workgroupBarrier();

    element = local_index;
    while element < element_count {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        var sum = 0.0;
        var depth = 0u;
        while depth < col_dimension {
            sum = fma(
                stage0[row * col_dimension + depth],
                transform[transform_index(col, depth)],
                sum,
            );
            depth += 1u;
        }
        output_values[offset + element] = sum;
        element += 64u;
    }
}
