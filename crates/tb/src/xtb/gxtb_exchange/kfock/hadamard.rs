/// Reviewed decompiled call contract for one Hadamard helper invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockRecoveredCallContract {
    /// 1-based line in `get_kfock_call_slices.md` for this helper call.
    pub evidence_line: usize,
    pub op: GxtbKfockHadamardOp,
    pub source: Option<GxtbKfockRecoveredDescriptor>,
    pub target: Option<GxtbKfockRecoveredDescriptor>,
    pub object_slot: Option<GxtbKfockRecoveredObjectSlot>,
    /// Decompiled object/temporary expression feeding the helper scale slot.
    ///
    /// This preserves x64 source identity such as `iVar43 + 0x1a0` versus
    /// `iStack_3c0 + 0x1a0`; it is not a final chemistry label.
    pub object_expression: Option<&'static str>,
    pub literal_selectors: &'static [&'static str],
}

const GXTB_KFOCK_CLUSTER1_CONTRACT: [GxtbKfockRecoveredCallContract; 4] = [
    GxtbKfockRecoveredCallContract {
        evidence_line: 2648,
        op: GxtbKfockHadamardOp::Shell,
        source: Some(GxtbKfockRecoveredDescriptor::Var760),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::ShellExtentDescriptor),
        object_expression: Some("iVar47 + 0x4c"),
        literal_selectors: &[],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 2662,
        op: GxtbKfockHadamardOp::Atom,
        source: Some(GxtbKfockRecoveredDescriptor::Var760),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::AtomBondOrderCorrectionScaleDescriptor),
        object_expression: Some("iVar43 + 0x350"),
        literal_selectors: &["obj.__NLITPACK_2.0.3.a"],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 2672,
        op: GxtbKfockHadamardOp::OnsiteFx,
        source: Some(GxtbKfockRecoveredDescriptor::Var760),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteFockExchangeTensor),
        object_expression: Some("iVar43 + 0x1a0"),
        literal_selectors: &["obj.__NLITPACK_0.0.3.a", "obj.__NLITPACK_3.0.3.a"],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 2682,
        op: GxtbKfockHadamardOp::OnsiteRi,
        source: Some(GxtbKfockRecoveredDescriptor::Var760),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteRotationalInvarianceTensor),
        object_expression: Some("iVar43 + 0x290"),
        literal_selectors: &["obj.__NLITPACK_4.0.3.a"],
    },
];

const GXTB_KFOCK_CLUSTER2_CONTRACT: [GxtbKfockRecoveredCallContract; 3] = [
    GxtbKfockRecoveredCallContract {
        evidence_line: 2882,
        op: GxtbKfockHadamardOp::OnsiteFx,
        source: Some(GxtbKfockRecoveredDescriptor::IStackBc0),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteFockExchangeTensor),
        object_expression: Some("iStack_d0 + 0x1a0"),
        literal_selectors: &["obj.__NLITPACK_0.0.3.a"],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 2911,
        op: GxtbKfockHadamardOp::OnsiteRi,
        source: Some(GxtbKfockRecoveredDescriptor::IStackB60),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteRotationalInvarianceTensor),
        object_expression: Some("iVar55 + 0x290"),
        literal_selectors: &["obj.__NLITPACK_4.0.3.a"],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 2932,
        op: GxtbKfockHadamardOp::Shell,
        source: Some(GxtbKfockRecoveredDescriptor::IStackB00),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::ShellExtentDescriptor),
        object_expression: Some("iVar23 + 0x4c"),
        literal_selectors: &[],
    },
];

const GXTB_KFOCK_CLUSTER3_CONTRACT: [GxtbKfockRecoveredCallContract; 3] = [
    GxtbKfockRecoveredCallContract {
        evidence_line: 3120,
        op: GxtbKfockHadamardOp::Shell,
        source: Some(GxtbKfockRecoveredDescriptor::IStackAa0),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::ShellExtentDescriptor),
        object_expression: Some("iVar53 + 0x4c"),
        literal_selectors: &[],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 3148,
        op: GxtbKfockHadamardOp::OnsiteFx,
        source: Some(GxtbKfockRecoveredDescriptor::IStackA40),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteFockExchangeTensor),
        object_expression: Some("iStack_3c0 + 0x1a0"),
        literal_selectors: &["obj.__NLITPACK_0.0.3.a"],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 3175,
        op: GxtbKfockHadamardOp::OnsiteRi,
        source: Some(GxtbKfockRecoveredDescriptor::IStack9e0),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteRotationalInvarianceTensor),
        object_expression: Some("iVar28"),
        literal_selectors: &["obj.__NLITPACK_4.0.3.a"],
    },
];

/// Recovered argument roles for the x64 `shell_hadamard_add` worker body.
///
/// The outer helper passes visible arg1 as the shell extent descriptor
/// (`object + 0x4c`), but `fcn.08031839` loads the real shell-pair scale from
/// visible arg4. Keeping that distinction explicit prevents the scale-label
/// boundary from confusing the loop-extent descriptor with the numeric scale
/// matrix consumed by the FMA loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockShellHadamardWorkerArgumentContract {
    pub evidence_line: usize,
    pub worker_symbol: &'static str,
    pub shell_extent_arg1: &'static str,
    pub shell_metadata_arg2: &'static str,
    pub shell_metadata_arg3: &'static str,
    pub shell_scale_arg4: &'static str,
    pub source_arg5: GxtbKfockRecoveredDescriptor,
    pub target_hidden_arg: GxtbKfockRecoveredDescriptor,
    pub prefactor_arg6_literal: &'static str,
    pub mode_hidden_arg: Option<i32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockShellHadamardWorkerArgumentContractSet {
    pub cluster1: GxtbKfockShellHadamardWorkerArgumentContract,
    pub cluster2: GxtbKfockShellHadamardWorkerArgumentContract,
    pub cluster3: GxtbKfockShellHadamardWorkerArgumentContract,
}

/// Role of the real shell-scale descriptor passed as visible arg4 to `fcn.08031839`.
///
/// The shell helper's visible arg1 is an extent descriptor. The real
/// shell-pair scale matrix is arg4, represented here by the recovered object
/// expression and the source descriptor that the same helper call multiplies
/// into `iStack_920`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockShellScaleArg4Role {
    pub cluster: GxtbKfockHadamardClusterKind,
    pub source_expression: &'static str,
    pub object_slot: GxtbKfockRecoveredObjectSlot,
    pub source_arg5: GxtbKfockRecoveredDescriptor,
    pub evidence_line: usize,
}

/// Descriptor fields for the shell-helper visible arg4 real scale matrix.
///
/// `fcn.08031839` reads shell-scale values as
/// `data + outer_stride * (outer_shell - 1) + inner_stride * inner_shell`.
/// The base pointer is represented by the start of `data[base_offset..]`, and
/// strides are element-normalized rather than byte counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockShellScaleArg4DescriptorInput {
    pub base_offset: usize,
    pub shells: usize,
    pub outer_stride: isize,
    pub inner_stride: isize,
}

const GXTB_KFOCK_SHELL_WORKER_CLUSTER1: GxtbKfockShellHadamardWorkerArgumentContract =
    GxtbKfockShellHadamardWorkerArgumentContract {
        evidence_line: 2648,
        worker_symbol: "fcn.08031839",
        shell_extent_arg1: "iVar47 + 0x4c",
        shell_metadata_arg2: "iVar47 + 0xa0",
        shell_metadata_arg3: "iVar47 + 0x130",
        shell_scale_arg4: "iStack_d0 + 0x140",
        source_arg5: GxtbKfockRecoveredDescriptor::Var760,
        target_hidden_arg: GxtbKfockRecoveredDescriptor::IStack920,
        prefactor_arg6_literal: "obj.__NLITPACK_1.0.3.a",
        mode_hidden_arg: Some(0),
    };

const GXTB_KFOCK_SHELL_WORKER_CLUSTER2: GxtbKfockShellHadamardWorkerArgumentContract =
    GxtbKfockShellHadamardWorkerArgumentContract {
        evidence_line: 2932,
        worker_symbol: "fcn.08031839",
        shell_extent_arg1: "iVar23 + 0x4c",
        shell_metadata_arg2: "iVar49",
        shell_metadata_arg3: "iVar53",
        shell_scale_arg4: "iVar55 + 0x140",
        source_arg5: GxtbKfockRecoveredDescriptor::IStackB00,
        target_hidden_arg: GxtbKfockRecoveredDescriptor::IStack920,
        prefactor_arg6_literal: "obj.__NLITPACK_1.0.3.a",
        mode_hidden_arg: Some(0),
    };

const GXTB_KFOCK_SHELL_WORKER_CLUSTER3: GxtbKfockShellHadamardWorkerArgumentContract =
    GxtbKfockShellHadamardWorkerArgumentContract {
        evidence_line: 3120,
        worker_symbol: "fcn.08031839",
        shell_extent_arg1: "iVar53 + 0x4c",
        shell_metadata_arg2: "iVar53 + 0xa0",
        shell_metadata_arg3: "iVar53 + 0x130",
        shell_scale_arg4: "iStack_d0 + 0x140",
        source_arg5: GxtbKfockRecoveredDescriptor::IStackAa0,
        target_hidden_arg: GxtbKfockRecoveredDescriptor::IStack920,
        prefactor_arg6_literal: "obj.__NLITPACK_1.0.3.a",
        mode_hidden_arg: Some(0),
    };

/// Recovered `get_kfock` Hadamard cluster from the x64 finite branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockHadamardClusterKind {
    /// x64 `get_kfock` report lines 2648-2682.
    Cluster1,
    /// x64 `get_kfock` report lines 2882-2932.
    Cluster2,
    /// x64 `get_kfock` report lines 3120-3175.
    Cluster3,
}

impl GxtbKfockHadamardClusterKind {
    pub fn helper_order(self) -> &'static [GxtbKfockHadamardOp] {
        match self {
            Self::Cluster1 => &[
                GxtbKfockHadamardOp::Shell,
                GxtbKfockHadamardOp::Atom,
                GxtbKfockHadamardOp::OnsiteFx,
                GxtbKfockHadamardOp::OnsiteRi,
            ],
            Self::Cluster2 => &[
                GxtbKfockHadamardOp::OnsiteFx,
                GxtbKfockHadamardOp::OnsiteRi,
                GxtbKfockHadamardOp::Shell,
            ],
            Self::Cluster3 => &[
                GxtbKfockHadamardOp::Shell,
                GxtbKfockHadamardOp::OnsiteFx,
                GxtbKfockHadamardOp::OnsiteRi,
            ],
        }
    }

    pub fn recovered_call_contract(self) -> &'static [GxtbKfockRecoveredCallContract] {
        match self {
            Self::Cluster1 => &GXTB_KFOCK_CLUSTER1_CONTRACT,
            Self::Cluster2 => &GXTB_KFOCK_CLUSTER2_CONTRACT,
            Self::Cluster3 => &GXTB_KFOCK_CLUSTER3_CONTRACT,
        }
    }

    fn has_helper(self, op: GxtbKfockHadamardOp) -> bool {
        self.helper_order().contains(&op)
    }
}

pub fn gxtb_get_kfock_shell_hadamard_worker_argument_contracts(
) -> GxtbKfockShellHadamardWorkerArgumentContractSet {
    GxtbKfockShellHadamardWorkerArgumentContractSet {
        cluster1: GXTB_KFOCK_SHELL_WORKER_CLUSTER1,
        cluster2: GXTB_KFOCK_SHELL_WORKER_CLUSTER2,
        cluster3: GXTB_KFOCK_SHELL_WORKER_CLUSTER3,
    }
}

pub fn gxtb_get_kfock_shell_scale_arg4_roles() -> [GxtbKfockShellScaleArg4Role; 3] {
    [
        gxtb_get_kfock_shell_scale_arg4_role(
            GxtbKfockHadamardClusterKind::Cluster1,
            &GXTB_KFOCK_SHELL_WORKER_CLUSTER1,
        ),
        gxtb_get_kfock_shell_scale_arg4_role(
            GxtbKfockHadamardClusterKind::Cluster2,
            &GXTB_KFOCK_SHELL_WORKER_CLUSTER2,
        ),
        gxtb_get_kfock_shell_scale_arg4_role(
            GxtbKfockHadamardClusterKind::Cluster3,
            &GXTB_KFOCK_SHELL_WORKER_CLUSTER3,
        ),
    ]
}

fn gxtb_get_kfock_shell_scale_arg4_role(
    cluster: GxtbKfockHadamardClusterKind,
    contract: &GxtbKfockShellHadamardWorkerArgumentContract,
) -> GxtbKfockShellScaleArg4Role {
    GxtbKfockShellScaleArg4Role {
        cluster,
        source_expression: contract.shell_scale_arg4,
        object_slot: GxtbKfockRecoveredObjectSlot::ShellPairScaleDescriptor,
        source_arg5: contract.source_arg5,
        evidence_line: contract.evidence_line,
    }
}

/// Select the recovered shell-helper arg4 scale matrix view.
pub fn gxtb_get_kfock_shell_scale_arg4_view<'a>(
    data: &'a [Real],
    input: GxtbKfockShellScaleArg4DescriptorInput,
) -> Result<ArrayView2<'a, Real>> {
    gxtb_get_kfock_hadamard_current_source_view(
        data,
        "g-xTB get_kfock shell scale arg4 descriptor",
        input.base_offset,
        input.shells,
        input.shells,
        input.outer_stride,
        input.inner_stride,
    )
}

/// Lower a decoded real*8 square-prefix descriptor into the shell-helper arg4 selector.
///
/// This is narrower than a generic Fortran descriptor parser. It only accepts
/// the stable descriptor-start layout captured by the `get_kfock` cache scan:
/// a real payload whose second decoded triplet is a contiguous `nsh x nsh`
/// square prefix. The returned selector keeps the descriptor storage
/// caller-owned and only defines how `fcn.08031839` should index it.
pub fn gxtb_get_kfock_shell_scale_arg4_descriptor_from_square_prefix_layout(
    shells: usize,
    element_length: u64,
    rank: usize,
    type_code: usize,
    dimension_triplets: &[[u64; 3]],
) -> Result<GxtbKfockShellScaleArg4DescriptorInput> {
    if shells == 0 {
        return Err(Error::InvalidInput(
            "g-xTB get_kfock shell scale arg4 descriptor needs a nonzero shell count".to_string(),
        ));
    }
    let real_size = u64::try_from(std::mem::size_of::<Real>())
        .map_err(|_| Error::InvalidInput("Real byte size exceeds u64 range".to_string()))?;
    if element_length != real_size || type_code != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock shell scale arg4 descriptor supports only real*8 payloads, got element_length={element_length}, type_code={type_code}"
        )));
    }
    if !(2..=3).contains(&rank) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock shell scale arg4 descriptor supports rank-2/rank-3 descriptor starts, got rank={rank}"
        )));
    }
    if dimension_triplets.len() < 2 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock shell scale arg4 descriptor needs at least two decoded dimension triplets, got {}",
            dimension_triplets.len()
        )));
    }
    if dimension_triplets[0][0] != element_length {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock shell scale arg4 descriptor first triplet should preserve element length {element_length}, got {}",
            dimension_triplets[0][0]
        )));
    }

    let square_triplet = dimension_triplets[1];
    if square_triplet[0] == 0 || square_triplet[0] != square_triplet[1] {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock shell scale arg4 descriptor needs a square second triplet, got {:?}",
            square_triplet
        )));
    }
    if square_triplet[2] != 1 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock shell scale arg4 descriptor needs contiguous second-triplet stride 1, got {}",
            square_triplet[2]
        )));
    }
    let dimension = usize::try_from(square_triplet[0]).map_err(|_| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock shell scale arg4 descriptor dimension exceeds usize: {}",
            square_triplet[0]
        ))
    })?;
    if dimension != shells {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock shell scale arg4 descriptor shell count {shells} does not match decoded square dimension {dimension}"
        )));
    }
    let outer_stride = isize::try_from(shells).map_err(|_| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock shell scale arg4 descriptor shell count exceeds isize: {shells}"
        ))
    })?;

    Ok(GxtbKfockShellScaleArg4DescriptorInput {
        base_offset: 0,
        shells,
        outer_stride,
        inner_stride: 1,
    })
}

fn gxtb_get_kfock_shell_hadamard_worker_argument_contract(
    kind: GxtbKfockHadamardClusterKind,
) -> &'static GxtbKfockShellHadamardWorkerArgumentContract {
    match kind {
        GxtbKfockHadamardClusterKind::Cluster1 => &GXTB_KFOCK_SHELL_WORKER_CLUSTER1,
        GxtbKfockHadamardClusterKind::Cluster2 => &GXTB_KFOCK_SHELL_WORKER_CLUSTER2,
        GxtbKfockHadamardClusterKind::Cluster3 => &GXTB_KFOCK_SHELL_WORKER_CLUSTER3,
    }
}

/// Descriptor-named source matrices for recovered finite `get_kfock` clusters.
///
/// These names intentionally mirror the Rizin stack descriptors in
/// [`GxtbKfockRecoveredDescriptor`]. They let the safe Rust path assemble
/// Hadamard clusters mechanically from reviewed decompile evidence while the
/// upstream source-field producers, including `get_gons`, remain explicit.
#[derive(Debug, Clone, Default)]
pub struct GxtbKfockHadamardDescriptorSources<'a> {
    pub density_overlap_source_matrix: Option<ArrayView2<'a, Real>>,
    pub cluster2_shell_source: Option<ArrayView2<'a, Real>>,
    pub cluster2_atom_source: Option<ArrayView2<'a, Real>>,
    pub cluster2_onsite_source: Option<ArrayView2<'a, Real>>,
    pub cluster3_shell_source: Option<ArrayView2<'a, Real>>,
    pub cluster3_atom_source: Option<ArrayView2<'a, Real>>,
    pub cluster3_onsite_source: Option<ArrayView2<'a, Real>>,
}

impl<'a> GxtbKfockHadamardDescriptorSources<'a> {
    fn get(&self, descriptor: GxtbKfockRecoveredDescriptor) -> Option<ArrayView2<'a, Real>> {
        match descriptor {
            GxtbKfockRecoveredDescriptor::Var760 => self.density_overlap_source_matrix,
            GxtbKfockRecoveredDescriptor::IStackBc0 => self.cluster2_shell_source,
            GxtbKfockRecoveredDescriptor::IStackB60 => self.cluster2_atom_source,
            GxtbKfockRecoveredDescriptor::IStackB00 => self.cluster2_onsite_source,
            GxtbKfockRecoveredDescriptor::IStackAa0 => self.cluster3_shell_source,
            GxtbKfockRecoveredDescriptor::IStackA40 => self.cluster3_atom_source,
            GxtbKfockRecoveredDescriptor::IStack9e0 => self.cluster3_onsite_source,
            _ => None,
        }
    }
}

/// Recovered descriptor alias group feeding Hadamard-cluster source matrices.
///
/// These aliases come from the x64 finite `get_kfock` decompile around the
/// cluster call sites. They identify only pointer/source equivalence at the
/// descriptor level, not final onsite-RI/BO chemistry labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockHadamardSourceAlias {
    pub descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub source_base: GxtbKfockRecoveredDescriptor,
    pub pointer_expression: &'static str,
    pub evidence_lines: &'static [usize],
}

/// Caller-owned source views for applying the recovered Hadamard alias groups.
#[derive(Debug, Clone, Copy, Default)]
pub struct GxtbKfockHadamardAliasInputs<'a> {
    /// Source descriptor used directly by cluster 1.
    pub density_overlap_source_matrix: Option<ArrayView2<'a, Real>>,
    /// Current `iStack_d0` slice selected by x64 lines 2863, 2907, and 2921.
    pub cluster2_current_exchange_source: Option<ArrayView2<'a, Real>>,
    /// Current `var_4a8` slice selected by x64 lines 3102, 3112, 3144, and 3152.
    pub cluster3_current_density_source: Option<ArrayView2<'a, Real>>,
}

/// Descriptor-complete late source views for recovered Hadamard clusters 2 and 3.
///
/// Unlike [`GxtbKfockHadamardAliasInputs`], this keeps every recovered source
/// descriptor independent. It is the checked boundary for source-producer
/// wiring that should eventually replace the lossy current-matrix aliasing.
#[derive(Debug, Clone, Copy)]
pub struct GxtbKfockHadamardCompleteSourceInputs<'a> {
    pub cluster2_shell_source: ArrayView2<'a, Real>,
    pub cluster2_atom_source: ArrayView2<'a, Real>,
    pub cluster2_onsite_source: ArrayView2<'a, Real>,
    pub cluster3_shell_source: ArrayView2<'a, Real>,
    pub cluster3_atom_source: ArrayView2<'a, Real>,
    pub cluster3_onsite_source: ArrayView2<'a, Real>,
}

/// Recovered descriptor fields for the cluster-2 current `iStack_d0` source.
///
/// The x64 finite `get_kfock` branch computes `iStack_bc0`, `iStack_b60`, and
/// `iStack_b00` as `(var_798h._4_4_ - lower_bound) * stride + base` at lines
/// 2863, 2907, and 2921. The `base` is represented by the start of the caller
/// data slice; all strides are element-normalized, not byte counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockHadamardCluster2SourceDescriptorInput {
    pub outer_index: isize,
    pub outer_lower_bound: isize,
    pub outer_stride: isize,
    pub rows: usize,
    pub cols: usize,
    pub row_stride: isize,
    pub col_stride: isize,
}

/// Recovered descriptor fields for the cluster-3 current `var_4a8` source.
///
/// The x64 finite `get_kfock` branch computes `iStack_aa0`, `iStack_a40`, and
/// `iStack_9e0` as `(var_798h._4_4_ - 1) * stride + base` at lines 3102, 3112,
/// 3144, and 3152. The `base` is represented by the start of the caller data
/// slice; all strides are element-normalized, not byte counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockHadamardCluster3SourceDescriptorInput {
    pub one_based_column: isize,
    pub column_stride: isize,
    pub rows: usize,
    pub cols: usize,
    pub row_stride: isize,
    pub col_stride: isize,
}

/// Recovered descriptor fields for the `fcn.0801667b` current `arg4` slice.
///
/// The worker reads the fixed loop index from `arg6`, subtracts the descriptor
/// lower bound at the same dimension, and scales by that dimension stride before
/// applying the square matrix update recovered from the worker body. The
/// descriptor base is represented by the start of the caller data slice; the
/// caller still owns extracting these fields from the Fortran descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockPostCluster3WorkerSliceDescriptorInput {
    pub fixed_index: isize,
    pub fixed_lower_bound: isize,
    pub fixed_stride: isize,
    pub base_offset_adjustment: isize,
    pub dimension: usize,
    pub row_stride: isize,
    pub col_stride: isize,
}

/// Recovered x64 descriptor fields needed to select the `fcn.0801667b` slice.
///
/// The worker body reads the current matrix extent from the caller context and
/// uses the descriptor fields at `arg4 + 0x400`, `arg4 + 0x418`, and
/// `arg4 + 0x420` for the second-dimension byte stride, fixed-dimension byte
/// stride, and fixed-dimension lower bound. The descriptor base pointer at
/// `arg4 + 0x3b0` is represented by the start of the caller data slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockPostCluster3WorkerX64DescriptorFields {
    pub extent: usize,
    pub second_dim_stride_bytes: isize,
    pub fixed_dim_lower_bound: isize,
    pub fixed_dim_stride_bytes: isize,
}

/// Full recovered x64 descriptor fields for the `fcn.0801667b` current slice.
///
/// This extends [`GxtbKfockPostCluster3WorkerX64DescriptorFields`] with the
/// lower bounds at `arg4 + 0x408` and `arg4 + 0x3f0`, which the optimized body
/// uses to shift the selected square slice base before applying the symmetric
/// rewrite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
    pub extent: usize,
    pub second_dim_stride_bytes: isize,
    pub second_dim_lower_bound: isize,
    pub fixed_dim_lower_bound: isize,
    pub fixed_dim_stride_bytes: isize,
    pub diagonal_lower_bound: isize,
}

/// Select the current cluster-2 `iStack_d0` matrix view using recovered x64 arithmetic.
pub fn gxtb_get_kfock_hadamard_cluster2_current_exchange_source_view<'a>(
    data: &'a [Real],
    input: GxtbKfockHadamardCluster2SourceDescriptorInput,
) -> Result<ArrayView2<'a, Real>> {
    let base_offset = gxtb_get_kfock_hadamard_cluster2_current_exchange_source_base_offset(input)?;

    gxtb_get_kfock_hadamard_current_source_view(
        data,
        "g-xTB get_kfock cluster-2 iStack_d0 current source",
        base_offset,
        input.rows,
        input.cols,
        input.row_stride,
        input.col_stride,
    )
}

fn gxtb_get_kfock_hadamard_cluster2_current_exchange_source_view_mut<'a>(
    data: &'a mut [Real],
    input: GxtbKfockHadamardCluster2SourceDescriptorInput,
) -> Result<ArrayViewMut2<'a, Real>> {
    let base_offset = gxtb_get_kfock_hadamard_cluster2_current_exchange_source_base_offset(input)?;
    gxtb_get_kfock_hadamard_current_source_view_mut(
        data,
        "g-xTB get_kfock cluster-2 iStack_d0 current source",
        base_offset,
        input.rows,
        input.cols,
        input.row_stride,
        input.col_stride,
    )
}

fn gxtb_get_kfock_hadamard_cluster2_current_exchange_source_base_offset(
    input: GxtbKfockHadamardCluster2SourceDescriptorInput,
) -> Result<usize> {
    if input.outer_stride <= 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-2 iStack_d0 outer stride must be positive, got {}",
            input.outer_stride
        )));
    }
    let outer_delta = input
        .outer_index
        .checked_sub(input.outer_lower_bound)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock cluster-2 iStack_d0 outer index overflow: {} - {}",
                input.outer_index, input.outer_lower_bound
            ))
        })?;
    if outer_delta < 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-2 iStack_d0 outer index {} is below lower bound {}",
            input.outer_index, input.outer_lower_bound
        )));
    }
    let base_offset = outer_delta.checked_mul(input.outer_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-2 iStack_d0 source offset overflow: {outer_delta} * {}",
            input.outer_stride
        ))
    })?;
    checked_nonnegative_descriptor_value(
        "g-xTB get_kfock cluster-2 iStack_d0 source offset",
        base_offset,
    )
}

/// Select the current cluster-3 `var_4a8` matrix view using recovered x64 arithmetic.
pub fn gxtb_get_kfock_hadamard_cluster3_current_density_source_view<'a>(
    data: &'a [Real],
    input: GxtbKfockHadamardCluster3SourceDescriptorInput,
) -> Result<ArrayView2<'a, Real>> {
    if input.one_based_column <= 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-3 var_4a8 column must be one-based and positive, got {}",
            input.one_based_column
        )));
    }
    if input.column_stride <= 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-3 var_4a8 column stride must be positive, got {}",
            input.column_stride
        )));
    }
    let column_delta = input.one_based_column.checked_sub(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-3 var_4a8 column index overflow: {} - 1",
            input.one_based_column
        ))
    })?;
    let base_offset = column_delta
        .checked_mul(input.column_stride)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock cluster-3 var_4a8 source offset overflow: {column_delta} * {}",
                input.column_stride
            ))
        })?;
    let base_offset = checked_nonnegative_descriptor_value(
        "g-xTB get_kfock cluster-3 var_4a8 source offset",
        base_offset,
    )?;

    gxtb_get_kfock_hadamard_current_source_view(
        data,
        "g-xTB get_kfock cluster-3 var_4a8 current source",
        base_offset,
        input.rows,
        input.cols,
        input.row_stride,
        input.col_stride,
    )
}

/// Lower a decoded get_kfock descriptor-start layout to its contiguous square prefix.
///
/// The LLDB cache-scan fixture preserves descriptor headers next to raw backing
/// prefixes.  This helper intentionally handles only the conservative case used
/// by those source groups: real*8 payloads whose decoded layout exposes a
/// square matrix prefix in the second triplet. It does not attempt to interpret
/// arbitrary Fortran descriptors or record-valued descriptor groups.
pub fn gxtb_get_kfock_descriptor_square_prefix_view<'a>(
    data: &'a [Real],
    element_length: u64,
    rank: usize,
    type_code: usize,
    dimension_triplets: &[[u64; 3]],
) -> Result<ArrayView2<'a, Real>> {
    let real_size = u64::try_from(std::mem::size_of::<Real>())
        .map_err(|_| Error::InvalidInput("Real byte size exceeds u64 range".to_string()))?;
    if element_length != real_size || type_code != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock descriptor square-prefix view supports only real*8 descriptor payloads, got element_length={element_length}, type_code={type_code}"
        )));
    }
    if !(2..=3).contains(&rank) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock descriptor square-prefix view supports rank-2/rank-3 descriptor starts, got rank={rank}"
        )));
    }
    if dimension_triplets.len() < 2 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock descriptor square-prefix view needs at least two decoded dimension triplets, got {}",
            dimension_triplets.len()
        )));
    }
    if dimension_triplets[0][0] != element_length {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock descriptor square-prefix first triplet should preserve element length {element_length}, got {}",
            dimension_triplets[0][0]
        )));
    }
    let square_triplet = dimension_triplets[1];
    if square_triplet[0] == 0 || square_triplet[0] != square_triplet[1] {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock descriptor square-prefix needs a square second triplet, got {:?}",
            square_triplet
        )));
    }
    if square_triplet[2] != 1 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock descriptor square-prefix needs contiguous second-triplet stride 1, got {}",
            square_triplet[2]
        )));
    }
    let dimension = usize::try_from(square_triplet[0]).map_err(|_| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock descriptor square-prefix dimension exceeds usize: {}",
            square_triplet[0]
        ))
    })?;
    let needed = dimension.checked_mul(dimension).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock descriptor square-prefix dimension {dimension} overflows"
        ))
    })?;
    if data.len() < needed {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock descriptor square-prefix needs {needed} real values for {dimension}x{dimension}, got {}",
            data.len()
        )));
    }

    ArrayView2::from_shape((dimension, dimension), &data[..needed]).map_err(|err| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock descriptor square-prefix shape is invalid: {err}"
        ))
    })
}

/// Select the mutable current `arg4` matrix slice consumed by `fcn.0801667b`.
pub fn gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut<'a>(
    data: &'a mut [Real],
    input: GxtbKfockPostCluster3WorkerSliceDescriptorInput,
) -> Result<ArrayViewMut2<'a, Real>> {
    let base_offset = gxtb_get_kfock_post_cluster3_worker_current_slice_base_offset(input)?;
    gxtb_get_kfock_hadamard_current_source_view_mut(
        data,
        "g-xTB fcn.0801667b current arg4 slice",
        base_offset,
        input.dimension,
        input.dimension,
        input.row_stride,
        input.col_stride,
    )
}

/// Lower recovered x64 byte-stride descriptor fields into the explicit slice selector.
pub fn gxtb_kfock_post3_slice_desc_x64(
    fixed_index: isize,
    fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
) -> Result<GxtbKfockPostCluster3WorkerSliceDescriptorInput> {
    if fields.extent == 0 {
        return Err(Error::InvalidInput(
            "g-xTB fcn.0801667b x64 descriptor extent must be nonzero".to_string(),
        ));
    }
    let col_stride = checked_real_byte_stride_to_element_stride(
        "g-xTB fcn.0801667b x64 descriptor 0x400 second-dimension stride",
        fields.second_dim_stride_bytes,
    )?;
    let fixed_stride = checked_real_byte_stride_to_element_stride(
        "g-xTB fcn.0801667b x64 descriptor 0x418 fixed-dimension stride",
        fields.fixed_dim_stride_bytes,
    )?;

    Ok(GxtbKfockPostCluster3WorkerSliceDescriptorInput {
        fixed_index,
        fixed_lower_bound: fields.fixed_dim_lower_bound,
        fixed_stride,
        base_offset_adjustment: 0,
        dimension: fields.extent,
        row_stride: 1,
        col_stride,
    })
}

/// Lower all reviewed x64 descriptor fields into the explicit slice selector.
pub fn gxtb_kfock_post3_slice_desc_x64_full(
    fixed_index: isize,
    fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
) -> Result<GxtbKfockPostCluster3WorkerSliceDescriptorInput> {
    if fields.extent == 0 {
        return Err(Error::InvalidInput(
            "g-xTB fcn.0801667b full x64 descriptor extent must be nonzero".to_string(),
        ));
    }
    let col_stride = checked_real_byte_stride_to_element_stride(
        "g-xTB fcn.0801667b full x64 descriptor 0x400 second-dimension stride",
        fields.second_dim_stride_bytes,
    )?;
    let fixed_stride = checked_real_byte_stride_to_element_stride(
        "g-xTB fcn.0801667b full x64 descriptor 0x418 fixed-dimension stride",
        fields.fixed_dim_stride_bytes,
    )?;
    let column_delta = 1isize
        .checked_sub(fields.second_dim_lower_bound)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB fcn.0801667b full x64 descriptor 0x408 lower-bound adjustment overflows: 1 - {}",
                fields.second_dim_lower_bound
            ))
        })?;
    let column_adjustment = column_delta.checked_mul(col_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.0801667b full x64 descriptor 0x408 adjustment overflow: {column_delta} * {col_stride}"
        ))
    })?;
    let diagonal_adjustment = 1isize
        .checked_sub(fields.diagonal_lower_bound)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB fcn.0801667b full x64 descriptor 0x3f0 lower-bound adjustment overflows: 1 - {}",
                fields.diagonal_lower_bound
            ))
        })?;
    let base_offset_adjustment = column_adjustment
        .checked_add(diagonal_adjustment)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB fcn.0801667b full x64 descriptor base adjustment overflow: {column_adjustment} + {diagonal_adjustment}"
            ))
        })?;

    let descriptor = GxtbKfockPostCluster3WorkerSliceDescriptorInput {
        fixed_index,
        fixed_lower_bound: fields.fixed_dim_lower_bound,
        fixed_stride,
        base_offset_adjustment,
        dimension: fields.extent,
        row_stride: 1,
        col_stride,
    };
    gxtb_get_kfock_post_cluster3_worker_current_slice_base_offset(descriptor)?;
    Ok(descriptor)
}

/// Apply the recovered `fcn.0801667b` update from x64 descriptor fields.
pub fn gxtb_get_kfock_post_cluster3_worker_update_from_x64_descriptor_fields(
    data: &mut [Real],
    fixed_index: isize,
    fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
    worker_scale: Real,
) -> Result<()> {
    let descriptor = gxtb_kfock_post3_slice_desc_x64(fixed_index, fields)?;
    let current_slice =
        gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(data, descriptor)?;
    gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(current_slice, worker_scale)
}

/// Apply the recovered `fcn.0801667b` update from the full x64 descriptor fields.
pub fn gxtb_kfock_post3_update_x64_full(
    data: &mut [Real],
    fixed_index: isize,
    fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
    worker_scale: Real,
) -> Result<()> {
    let descriptor = gxtb_kfock_post3_slice_desc_x64_full(fixed_index, fields)?;
    let current_slice =
        gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(data, descriptor)?;
    gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(current_slice, worker_scale)
}

fn gxtb_get_kfock_post_cluster3_worker_current_slice_base_offset(
    input: GxtbKfockPostCluster3WorkerSliceDescriptorInput,
) -> Result<usize> {
    if input.fixed_stride <= 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.0801667b fixed-index stride must be positive, got {}",
            input.fixed_stride
        )));
    }
    let fixed_delta = input
        .fixed_index
        .checked_sub(input.fixed_lower_bound)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB fcn.0801667b fixed-index overflow: {} - {}",
                input.fixed_index, input.fixed_lower_bound
            ))
        })?;
    if fixed_delta < 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.0801667b fixed index {} is below lower bound {}",
            input.fixed_index, input.fixed_lower_bound
        )));
    }
    let fixed_base = fixed_delta.checked_mul(input.fixed_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.0801667b current slice offset overflow: {fixed_delta} * {}",
            input.fixed_stride
        ))
    })?;
    let base_offset = fixed_base
        .checked_add(input.base_offset_adjustment)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB fcn.0801667b current slice base offset adjustment overflow: {fixed_base} + {}",
                input.base_offset_adjustment
            ))
        })?;
    checked_nonnegative_descriptor_value("g-xTB fcn.0801667b current slice offset", base_offset)
}

/// Apply the recovered post-cluster2 copy/reset source update.
///
/// Immediately after the x64 cluster-2 Hadamard helpers, lines after 2932 copy
/// the current `iStack_920` matrix into the selected current `iStack_d0` source
/// descriptor. The following loop zeroes `iStack_920` before cluster 3 uses its
/// own current `var_4a8` source. This helper ports that data-movement boundary
/// only; the chemistry labels for the copied matrix remain owned by the
/// surrounding recovered source chain.
pub fn gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero(
    exchange_source_data: &mut [Real],
    descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    density_overlap_product: &mut Array2<Real>,
) -> Result<()> {
    if density_overlap_product.dim() != (descriptor.rows, descriptor.cols) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock post-cluster2 copy needs iStack_920 shape {:?}, got {:?}",
            (descriptor.rows, descriptor.cols),
            density_overlap_product.dim()
        )));
    }
    for ((row, col), &value) in density_overlap_product.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock post-cluster2 iStack_920 source ({row},{col}) must be finite, got {value}"
            )));
        }
    }

    let mut target = gxtb_get_kfock_hadamard_cluster2_current_exchange_source_view_mut(
        exchange_source_data,
        descriptor,
    )?;
    for ((row, col), &value) in density_overlap_product.indexed_iter() {
        target[[row, col]] = value;
    }
    density_overlap_product.fill(0.0);
    Ok(())
}

fn gxtb_get_kfock_apply_hadamard_cluster_from_current_source(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    kind: GxtbKfockHadamardClusterKind,
    source: ArrayView2<'_, Real>,
    scales: &GxtbKfockHadamardScaleInputs<'_>,
) -> Result<()> {
    for &helper in kind.helper_order() {
        match helper {
            GxtbKfockHadamardOp::Shell => {
                gxtb_shell_hadamard_add(
                    target,
                    source,
                    basis,
                    scales.shell_scale,
                    scales.shell_prefactor,
                )?;
            }
            GxtbKfockHadamardOp::Atom => {
                gxtb_atom_hadamard_add(
                    target,
                    source,
                    basis,
                    scales.atom_scale,
                    scales.atom_prefactor,
                )?;
            }
            GxtbKfockHadamardOp::OnsiteFx => {
                gxtb_onsite_fx_tensor_hadamard_add(
                    target,
                    source,
                    basis,
                    scales.onsite_fx_tensor,
                    scales.onsite_fx_prefactor,
                )?;
            }
            GxtbKfockHadamardOp::OnsiteRi => {
                gxtb_onsite_ri_tensor_hadamard_add(
                    target,
                    source,
                    basis,
                    scales.onsite_ri_tensor,
                    scales.onsite_ri_prefactor,
                )?;
            }
        }
    }
    Ok(())
}

/// Replay the recovered three-cluster finite `get_kfock` descriptor fold.
///
/// This is a non-SCF orchestration boundary: it executes the reviewed
/// descriptor plumbing in the same order as the x64 finite branch while keeping
/// the still-unresolved AO-cache ownership and chemistry labels outside the
/// enabled SCC exchange path.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    source_view_slots: &[GxtbKfockOutlinedWorkerSourceViewSlot<'_>],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    mut exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    cluster3_current_density_source: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockThreeClusterDescriptorFoldOutput> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB get_kfock three-cluster var_710",
        working_ao_fock_before,
        symmetric_source_matrix,
    )?;

    let working_ao_fock_after_line2541_worker = gxtb_kfock_rewrite_ao_fock(
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        source_view_slots,
    )?;

    let mut density_overlap_product = Array2::zeros(working_ao_fock_after_line2541_worker.dim());
    gxtb_get_kfock_apply_hadamard_cluster_from_current_source(
        &mut density_overlap_product,
        basis,
        GxtbKfockHadamardClusterKind::Cluster1,
        working_ao_fock_after_line2541_worker.view(),
        scales.get(GxtbKfockHadamardClusterKind::Cluster1),
    )?;
    let dense_exchange_product_after_cluster1_hadamard = density_overlap_product.clone();
    let working_ao_fock_after_cluster1_copyback =
        dense_exchange_product_after_cluster1_hadamard.clone();

    {
        let cluster2_current_exchange_source =
            gxtb_get_kfock_hadamard_cluster2_current_exchange_source_view(
                &exchange_source_data,
                cluster2_descriptor,
            )?;
        gxtb_get_kfock_apply_hadamard_cluster_from_current_source(
            &mut density_overlap_product,
            basis,
            GxtbKfockHadamardClusterKind::Cluster2,
            cluster2_current_exchange_source,
            scales.get(GxtbKfockHadamardClusterKind::Cluster2),
        )?;
    }

    gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero(
        &mut exchange_source_data,
        cluster2_descriptor,
        &mut density_overlap_product,
    )?;
    let exchange_source_after_cluster2_copy = exchange_source_data;
    let dense_exchange_product_after_cluster2_zero = density_overlap_product.clone();

    gxtb_get_kfock_apply_hadamard_cluster_from_current_source(
        &mut density_overlap_product,
        basis,
        GxtbKfockHadamardClusterKind::Cluster3,
        cluster3_current_density_source,
        scales.get(GxtbKfockHadamardClusterKind::Cluster3),
    )?;
    let dense_exchange_product_after_cluster3_hadamard = density_overlap_product.clone();

    let cluster3_post = gxtb_get_kfock_apply_cluster3_post_hadamard_symmetric_source_sequence(
        working_ao_fock_after_cluster1_copyback.view(),
        symmetric_source_matrix,
        density_overlap_product.view(),
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )?;

    Ok(GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker,
        dense_exchange_product_after_cluster1_hadamard,
        working_ao_fock_after_cluster1_copyback,
        exchange_source_after_cluster2_copy,
        dense_exchange_product_after_cluster2_zero,
        dense_exchange_product_after_cluster3_hadamard,
        cluster3_post,
    })
}

/// Replay the recovered three-cluster fold with independent late Hadamard sources.
///
/// Cluster 1 still consumes the `var_760` matrix produced by the line-2541
/// rewrite. Clusters 2 and 3 consume descriptor-complete caller sources, so the
/// fold no longer collapses `iStack_bc0/iStack_b60/iStack_b00` or
/// `iStack_aa0/iStack_a40/iStack_9e0` into a single current source view.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_complete<'scales, 'sources>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    source_view_slots: &[GxtbKfockOutlinedWorkerSourceViewSlot<'_>],
    scales: &GxtbKfockHadamardClusterScaleSet<'scales>,
    mut exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    complete_sources: GxtbKfockHadamardCompleteSourceInputs<'sources>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockThreeClusterDescriptorFoldOutput> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB get_kfock three-cluster var_710",
        working_ao_fock_before,
        symmetric_source_matrix,
    )?;

    let working_ao_fock_after_line2541_worker = gxtb_kfock_rewrite_ao_fock(
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        source_view_slots,
    )?;

    let source_shape = working_ao_fock_after_line2541_worker.dim();
    validate_gxtb_kfock_complete_hadamard_source(
        "iStack_bc0",
        complete_sources.cluster2_shell_source,
        source_shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source(
        "iStack_b60",
        complete_sources.cluster2_atom_source,
        source_shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source(
        "iStack_b00",
        complete_sources.cluster2_onsite_source,
        source_shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source(
        "iStack_aa0",
        complete_sources.cluster3_shell_source,
        source_shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source(
        "iStack_a40",
        complete_sources.cluster3_atom_source,
        source_shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source(
        "iStack_9e0",
        complete_sources.cluster3_onsite_source,
        source_shape,
    )?;

    let late_sources = GxtbKfockHadamardDescriptorSources {
        density_overlap_source_matrix: None,
        cluster2_shell_source: Some(complete_sources.cluster2_shell_source),
        cluster2_atom_source: Some(complete_sources.cluster2_atom_source),
        cluster2_onsite_source: Some(complete_sources.cluster2_onsite_source),
        cluster3_shell_source: Some(complete_sources.cluster3_shell_source),
        cluster3_atom_source: Some(complete_sources.cluster3_atom_source),
        cluster3_onsite_source: Some(complete_sources.cluster3_onsite_source),
    };

    let mut density_overlap_product = Array2::zeros(working_ao_fock_after_line2541_worker.dim());
    gxtb_get_kfock_apply_hadamard_cluster_from_current_source(
        &mut density_overlap_product,
        basis,
        GxtbKfockHadamardClusterKind::Cluster1,
        working_ao_fock_after_line2541_worker.view(),
        scales.get(GxtbKfockHadamardClusterKind::Cluster1),
    )?;
    let dense_exchange_product_after_cluster1_hadamard = density_overlap_product.clone();
    let working_ao_fock_after_cluster1_copyback =
        dense_exchange_product_after_cluster1_hadamard.clone();

    gxtb_get_kfock_hadamard_cluster_add_from_recovered_descriptors(
        &mut density_overlap_product,
        basis,
        GxtbKfockHadamardClusterKind::Cluster2,
        &late_sources,
        scales.get(GxtbKfockHadamardClusterKind::Cluster2),
    )?;
    gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero(
        &mut exchange_source_data,
        cluster2_descriptor,
        &mut density_overlap_product,
    )?;
    let exchange_source_after_cluster2_copy = exchange_source_data;
    let dense_exchange_product_after_cluster2_zero = density_overlap_product.clone();

    gxtb_get_kfock_hadamard_cluster_add_from_recovered_descriptors(
        &mut density_overlap_product,
        basis,
        GxtbKfockHadamardClusterKind::Cluster3,
        &late_sources,
        scales.get(GxtbKfockHadamardClusterKind::Cluster3),
    )?;
    let dense_exchange_product_after_cluster3_hadamard = density_overlap_product.clone();

    let cluster3_post = gxtb_get_kfock_apply_cluster3_post_hadamard_symmetric_source_sequence(
        working_ao_fock_after_cluster1_copyback.view(),
        symmetric_source_matrix,
        density_overlap_product.view(),
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )?;

    Ok(GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker,
        dense_exchange_product_after_cluster1_hadamard,
        working_ao_fock_after_cluster1_copyback,
        exchange_source_after_cluster2_copy,
        dense_exchange_product_after_cluster2_zero,
        dense_exchange_product_after_cluster3_hadamard,
        cluster3_post,
    })
}

/// Replay the complete-late-source fold from recovered current matrices.
///
/// This is the matrix-backed counterpart to
/// [`gxtb_kfock_fold3_complete`]:
/// it replaces hand-built line-2541 source slots with recovered pre-worker and
/// current-matrix cursor metadata, then keeps clusters 2 and 3 on independent
/// descriptor-complete late sources.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_matrices_complete<'slots, 'scales, 'sources>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    stage: &'slots GxtbKfockRecoveredPreWorkerStage,
    current_density_source: ArrayView2<'slots, Real>,
    current_exchange_source: ArrayView2<'slots, Real>,
    current_density_overlap_source: ArrayView2<'slots, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'scales>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    complete_sources: GxtbKfockHadamardCompleteSourceInputs<'sources>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockThreeClusterDescriptorFoldOutput> {
    let source_view_slots = gxtb_kfock_worker_slots_from_matrices(
        stage,
        current_density_source,
        current_exchange_source,
        current_density_overlap_source,
        loop_input,
        slot_inputs,
    )?;
    gxtb_kfock_fold3_complete(
        basis,
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        &source_view_slots,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )
}

/// Replay the recovered three-cluster fold from recovered current matrices.
///
/// This composes the matrix-backed line-2541 source-slot bridge with the
/// reviewed three-cluster fold. It still returns a descriptor-level artifact:
/// active SCC exchange wiring remains owned by the combined runtime that supplies
/// live shell charges.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_matrices<'a>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    current_density_source: ArrayView2<'a, Real>,
    current_exchange_source: ArrayView2<'a, Real>,
    current_density_overlap_source: ArrayView2<'a, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockThreeClusterDescriptorFoldOutput> {
    let source_view_slots = gxtb_kfock_worker_slots_from_matrices(
        stage,
        current_density_source,
        current_exchange_source,
        current_density_overlap_source,
        loop_input,
        slot_inputs,
    )?;
    gxtb_kfock_fold3(
        basis,
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        &source_view_slots,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        current_density_source,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )
}

/// Replay the recovered three-cluster fold from recovered source-view caches.
///
/// This is the cache-source counterpart to
/// [`gxtb_kfock_fold3_matrices`].
/// It binds already-recovered fan-in/current source caches to the reviewed
/// `%rcx/%rdi` tail sequence, then delegates the line-2541 rewrite and
/// three-cluster Hadamard order to the explicit-slot fold.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_caches<'a>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    cache_inputs: &'a [GxtbKfockOutlinedWorkerSourceViewSlotCacheInput<'a>],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    cluster3_current_density_source: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockThreeClusterDescriptorFoldOutput> {
    let source_view_slots = gxtb_kfock_worker_slots_from_caches(loop_input, cache_inputs)?;
    gxtb_kfock_fold3(
        basis,
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        &source_view_slots,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        cluster3_current_density_source,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )
}

/// Replay the recovered three-cluster fold and the following `fcn.0801667b` worker.
///
/// The x64 caller invokes `fcn.0801667b` immediately after the post-cluster3
/// `Var4A0`/scatter segment. The worker's `arg4` descriptor is intentionally an
/// explicit caller-owned buffer here: the three-cluster fold tells us when the
/// worker runs, while this boundary keeps the descriptor source separate until
/// the final AO-cache ownership mapping is recovered.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    source_view_slots: &[GxtbKfockOutlinedWorkerSourceViewSlot<'_>],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    cluster3_current_density_source: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    mut post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let descriptor_fold = gxtb_kfock_fold3(
        basis,
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        source_view_slots,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        cluster3_current_density_source,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )?;

    let post_cluster3_worker_descriptor = gxtb_kfock_post3_slice_desc_x64(
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
    )?;
    {
        let current_slice = gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(
            &mut post_cluster3_worker_data,
            post_cluster3_worker_descriptor,
        )?;
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
            current_slice,
            post_cluster3_worker_scale,
        )?;
    }

    Ok(GxtbKfockThreeClusterPostWorkerFoldOutput {
        descriptor_fold,
        post_cluster3_worker_descriptor,
        post_cluster3_worker_data_after_update: post_cluster3_worker_data,
    })
}

/// Replay the recovered three-cluster fold with full x64 `fcn.0801667b` descriptor fields.
///
/// This is the lower-bound-aware counterpart to
/// [`gxtb_kfock_fold3_post`].
/// It threads the recovered `arg4+0x408` and `arg4+0x3f0` lower bounds through
/// the fold-level selected-slice update while keeping the post-worker storage
/// caller-owned and outside default SCF exchange.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_x64(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    source_view_slots: &[GxtbKfockOutlinedWorkerSourceViewSlot<'_>],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    cluster3_current_density_source: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    mut post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let descriptor_fold = gxtb_kfock_fold3(
        basis,
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        source_view_slots,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        cluster3_current_density_source,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )?;

    let post_cluster3_worker_descriptor = gxtb_kfock_post3_slice_desc_x64_full(
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
    )?;
    {
        let current_slice = gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(
            &mut post_cluster3_worker_data,
            post_cluster3_worker_descriptor,
        )?;
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
            current_slice,
            post_cluster3_worker_scale,
        )?;
    }

    Ok(GxtbKfockThreeClusterPostWorkerFoldOutput {
        descriptor_fold,
        post_cluster3_worker_descriptor,
        post_cluster3_worker_data_after_update: post_cluster3_worker_data,
    })
}

/// Replay the cache-backed three-cluster fold and following `fcn.0801667b` worker.
///
/// This is the cache-source counterpart to
/// [`gxtb_kfock_fold3_post`]:
/// it lowers already-recovered fan-in/current source caches into branch-checked
/// line-2541 source slots, then delegates the three-cluster and selected-slice
/// post-worker behavior to the reviewed explicit-slot boundary.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_caches<'a>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    cache_inputs: &'a [GxtbKfockOutlinedWorkerSourceViewSlotCacheInput<'a>],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    cluster3_current_density_source: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let source_view_slots = gxtb_kfock_worker_slots_from_caches(loop_input, cache_inputs)?;
    gxtb_kfock_fold3_post(
        basis,
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        &source_view_slots,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        cluster3_current_density_source,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the cache-backed post-cluster3 fold with full x64 descriptor fields.
///
/// This is the lower-bound-aware counterpart to
/// [`gxtb_kfock_fold3_post_caches`].
/// It preserves recovered `%rcx/%rdi` line-2541 cache-slot ordering, then
/// delegates the selected-slice update to the full `fcn.0801667b` descriptor
/// field bridge.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_caches_x64<'a>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    cache_inputs: &'a [GxtbKfockOutlinedWorkerSourceViewSlotCacheInput<'a>],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    cluster3_current_density_source: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let source_view_slots = gxtb_kfock_worker_slots_from_caches(loop_input, cache_inputs)?;
    gxtb_kfock_fold3_post_x64(
        basis,
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        &source_view_slots,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        cluster3_current_density_source,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the matrix-backed three-cluster fold and following `fcn.0801667b` worker.
///
/// This is the post-worker counterpart to
/// [`gxtb_kfock_fold3_matrices`].
/// It replaces hand-built line-2541 slots with recovered matrix cursor metadata
/// while leaving post-worker storage ownership explicit and caller-provided.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_matrices<'a>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    current_density_source: ArrayView2<'a, Real>,
    current_exchange_source: ArrayView2<'a, Real>,
    current_density_overlap_source: ArrayView2<'a, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let source_view_slots = gxtb_kfock_worker_slots_from_matrices(
        stage,
        current_density_source,
        current_exchange_source,
        current_density_overlap_source,
        loop_input,
        slot_inputs,
    )?;
    gxtb_kfock_fold3_post(
        basis,
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        &source_view_slots,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        current_density_source,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the matrix-backed complete-late-source fold and following `fcn.0801667b`.
///
/// This is the post-worker counterpart to
/// [`gxtb_kfock_fold3_matrices_complete`].
/// It preserves recovered matrix cursor metadata for the line-2541 worker,
/// keeps clusters 2 and 3 on descriptor-complete late Hadamard sources, and
/// then applies the caller-owned selected-slice `fcn.0801667b` update.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_matrices_complete<'slots, 'scales, 'sources>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    stage: &'slots GxtbKfockRecoveredPreWorkerStage,
    current_density_source: ArrayView2<'slots, Real>,
    current_exchange_source: ArrayView2<'slots, Real>,
    current_density_overlap_source: ArrayView2<'slots, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'scales>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    complete_sources: GxtbKfockHadamardCompleteSourceInputs<'sources>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    mut post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let descriptor_fold = gxtb_kfock_fold3_matrices_complete(
        basis,
        working_ao_fock_before,
        stage,
        current_density_source,
        current_exchange_source,
        current_density_overlap_source,
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )?;

    let post_cluster3_worker_descriptor = gxtb_kfock_post3_slice_desc_x64(
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
    )?;
    {
        let current_slice = gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(
            &mut post_cluster3_worker_data,
            post_cluster3_worker_descriptor,
        )?;
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
            current_slice,
            post_cluster3_worker_scale,
        )?;
    }

    Ok(GxtbKfockThreeClusterPostWorkerFoldOutput {
        descriptor_fold,
        post_cluster3_worker_descriptor,
        post_cluster3_worker_data_after_update: post_cluster3_worker_data,
    })
}

/// Replay the matrix-backed complete-late-source fold with full x64 post-worker fields.
///
/// This is the lower-bound-aware counterpart to
/// [`gxtb_kfock_fold3_post_matrices_complete`].
/// It preserves the descriptor-complete late Hadamard sources and applies the
/// recovered `arg4+0x408`/`arg4+0x3f0` selected-slice adjustment in the
/// following `fcn.0801667b` worker.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_matrices_complete_x64<'slots, 'scales, 'sources>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    stage: &'slots GxtbKfockRecoveredPreWorkerStage,
    current_density_source: ArrayView2<'slots, Real>,
    current_exchange_source: ArrayView2<'slots, Real>,
    current_density_overlap_source: ArrayView2<'slots, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'scales>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    complete_sources: GxtbKfockHadamardCompleteSourceInputs<'sources>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    mut post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let descriptor_fold = gxtb_kfock_fold3_matrices_complete(
        basis,
        working_ao_fock_before,
        stage,
        current_density_source,
        current_exchange_source,
        current_density_overlap_source,
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )?;

    let post_cluster3_worker_descriptor = gxtb_kfock_post3_slice_desc_x64_full(
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
    )?;
    {
        let current_slice = gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(
            &mut post_cluster3_worker_data,
            post_cluster3_worker_descriptor,
        )?;
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
            current_slice,
            post_cluster3_worker_scale,
        )?;
    }

    Ok(GxtbKfockThreeClusterPostWorkerFoldOutput {
        descriptor_fold,
        post_cluster3_worker_descriptor,
        post_cluster3_worker_data_after_update: post_cluster3_worker_data,
    })
}

/// Replay the matrix-backed post-cluster3 fold with full x64 `fcn.0801667b` fields.
///
/// This is the lower-bound-aware counterpart to
/// [`gxtb_kfock_fold3_post_matrices`].
/// It replaces hand-built line-2541 slots with recovered matrix cursor metadata,
/// then delegates the selected-slice update to the full descriptor-field fold.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_matrices_x64<'a>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    current_density_source: ArrayView2<'a, Real>,
    current_exchange_source: ArrayView2<'a, Real>,
    current_density_overlap_source: ArrayView2<'a, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let source_view_slots = gxtb_kfock_worker_slots_from_matrices(
        stage,
        current_density_source,
        current_exchange_source,
        current_density_overlap_source,
        loop_input,
        slot_inputs,
    )?;
    gxtb_kfock_fold3_post_x64(
        basis,
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        &source_view_slots,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        current_density_source,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        onsite_fx_density_overlap_diagonal_scales,
        onsite_fx_product_row_sum,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the three-cluster fold from binary-observed density/overlap roles.
///
/// This is the density/overlap counterpart to
/// [`gxtb_kfock_fold3_matrices`].
/// It lowers `density -> var_4a8/var_c80` and `overlap -> var_4a0` into a
/// recovered pre-worker stage, then keeps the late current `iStack_d0` and
/// cluster-2 backing storage explicit.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_density_overlap_factor(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockThreeClusterDescriptorFoldOutput> {
    let stage = gxtb_kfock_pre_stage_density_overlap_factor(
        density_spin_slice.clone(),
        overlap.clone(),
        density_overlap_scratch,
        one_based_density_column,
        source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    gxtb_kfock_fold3_matrices(
        basis,
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        overlap,
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )
}

/// Replay the three-cluster fold from density/overlap with `overlap` as source factor.
///
/// This folds the reviewed x64 product-source rule into the binary-observed
/// register mapping: `density -> var_4a8/var_c80`, `overlap -> var_4a0`, and
/// `var_4a0` also backs the `iStack_920 = var_760 * source_factor` product.
/// The late current `iStack_d0`, cluster-2 storage, and scale descriptors
/// remain caller-owned.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_density_overlap_s(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockThreeClusterDescriptorFoldOutput> {
    let stage = gxtb_kfock_pre_stage_density_overlap_s(
        density_spin_slice.clone(),
        overlap.clone(),
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    gxtb_kfock_fold3_matrices(
        basis,
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        overlap,
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )
}

/// Replay the overlap-backed density/overlap fold with complete late sources.
///
/// This is the density/overlap counterpart to
/// [`gxtb_kfock_fold3_matrices_complete`].
/// It builds the recovered pre-worker stage from `density -> var_4a8/var_c80`
/// and `overlap -> var_4a0`, uses `overlap` as the reviewed source-factor
/// product operand, and then enters the descriptor-complete late-source
/// Hadamard path for clusters 2 and 3.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_density_overlap_s_complete<'scales, 'sources>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'scales>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    complete_sources: GxtbKfockHadamardCompleteSourceInputs<'sources>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockThreeClusterDescriptorFoldOutput> {
    let stage = gxtb_kfock_pre_stage_density_overlap_s(
        density_spin_slice.clone(),
        overlap.clone(),
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    let source_view_slots = gxtb_kfock_worker_slots_from_matrices(
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        slot_inputs,
    )?;

    gxtb_kfock_fold3_complete(
        basis,
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        &source_view_slots,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        overlap,
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )
}

/// Replay the overlap-backed fold with binary-observed callsite source families.
///
/// This is the paper/source-family wrapper for the complete-late Hadamard path:
/// it derives the cluster-2 `0.5 * S * P * S` source family and cluster-3 `P`
/// source family from the density/overlap inputs, maps those families to the
/// recovered complete late-source descriptors, and then reuses the reviewed
/// descriptor-complete three-cluster fold.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_density_overlap_s_callsite(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockThreeClusterDescriptorFoldOutput> {
    let callsite_sources = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice.clone(),
        overlap.clone(),
    )?;
    let complete_sources = gxtb_kfock_complete_sources_from_callsite(&callsite_sources)?;

    gxtb_kfock_fold3_density_overlap_s_complete(
        basis,
        working_ao_fock_before,
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        current_exchange_source,
        tensor,
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
    )
}

/// Replay the overlap-backed complete-late fold and following `fcn.0801667b`.
///
/// This composes the density/overlap source recovery with the matrix-backed
/// complete-late post-worker boundary: `density -> var_4a8/var_c80`,
/// `overlap -> var_4a0`, and `overlap` also supplies the recovered
/// source-factor product operand before the descriptor-complete late-source
/// Hadamard clusters and selected-slice post-worker update run.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_density_overlap_s_complete<'scales, 'sources>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'scales>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    complete_sources: GxtbKfockHadamardCompleteSourceInputs<'sources>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let stage = gxtb_kfock_pre_stage_density_overlap_s(
        density_spin_slice.clone(),
        overlap.clone(),
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    gxtb_kfock_fold3_post_matrices_complete(
        basis,
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        overlap,
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the overlap-backed post-worker fold with binary-observed source families.
///
/// This extends the callsite-source-family fold through the following
/// `fcn.0801667b` selected-slice update. Cluster-2 and cluster-3 late sources
/// are derived from the same `P`/`S` families as the shell/atom/onsite callsite
/// captures, then routed through the reviewed descriptor-complete post-worker
/// path without changing the SI Eq. 153/159 operation order.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_density_overlap_s_callsite(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let callsite_sources = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice.clone(),
        overlap.clone(),
    )?;
    let complete_sources = gxtb_kfock_complete_sources_from_callsite(&callsite_sources)?;

    gxtb_kfock_fold3_post_density_overlap_s_complete(
        basis,
        working_ao_fock_before,
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        current_exchange_source,
        tensor,
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the overlap-backed complete-late fold with full x64 `fcn.0801667b` fields.
///
/// This is the lower-bound-aware counterpart to
/// [`gxtb_kfock_fold3_post_density_overlap_s_complete`].
/// It preserves the recovered `arg4+0x408`/`arg4+0x3f0` post-worker
/// adjustment while keeping `overlap` as both `var_4a0` and the
/// source-factor product operand before the descriptor-complete late-source
/// Hadamard clusters run.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_density_overlap_s_complete_x64<'scales, 'sources>(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'scales>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    complete_sources: GxtbKfockHadamardCompleteSourceInputs<'sources>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let stage = gxtb_kfock_pre_stage_density_overlap_s(
        density_spin_slice.clone(),
        overlap.clone(),
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    gxtb_kfock_fold3_post_matrices_complete_x64(
        basis,
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        overlap,
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the callsite-source-family post-worker fold with full x64 fields.
///
/// This is the lower-bound-aware counterpart to
/// [`gxtb_kfock_fold3_post_density_overlap_s_callsite`].
/// It derives the binary-observed cluster-2/3 source families from `P` and
/// `S`, maps them to descriptor-complete late sources, then delegates to the
/// full-x64 post-worker bridge.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_density_overlap_s_callsite_x64(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let callsite_sources = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice.clone(),
        overlap.clone(),
    )?;
    let complete_sources = gxtb_kfock_complete_sources_from_callsite(&callsite_sources)?;

    gxtb_kfock_fold3_post_density_overlap_s_complete_x64(
        basis,
        working_ao_fock_before,
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        current_exchange_source,
        tensor,
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the callsite-source-family post-worker fold into the AO-cache handoff.
///
/// This is the source-stage bridge from the binary-observed `P`/`S` Hadamard
/// source families through the full-x64 selected-slice worker into the reviewed
/// line-3220/3244 dense-exchange AO-cache handoff. SI Eq. 153/159 still define
/// the dense MFX/OFX equations; this helper only composes recovered storage
/// stages so the product-source producer can feed the same final handoff.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_dense_handoff_density_overlap_s_callsite_x64_sym(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    post_cluster3_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
    post_cluster3_worker_scale: Real,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    final_worker_scale: Real,
) -> Result<GxtbKfockCallsiteSourceFamilyDenseExchangeAoCacheHandoffOutput> {
    let stage = gxtb_kfock_pre_stage_density_overlap_s(
        density_spin_slice.clone(),
        overlap.clone(),
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let callsite_sources = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice.clone(),
        overlap.clone(),
    )?;
    let complete_sources = gxtb_kfock_complete_sources_from_callsite(&callsite_sources)?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();

    let post_worker_fold = gxtb_kfock_fold3_post_matrices_complete_x64(
        basis,
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        overlap,
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        post_cluster3_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )?;
    let ao_cache_handoff = gxtb_kfock_dense_handoff_fold3_post_sym(
        overlap,
        &stage.source_stage,
        &post_worker_fold,
        dense_exchange_product_scratch,
        scatter_target_indices,
        final_worker_scale,
    )?;

    Ok(
        GxtbKfockCallsiteSourceFamilyDenseExchangeAoCacheHandoffOutput {
            post_worker_fold,
            ao_cache_handoff,
        },
    )
}

/// Replay the overlap-backed density/overlap fold and following `fcn.0801667b`.
///
/// This is the post-worker counterpart to
/// [`gxtb_kfock_fold3_density_overlap_s`]:
/// it keeps `overlap` as the recovered `var_4a0` source factor, then applies
/// the selected post-cluster3 worker slice with caller-owned descriptor data.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_density_overlap_s(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let stage = gxtb_kfock_pre_stage_density_overlap_s(
        density_spin_slice.clone(),
        overlap.clone(),
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    gxtb_kfock_fold3_post_matrices(
        basis,
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        overlap,
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the overlap-backed density/overlap fold with full x64 `fcn.0801667b` fields.
///
/// This preserves the recovered `arg4+0x408`/`arg4+0x3f0` lower-bound
/// adjustment while using `overlap`/`var_4a0` as the line-2084/2254 source
/// factor for `iStack_920`.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_density_overlap_s_x64(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let stage = gxtb_kfock_pre_stage_density_overlap_s(
        density_spin_slice.clone(),
        overlap.clone(),
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    gxtb_kfock_fold3_post_matrices_x64(
        basis,
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        overlap,
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the post-cluster3 fold from binary-observed density/overlap roles.
///
/// This is the density/overlap counterpart to
/// [`gxtb_kfock_fold3_post_matrices`].
/// It lowers the reviewed `density -> var_4a8/var_c80` and
/// `overlap -> var_4a0` source-producer boundary into a recovered pre-worker
/// stage, then keeps the late current `iStack_d0`, cluster-2 backing storage,
/// and post-worker descriptor storage explicit.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_density_overlap_factor(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let stage = gxtb_kfock_pre_stage_density_overlap_factor(
        density_spin_slice.clone(),
        overlap.clone(),
        density_overlap_scratch,
        one_based_density_column,
        source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    gxtb_kfock_fold3_post_matrices(
        basis,
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        overlap,
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the density/overlap post-cluster3 fold with full x64 descriptor fields.
///
/// This is the lower-bound-aware counterpart to
/// [`gxtb_kfock_fold3_post_density_overlap_factor`].
/// It preserves the binary-observed `density -> var_4a8/var_c80` and
/// `overlap -> var_4a0` source-producer boundary, then delegates the selected
/// post-worker slice to the full `fcn.0801667b` descriptor-field bridge.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_fold3_post_density_overlap_factor_x64(
    basis: &BasisSet,
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
    scales: &GxtbKfockHadamardClusterScaleSet<'_>,
    exchange_source_data: Vec<Real>,
    cluster2_descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    post_cluster3_worker_data: Vec<Real>,
    post_cluster3_worker_fixed_index: isize,
    post_cluster3_worker_fields: GxtbKfockPostCluster3WorkerX64FullDescriptorFields,
    post_cluster3_worker_scale: Real,
) -> Result<GxtbKfockThreeClusterPostWorkerFoldOutput> {
    let stage = gxtb_kfock_pre_stage_density_overlap_factor(
        density_spin_slice.clone(),
        overlap.clone(),
        density_overlap_scratch,
        one_based_density_column,
        source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    gxtb_kfock_fold3_post_matrices_x64(
        basis,
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
        scales,
        exchange_source_data,
        cluster2_descriptor,
        overlap,
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch,
        half_daxpy_workspace_scratch,
        scatter_target,
        scatter_target_indices,
        post_cluster3_worker_data,
        post_cluster3_worker_fixed_index,
        post_cluster3_worker_fields,
        post_cluster3_worker_scale,
    )
}

/// Replay the line-2541 outlined worker against the caller-provided var_710 matrix.
///
/// The worker API exposes primary and mirror one-dimensional descriptor tails.
/// At this boundary both are backed by the same descriptor-shaped matrix image;
/// mirror writes are merged back by changed index after the worker validates and
/// applies the recovered slot order.
pub fn gxtb_kfock_rewrite_ao_fock(
    working_ao_fock_before: ArrayView2<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    source_view_slots: &[GxtbKfockOutlinedWorkerSourceViewSlot<'_>],
) -> Result<Array2<Real>> {
    let shape = working_ao_fock_before.dim();
    let initial = working_ao_fock_before.iter().copied().collect::<Vec<_>>();
    for (index, value) in initial.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-2541 var_710 element {index} must be finite, got {value}"
            )));
        }
    }

    let mut primary_output = initial.clone();
    let mut mirror_output = initial.clone();
    gxtb_get_kfock_outlined_worker_apply_source_view_slots(
        ArrayViewMut1::from(&mut primary_output[..]),
        ArrayViewMut1::from(&mut mirror_output[..]),
        loop_input,
        tail_weight_views,
        source_view_slots,
    )?;

    let mut merged = primary_output;
    for (index, (&before, &mirror)) in initial.iter().zip(mirror_output.iter()).enumerate() {
        if mirror != before {
            merged[index] = mirror;
        }
    }

    Array2::from_shape_vec(shape, merged).map_err(|err| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock line-2541 var_710 rewrite shape is invalid: {err}"
        ))
    })
}

/// Replay the line-2541 `var_710` rewrite from recovered source-view caches.
///
/// This is only the cache-to-worker orchestration boundary: it binds recovered
/// fan-in/current source caches to branch-checked source slots, then delegates
/// all accumulator and mirror-merge behavior to
/// [`gxtb_kfock_rewrite_ao_fock`].
pub fn gxtb_kfock_rewrite_ao_fock_caches<'a>(
    working_ao_fock_before: ArrayView2<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    cache_inputs: &'a [GxtbKfockOutlinedWorkerSourceViewSlotCacheInput<'a>],
) -> Result<Array2<Real>> {
    let source_view_slots = gxtb_kfock_worker_slots_from_caches(loop_input, cache_inputs)?;
    gxtb_kfock_rewrite_ao_fock(
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        &source_view_slots,
    )
}

/// Replay the line-2541 `var_710` rewrite from recovered current matrices.
///
/// This composes the matrix-backed source-slot bridge with the reviewed
/// line-2541 worker rewrite. It remains a descriptor-level parity boundary:
/// source-window selection and branch order are checked, but the recovered
/// Hadamard branch is still not promoted into the default SCF exchange path.
pub fn gxtb_kfock_rewrite_ao_fock_matrices<'a>(
    working_ao_fock_before: ArrayView2<'_, Real>,
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    current_density_source: ArrayView2<'a, Real>,
    current_exchange_source: ArrayView2<'a, Real>,
    current_density_overlap_source: ArrayView2<'a, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
) -> Result<Array2<Real>> {
    let source_view_slots = gxtb_kfock_worker_slots_from_matrices(
        stage,
        current_density_source,
        current_exchange_source,
        current_density_overlap_source,
        loop_input,
        slot_inputs,
    )?;
    gxtb_kfock_rewrite_ao_fock(
        working_ao_fock_before,
        loop_input,
        tail_weight_views,
        &source_view_slots,
    )
}

/// Replay the line-2541 `var_710` rewrite from binary-observed density/overlap roles.
///
/// ARM64 `mfx-get_kfock` fixtures identify `x3 = density` and `x4 = overlap`;
/// the x64 decompile lowers those to `var_4a8/var_c80` and `var_4a0`. This
/// bridge builds the recovered pre-worker stage from that mapping, keeps the
/// current `iStack_d0` matrix explicit, and then delegates to the matrix-backed
/// line-2541 worker rewrite. It still does not assign final BO/onsite-RI
/// chemistry labels or enable the recovered Hadamard branch in default SCF.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_rewrite_ao_fock_density_overlap_factor(
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
) -> Result<Array2<Real>> {
    let stage = gxtb_kfock_pre_stage_density_overlap_factor(
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        one_based_density_column,
        source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    gxtb_kfock_rewrite_ao_fock_matrices(
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
    )
}

/// Replay the line-2541 `var_710` rewrite from density/overlap with overlap as source factor.
///
/// This removes the hand-built source-factor descriptor from the line-2541
/// boundary by using the reviewed `var_4a0` product-source path:
/// `iStack_920 = var_760_after_line1468 * overlap`. The worker stage remains a
/// non-SCF bridge and keeps current `iStack_d0` plus slot descriptors explicit.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_rewrite_ao_fock_density_overlap_s(
    working_ao_fock_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    current_exchange_source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
) -> Result<Array2<Real>> {
    let stage = gxtb_kfock_pre_stage_density_overlap_s(
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        one_based_density_column,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )?;
    let current_density_source = density_spin_slice.to_owned();
    let current_exchange_source = current_exchange_source.to_owned();
    gxtb_kfock_rewrite_ao_fock_matrices(
        working_ao_fock_before,
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_after_line1468.view(),
        loop_input,
        tail_weight_views,
        slot_inputs,
    )
}

/// Build Hadamard alias inputs from recovered pre-worker and current-source descriptors.
///
/// This is the first bridge that consumes the late cluster-2/cluster-3 pointer
/// arithmetic directly. It still routes through
/// [`gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage`], so the
/// recovered `var_760` shape remains the single contract for the three source
/// matrices before any Hadamard AO writeback can happen.
pub fn gxtb_kfock_alias_inputs_from_descriptors<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    cluster2_exchange_source_data: &'a [Real],
    cluster2_input: GxtbKfockHadamardCluster2SourceDescriptorInput,
    cluster3_density_source_data: &'a [Real],
    cluster3_input: GxtbKfockHadamardCluster3SourceDescriptorInput,
) -> Result<GxtbKfockHadamardAliasInputs<'a>> {
    let cluster2_current_exchange_source =
        gxtb_get_kfock_hadamard_cluster2_current_exchange_source_view(
            cluster2_exchange_source_data,
            cluster2_input,
        )?;
    let cluster3_current_density_source =
        gxtb_get_kfock_hadamard_cluster3_current_density_source_view(
            cluster3_density_source_data,
            cluster3_input,
        )?;
    gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage(
        stage,
        cluster2_current_exchange_source,
        cluster3_current_density_source,
    )
}

fn gxtb_get_kfock_hadamard_current_source_view<'a>(
    data: &'a [Real],
    label: &str,
    base_offset: usize,
    rows: usize,
    cols: usize,
    row_stride: isize,
    col_stride: isize,
) -> Result<ArrayView2<'a, Real>> {
    if rows == 0 || cols == 0 {
        return Err(Error::InvalidInput(format!(
            "{label} dimensions must be nonzero, got {rows}x{cols}"
        )));
    }
    let row_stride = checked_positive_descriptor_value(&format!("{label} row stride"), row_stride)?;
    let col_stride =
        checked_positive_descriptor_value(&format!("{label} column stride"), col_stride)?;
    let max_row_offset = (rows - 1).checked_mul(row_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{label} row offset overflow: {} * {row_stride}",
            rows - 1
        ))
    })?;
    let max_col_offset = (cols - 1).checked_mul(col_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{label} column offset overflow: {} * {col_stride}",
            cols - 1
        ))
    })?;
    let max_offset = base_offset
        .checked_add(max_row_offset)
        .and_then(|value| value.checked_add(max_col_offset))
        .ok_or_else(|| Error::InvalidInput(format!("{label} max offset overflow")))?;
    if max_offset >= data.len() {
        return Err(Error::InvalidInput(format!(
            "{label} view reaches element {max_offset}, outside data length {}",
            data.len()
        )));
    }

    ArrayView2::from_shape(
        (rows, cols).strides((row_stride, col_stride)),
        &data[base_offset..],
    )
    .map_err(|err| Error::InvalidInput(format!("{label} shape is invalid: {err}")))
}

fn gxtb_get_kfock_hadamard_current_source_view_mut<'a>(
    data: &'a mut [Real],
    label: &str,
    base_offset: usize,
    rows: usize,
    cols: usize,
    row_stride: isize,
    col_stride: isize,
) -> Result<ArrayViewMut2<'a, Real>> {
    if rows == 0 || cols == 0 {
        return Err(Error::InvalidInput(format!(
            "{label} dimensions must be nonzero, got {rows}x{cols}"
        )));
    }
    let row_stride = checked_positive_descriptor_value(&format!("{label} row stride"), row_stride)?;
    let col_stride =
        checked_positive_descriptor_value(&format!("{label} column stride"), col_stride)?;
    let max_row_offset = (rows - 1).checked_mul(row_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{label} row offset overflow: {} * {row_stride}",
            rows - 1
        ))
    })?;
    let max_col_offset = (cols - 1).checked_mul(col_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{label} column offset overflow: {} * {col_stride}",
            cols - 1
        ))
    })?;
    let max_offset = base_offset
        .checked_add(max_row_offset)
        .and_then(|value| value.checked_add(max_col_offset))
        .ok_or_else(|| Error::InvalidInput(format!("{label} max offset overflow")))?;
    if max_offset >= data.len() {
        return Err(Error::InvalidInput(format!(
            "{label} view reaches element {max_offset}, outside data length {}",
            data.len()
        )));
    }

    ArrayViewMut2::from_shape(
        (rows, cols).strides((row_stride, col_stride)),
        &mut data[base_offset..],
    )
    .map_err(|err| Error::InvalidInput(format!("{label} mutable shape is invalid: {err}")))
}

fn checked_nonnegative_descriptor_value(label: &str, value: isize) -> Result<usize> {
    if value < 0 {
        return Err(Error::InvalidInput(format!(
            "{label} must be nonnegative, got {value}"
        )));
    }
    Ok(value as usize)
}

fn checked_positive_descriptor_value(label: &str, value: isize) -> Result<usize> {
    if value <= 0 {
        return Err(Error::InvalidInput(format!(
            "{label} must be positive, got {value}"
        )));
    }
    Ok(value as usize)
}

fn checked_real_byte_stride_to_element_stride(label: &str, byte_stride: isize) -> Result<isize> {
    if byte_stride <= 0 {
        return Err(Error::InvalidInput(format!(
            "{label} must be positive, got {byte_stride}"
        )));
    }
    let real_size = isize::try_from(std::mem::size_of::<Real>())
        .map_err(|_| Error::InvalidInput("Real byte size exceeds isize range".to_string()))?;
    if byte_stride % real_size != 0 {
        return Err(Error::InvalidInput(format!(
            "{label} must be a multiple of sizeof(Real)={real_size}, got {byte_stride}"
        )));
    }
    Ok(byte_stride / real_size)
}

const GXTB_KFOCK_CLUSTER2_SOURCE_ALIAS_DESCRIPTORS: [GxtbKfockRecoveredDescriptor; 3] = [
    GxtbKfockRecoveredDescriptor::IStackBc0,
    GxtbKfockRecoveredDescriptor::IStackB60,
    GxtbKfockRecoveredDescriptor::IStackB00,
];

const GXTB_KFOCK_CLUSTER3_SOURCE_ALIAS_DESCRIPTORS: [GxtbKfockRecoveredDescriptor; 3] = [
    GxtbKfockRecoveredDescriptor::IStackAa0,
    GxtbKfockRecoveredDescriptor::IStackA40,
    GxtbKfockRecoveredDescriptor::IStack9e0,
];

const GXTB_KFOCK_CLUSTER2_SOURCE_ALIAS_LINES: [usize; 3] = [2863, 2907, 2921];
const GXTB_KFOCK_CLUSTER3_SOURCE_ALIAS_LINES: [usize; 4] = [3102, 3112, 3144, 3152];

const GXTB_KFOCK_HADAMARD_SOURCE_ALIASES: [GxtbKfockHadamardSourceAlias; 2] = [
    GxtbKfockHadamardSourceAlias {
        descriptors: &GXTB_KFOCK_CLUSTER2_SOURCE_ALIAS_DESCRIPTORS,
        source_base: GxtbKfockRecoveredDescriptor::IStackD0,
        pointer_expression: "(loop_index - lower_bound) * stride + base",
        evidence_lines: &GXTB_KFOCK_CLUSTER2_SOURCE_ALIAS_LINES,
    },
    GxtbKfockHadamardSourceAlias {
        descriptors: &GXTB_KFOCK_CLUSTER3_SOURCE_ALIAS_DESCRIPTORS,
        source_base: GxtbKfockRecoveredDescriptor::Var4A8,
        pointer_expression: "(loop_index - 1) * stride + base",
        evidence_lines: &GXTB_KFOCK_CLUSTER3_SOURCE_ALIAS_LINES,
    },
];

/// Recovered source-alias groups feeding finite `get_kfock` Hadamard clusters.
pub fn gxtb_get_kfock_hadamard_source_aliases() -> &'static [GxtbKfockHadamardSourceAlias] {
    &GXTB_KFOCK_HADAMARD_SOURCE_ALIASES
}

/// Populate descriptor-named Hadamard sources from a pre-worker stage and complete sources.
///
/// Cluster 1 owns `var_760` from the recovered pre-worker source stage. The
/// later cluster-2/3 descriptors stay independent here, so source-producer
/// wiring can supply BO/onsite-RI/onsite-FX fields without passing through the
/// older current-matrix alias collapse.
pub fn gxtb_kfock_hadamard_sources_complete<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    inputs: GxtbKfockHadamardCompleteSourceInputs<'a>,
) -> Result<GxtbKfockHadamardDescriptorSources<'a>> {
    let shape = stage.source_stage.density_overlap_after_line1468.dim();
    validate_gxtb_kfock_complete_hadamard_source(
        "iStack_bc0",
        inputs.cluster2_shell_source,
        shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source("iStack_b60", inputs.cluster2_atom_source, shape)?;
    validate_gxtb_kfock_complete_hadamard_source(
        "iStack_b00",
        inputs.cluster2_onsite_source,
        shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source(
        "iStack_aa0",
        inputs.cluster3_shell_source,
        shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source("iStack_a40", inputs.cluster3_atom_source, shape)?;
    validate_gxtb_kfock_complete_hadamard_source(
        "iStack_9e0",
        inputs.cluster3_onsite_source,
        shape,
    )?;

    Ok(GxtbKfockHadamardDescriptorSources {
        density_overlap_source_matrix: Some(
            stage.source_stage.density_overlap_after_line1468.view(),
        ),
        cluster2_shell_source: Some(inputs.cluster2_shell_source),
        cluster2_atom_source: Some(inputs.cluster2_atom_source),
        cluster2_onsite_source: Some(inputs.cluster2_onsite_source),
        cluster3_shell_source: Some(inputs.cluster3_shell_source),
        cluster3_atom_source: Some(inputs.cluster3_atom_source),
        cluster3_onsite_source: Some(inputs.cluster3_onsite_source),
    })
}

fn validate_gxtb_kfock_complete_hadamard_source(
    label: &str,
    source: ArrayView2<'_, Real>,
    expected_shape: (usize, usize),
) -> Result<()> {
    if source.dim() != expected_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock complete Hadamard source {label} shape {:?} does not match recovered var_760 shape {:?}",
            source.dim(),
            expected_shape
        )));
    }
    for ((row, col), &value) in source.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock complete Hadamard source {label}({row},{col}) must be finite, got {value}"
            )));
        }
    }
    Ok(())
}

/// Convert binary-observed Hadamard source families into descriptor-complete late inputs.
///
/// Shell/atom/onsite callsite captures expose three source families: cluster 1
/// supplies the pre-worker source, cluster 2 uses `0.5 * S * P * S`, and
/// cluster 3 uses `P`. This helper maps the cluster-2/3 source families onto
/// the recovered descriptor-complete late-source slots without assigning new
/// chemistry beyond SI Eq. 153/159.
pub fn gxtb_kfock_complete_sources_from_callsite<'a>(
    sources: &'a GxtbKfockHadamardCallsiteSourceMatrices,
) -> Result<GxtbKfockHadamardCompleteSourceInputs<'a>> {
    let shape = sources.cluster1_overlap_density.dim();
    validate_gxtb_kfock_complete_hadamard_source(
        "cluster-1 callsite var_760",
        sources.cluster1_overlap_density.view(),
        shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source(
        "cluster-2 callsite source",
        sources.cluster2_overlap_density_overlap.view(),
        shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source(
        "cluster-3 callsite source",
        sources.cluster3_density.view(),
        shape,
    )?;

    Ok(GxtbKfockHadamardCompleteSourceInputs {
        cluster2_shell_source: sources.cluster2_overlap_density_overlap.view(),
        cluster2_atom_source: sources.cluster2_overlap_density_overlap.view(),
        cluster2_onsite_source: sources.cluster2_overlap_density_overlap.view(),
        cluster3_shell_source: sources.cluster3_density.view(),
        cluster3_atom_source: sources.cluster3_density.view(),
        cluster3_onsite_source: sources.cluster3_density.view(),
    })
}

/// Convert recovered current-matrix aliases into descriptor-complete late inputs.
///
/// This is a compatibility bridge for callers that have only the reviewed x64
/// alias evidence: cluster 2 maps `iStack_bc0`, `iStack_b60`, and
/// `iStack_b00` to the selected current `iStack_d0` view, while cluster 3 maps
/// `iStack_aa0`, `iStack_a40`, and `iStack_9e0` to the selected current
/// `var_4a8` view. It does not assign final BO/onsite-RI/onsite-FX producer
/// labels; descriptor-complete producer wiring should call
/// [`gxtb_kfock_hadamard_sources_complete`]
/// with independent source views.
pub fn gxtb_get_kfock_hadamard_complete_sources_from_recovered_aliases<'a>(
    stage: &GxtbKfockRecoveredPreWorkerStage,
    inputs: GxtbKfockHadamardAliasInputs<'a>,
) -> Result<GxtbKfockHadamardCompleteSourceInputs<'a>> {
    let shape = stage.source_stage.density_overlap_after_line1468.dim();
    if let Some(density_overlap_source_matrix) = inputs.density_overlap_source_matrix {
        validate_gxtb_kfock_complete_hadamard_source(
            "var_760 alias",
            density_overlap_source_matrix,
            shape,
        )?;
    }
    let cluster2_current_exchange_source =
        inputs.cluster2_current_exchange_source.ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB get_kfock cluster-2 current iStack_d0 alias source is missing".to_string(),
            )
        })?;
    let cluster3_current_density_source =
        inputs.cluster3_current_density_source.ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB get_kfock cluster-3 current var_4a8 alias source is missing".to_string(),
            )
        })?;
    validate_gxtb_kfock_complete_hadamard_source(
        "cluster-2 current iStack_d0 alias",
        cluster2_current_exchange_source,
        shape,
    )?;
    validate_gxtb_kfock_complete_hadamard_source(
        "cluster-3 current var_4a8 alias",
        cluster3_current_density_source,
        shape,
    )?;

    Ok(GxtbKfockHadamardCompleteSourceInputs {
        cluster2_shell_source: cluster2_current_exchange_source,
        cluster2_atom_source: cluster2_current_exchange_source,
        cluster2_onsite_source: cluster2_current_exchange_source,
        cluster3_shell_source: cluster3_current_density_source,
        cluster3_atom_source: cluster3_current_density_source,
        cluster3_onsite_source: cluster3_current_density_source,
    })
}

/// Populate descriptor-named Hadamard sources from recovered alias groups.
///
/// The decompiled finite branch computes cluster-2 descriptors `iStack_bc0`,
/// `iStack_b60`, and `iStack_b00` from the same current `iStack_d0` slice.
/// Cluster-3 descriptors `iStack_aa0`, `iStack_a40`, and `iStack_9e0` likewise
/// point at the same current `var_4a8` slice. This helper ports only that
/// descriptor aliasing so callers can feed the existing cluster builder without
/// duplicating the mapping.
pub fn gxtb_get_kfock_hadamard_descriptor_sources_from_recovered_aliases<'a>(
    inputs: GxtbKfockHadamardAliasInputs<'a>,
) -> GxtbKfockHadamardDescriptorSources<'a> {
    GxtbKfockHadamardDescriptorSources {
        density_overlap_source_matrix: inputs.density_overlap_source_matrix,
        cluster2_shell_source: inputs.cluster2_current_exchange_source,
        cluster2_atom_source: inputs.cluster2_current_exchange_source,
        cluster2_onsite_source: inputs.cluster2_current_exchange_source,
        cluster3_shell_source: inputs.cluster3_current_density_source,
        cluster3_atom_source: inputs.cluster3_current_density_source,
        cluster3_onsite_source: inputs.cluster3_current_density_source,
    }
}

/// Scale tensors and prefactors used when assembling recovered Hadamard clusters.
///
/// The x64 call contract fixes which helper is called and which descriptor is
/// its source. This struct keeps the numerical scale arrays and prefactors
/// explicit because some literal selectors still need final chemistry assignment
/// before full `get_kfock` parity can be claimed.
#[derive(Debug, Clone)]
pub struct GxtbKfockHadamardScaleInputs<'a> {
    pub shell_scale: ArrayView2<'a, Real>,
    pub atom_scale: ArrayView2<'a, Real>,
    pub onsite_fx_tensor: ArrayView4<'a, Real>,
    pub onsite_ri_tensor: ArrayView4<'a, Real>,
    pub shell_prefactor: Real,
    pub atom_prefactor: Real,
    pub onsite_fx_prefactor: Real,
    pub onsite_ri_prefactor: Real,
}

/// Scale and tensor views before recovered x64 literal prefactors are applied.
#[derive(Debug, Clone)]
pub struct GxtbKfockHadamardScaleViews<'a> {
    pub shell_scale: ArrayView2<'a, Real>,
    pub atom_scale: ArrayView2<'a, Real>,
    pub onsite_fx_tensor: ArrayView4<'a, Real>,
    pub onsite_ri_tensor: ArrayView4<'a, Real>,
}

/// Table-backed cluster-1 scale fields with unresolved shell-pair scale input.
///
/// The reviewed `get_kfock` cluster-1 calls read BO, onsite-FX, and onsite-RI
/// scales from the primary exchange object as `iVar43 + 0x350`,
/// `iVar43 + 0x1a0`, and `iVar43 + 0x290`. The onsite slots have table-backed
/// Rust builders. The BO matrix is the current finite `get_gbocorr_0d` table
/// wrapper for the BO correction scale descriptor; x64 stores that descriptor
/// at `+0x350`, while ARM64 stores the same source-level role at `+0x310`.
/// The shell-pair scale is passed as visible arg4 `iStack_d0 + 0x140` and
/// remains explicit because that descriptor is current workspace state, while
/// visible arg1 `iVar47 + 0x4c` is only the shell extent descriptor for
/// `fcn.08031839`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockCluster1ScaleFields {
    pub atom_bond_order_damping_matrix: Array2<Real>,
    pub onsite_fock_exchange_tensor: Array4<Real>,
    pub onsite_rotational_invariance_tensor: Array4<Real>,
}

impl GxtbKfockCluster1ScaleFields {
    /// Build known cluster-1 scale slots from recovered g-xTB tables.
    pub fn from_gxtb_tables(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let fields = Self {
            atom_bond_order_damping_matrix: gxtb_bocorr_damping_matrix_from_tables(structure)?,
            onsite_fock_exchange_tensor: gxtb_fock_onsite_fx_scaling_tensor_from_tables(
                structure, basis,
            )?,
            onsite_rotational_invariance_tensor: gxtb_fock_onsite_ri_scaling_tensor_from_tables(
                basis,
            )?,
        };
        fields.validate_against_basis(basis)?;
        Ok(fields)
    }

    /// Return cluster-1 scale views, keeping shell-pair scale arg4 `0x140` explicit.
    pub fn cluster1_scale_views<'a>(
        &'a self,
        basis: &BasisSet,
        shell_pair_scale: ArrayView2<'a, Real>,
    ) -> Result<GxtbKfockHadamardScaleViews<'a>> {
        self.validate_against_basis(basis)?;
        if shell_pair_scale.dim() != (basis.nsh, basis.nsh) {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 shell scale arg4 slot 0x140 must have shape ({}, {}), got {:?}",
                basis.nsh,
                basis.nsh,
                shell_pair_scale.dim()
            )));
        }
        Ok(GxtbKfockHadamardScaleViews {
            shell_scale: shell_pair_scale,
            atom_scale: self.atom_bond_order_damping_matrix.view(),
            onsite_fx_tensor: self.onsite_fock_exchange_tensor.view(),
            onsite_ri_tensor: self.onsite_rotational_invariance_tensor.view(),
        })
    }

    /// Attach recovered cluster-1 x64 literal prefactors to the known scale slots.
    pub fn cluster1_scale_inputs_from_recovered_literals<'a>(
        &'a self,
        basis: &BasisSet,
        shell_pair_scale: ArrayView2<'a, Real>,
    ) -> Result<GxtbKfockHadamardScaleInputs<'a>> {
        let views = self.cluster1_scale_views(basis, shell_pair_scale)?;
        Ok(gxtb_get_kfock_hadamard_recovered_literal_prefactors()
            .cluster1
            .with_scale_views(views))
    }

    fn validate_against_basis(&self, basis: &BasisSet) -> Result<()> {
        let (max_shells, nat) =
            validate_gxtb_fock_atom_shell_basis(basis, "cluster-1 scale fields")?;
        if self.atom_bond_order_damping_matrix.dim() != (nat, nat) {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 BO scale slot 0x350 must have shape ({nat}, {nat}), got {:?}",
                self.atom_bond_order_damping_matrix.dim()
            )));
        }
        let expected_tensor_shape = (max_shells, max_shells, nat, nat);
        if self.onsite_fock_exchange_tensor.dim() != expected_tensor_shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 onsite-FX tensor slot 0x1a0 must have shape {:?}, got {:?}",
                expected_tensor_shape,
                self.onsite_fock_exchange_tensor.dim()
            )));
        }
        if self.onsite_rotational_invariance_tensor.dim() != expected_tensor_shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 onsite-RI tensor slot 0x290 must have shape {:?}, got {:?}",
                expected_tensor_shape,
                self.onsite_rotational_invariance_tensor.dim()
            )));
        }
        Ok(())
    }
}

/// Recovered literal prefactors for one `get_kfock` Hadamard cluster.
///
/// These values come from the x64 `src_tblite_exchange_fock.f90.o` rodata
/// entries referenced by the helper calls:
/// `__NLITPACK_1.0.3.a = 1.0`, `__NLITPACK_2.0.3.a = -4.0`,
/// `__NLITPACK_0.0.3.a = 0.5`, and `__NLITPACK_4.0.3.a = -2.0`.
/// Cluster-1 onsite-FX also passes `__NLITPACK_3.0.3.a = -1` as a recovered
/// integer selector; it is tracked here as selector metadata, not as a `Real`
/// multiplier for the safe AO helper.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockHadamardLiteralPrefactors {
    pub shell_prefactor: Real,
    pub atom_prefactor: Option<Real>,
    pub onsite_fx_prefactor: Real,
    pub onsite_ri_prefactor: Real,
    pub onsite_fx_aux_selector: Option<i32>,
}

impl GxtbKfockHadamardLiteralPrefactors {
    fn with_scale_views<'a>(
        self,
        views: GxtbKfockHadamardScaleViews<'a>,
    ) -> GxtbKfockHadamardScaleInputs<'a> {
        GxtbKfockHadamardScaleInputs {
            shell_scale: views.shell_scale,
            atom_scale: views.atom_scale,
            onsite_fx_tensor: views.onsite_fx_tensor,
            onsite_ri_tensor: views.onsite_ri_tensor,
            shell_prefactor: self.shell_prefactor,
            atom_prefactor: self.atom_prefactor.unwrap_or(0.0),
            onsite_fx_prefactor: self.onsite_fx_prefactor,
            onsite_ri_prefactor: self.onsite_ri_prefactor,
        }
    }
}

/// Recovered literal-prefactor set for the three finite `get_kfock` clusters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockHadamardClusterLiteralPrefactorSet {
    pub cluster1: GxtbKfockHadamardLiteralPrefactors,
    pub cluster2: GxtbKfockHadamardLiteralPrefactors,
    pub cluster3: GxtbKfockHadamardLiteralPrefactors,
}

/// Return x64 literal Hadamard prefactors recovered from `get_kfock`.
///
/// Evidence anchors:
/// - cluster 1: `0x0801539b`, `0x08015418`, `0x08015445`,
///   `0x08015453`, and `0x080154a0`.
/// - cluster 2: `0x08015998`, `0x080159d9`, and `0x08015b28`.
/// - cluster 3: `0x08015fea`, `0x0801607c`, and `0x080160dd`.
pub fn gxtb_get_kfock_hadamard_recovered_literal_prefactors(
) -> GxtbKfockHadamardClusterLiteralPrefactorSet {
    GxtbKfockHadamardClusterLiteralPrefactorSet {
        cluster1: GxtbKfockHadamardLiteralPrefactors {
            shell_prefactor: 1.0,
            atom_prefactor: Some(-4.0),
            onsite_fx_prefactor: 0.5,
            onsite_ri_prefactor: -2.0,
            onsite_fx_aux_selector: Some(-1),
        },
        cluster2: GxtbKfockHadamardLiteralPrefactors {
            shell_prefactor: 1.0,
            atom_prefactor: None,
            onsite_fx_prefactor: 0.5,
            onsite_ri_prefactor: -2.0,
            onsite_fx_aux_selector: None,
        },
        cluster3: GxtbKfockHadamardLiteralPrefactors {
            shell_prefactor: 1.0,
            atom_prefactor: None,
            onsite_fx_prefactor: 0.5,
            onsite_ri_prefactor: -2.0,
            onsite_fx_aux_selector: None,
        },
    }
}

/// Decompiled object/source labels for one cluster's scale and tensor inputs.
///
/// These labels are recovered x64 expressions such as `iVar43 + 0x1a0` or
/// `iVar28`. They are deliberately separate from the ndarray views because the
/// safe Rust test fixtures can reuse arrays while still checking that future
/// source-producer wiring names the same binary object source as the reviewed
/// `get_kfock` slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GxtbKfockHadamardScaleSourceLabels {
    pub shell_scale: Option<&'static str>,
    pub atom_scale: Option<&'static str>,
    pub onsite_fx_tensor: Option<&'static str>,
    pub onsite_ri_tensor: Option<&'static str>,
}

/// Per-cluster recovered source labels for the Hadamard scale/tensor views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockHadamardClusterScaleSourceLabelSet {
    pub cluster1: GxtbKfockHadamardScaleSourceLabels,
    pub cluster2: GxtbKfockHadamardScaleSourceLabels,
    pub cluster3: GxtbKfockHadamardScaleSourceLabels,
}

impl GxtbKfockHadamardClusterScaleSourceLabelSet {
    fn get(&self, kind: GxtbKfockHadamardClusterKind) -> &GxtbKfockHadamardScaleSourceLabels {
        match kind {
            GxtbKfockHadamardClusterKind::Cluster1 => &self.cluster1,
            GxtbKfockHadamardClusterKind::Cluster2 => &self.cluster2,
            GxtbKfockHadamardClusterKind::Cluster3 => &self.cluster3,
        }
    }
}

/// Per-cluster scale/tensor sources for recovered `get_kfock` Hadamard helpers.
///
/// The x64 finite branch does not use one shared hidden helper object for every
/// Hadamard cluster: cluster 1 reads the primary exchange object, cluster 2
/// reads the current `iStack_d0`/secondary object family, and cluster 3 reads
/// the current `var_4a8`/tertiary object family. Keeping those scale views
/// separate is required before the decompiled producer chain can be wired
/// without collapsing distinct onsite-FX/onsite-RI sources into one tensor.
#[derive(Debug, Clone)]
pub struct GxtbKfockHadamardClusterScaleSet<'a> {
    pub cluster1: GxtbKfockHadamardScaleInputs<'a>,
    pub cluster2: GxtbKfockHadamardScaleInputs<'a>,
    pub cluster3: GxtbKfockHadamardScaleInputs<'a>,
}

impl<'a> GxtbKfockHadamardClusterScaleSet<'a> {
    /// Reproduce the older collapsed call path when all clusters share scales.
    pub fn from_shared(scales: &GxtbKfockHadamardScaleInputs<'a>) -> Self {
        Self {
            cluster1: scales.clone(),
            cluster2: scales.clone(),
            cluster3: scales.clone(),
        }
    }

    /// Attach recovered x64 literal prefactors to per-cluster scale views.
    pub fn from_recovered_literal_prefactors(
        cluster1: GxtbKfockHadamardScaleViews<'a>,
        cluster2: GxtbKfockHadamardScaleViews<'a>,
        cluster3: GxtbKfockHadamardScaleViews<'a>,
    ) -> Self {
        let prefactors = gxtb_get_kfock_hadamard_recovered_literal_prefactors();
        Self {
            cluster1: prefactors.cluster1.with_scale_views(cluster1),
            cluster2: prefactors.cluster2.with_scale_views(cluster2),
            cluster3: prefactors.cluster3.with_scale_views(cluster3),
        }
    }

    fn get(&self, kind: GxtbKfockHadamardClusterKind) -> &GxtbKfockHadamardScaleInputs<'a> {
        match kind {
            GxtbKfockHadamardClusterKind::Cluster1 => &self.cluster1,
            GxtbKfockHadamardClusterKind::Cluster2 => &self.cluster2,
            GxtbKfockHadamardClusterKind::Cluster3 => &self.cluster3,
        }
    }
}

/// Return the reviewed x64 object expressions expected for Hadamard scale sources.
///
/// This is derived from `GxtbKfockRecoveredCallContract::object_expression` so
/// tests and future wiring can compare source labels mechanically against the
/// same contracts that drive helper order and descriptor routing.
pub fn gxtb_get_kfock_hadamard_recovered_scale_source_labels(
) -> GxtbKfockHadamardClusterScaleSourceLabelSet {
    GxtbKfockHadamardClusterScaleSourceLabelSet {
        cluster1: gxtb_kfock_hadamard_scale_source_labels_from_contract(
            GxtbKfockHadamardClusterKind::Cluster1,
        ),
        cluster2: gxtb_kfock_hadamard_scale_source_labels_from_contract(
            GxtbKfockHadamardClusterKind::Cluster2,
        ),
        cluster3: gxtb_kfock_hadamard_scale_source_labels_from_contract(
            GxtbKfockHadamardClusterKind::Cluster3,
        ),
    }
}

fn gxtb_kfock_hadamard_scale_source_labels_from_contract(
    kind: GxtbKfockHadamardClusterKind,
) -> GxtbKfockHadamardScaleSourceLabels {
    let mut labels = GxtbKfockHadamardScaleSourceLabels::default();
    for call in kind.recovered_call_contract() {
        match call.op {
            GxtbKfockHadamardOp::Shell => {
                labels.shell_scale = Some(
                    gxtb_get_kfock_shell_hadamard_worker_argument_contract(kind).shell_scale_arg4,
                )
            }
            GxtbKfockHadamardOp::Atom => labels.atom_scale = call.object_expression,
            GxtbKfockHadamardOp::OnsiteFx => labels.onsite_fx_tensor = call.object_expression,
            GxtbKfockHadamardOp::OnsiteRi => labels.onsite_ri_tensor = call.object_expression,
        }
    }
    labels
}

/// Validate caller-provided scale/tensor source labels against recovered x64 evidence.
pub fn gxtb_validate_kfock_hadamard_scale_source_labels(
    kind: GxtbKfockHadamardClusterKind,
    labels: &GxtbKfockHadamardScaleSourceLabels,
) -> Result<()> {
    let expected = gxtb_kfock_hadamard_scale_source_labels_from_contract(kind);
    validate_kfock_hadamard_scale_source_label(
        kind,
        "shell_scale",
        expected.shell_scale,
        labels.shell_scale,
    )?;
    validate_kfock_hadamard_scale_source_label(
        kind,
        "atom_scale",
        expected.atom_scale,
        labels.atom_scale,
    )?;
    validate_kfock_hadamard_scale_source_label(
        kind,
        "onsite_fx_tensor",
        expected.onsite_fx_tensor,
        labels.onsite_fx_tensor,
    )?;
    validate_kfock_hadamard_scale_source_label(
        kind,
        "onsite_ri_tensor",
        expected.onsite_ri_tensor,
        labels.onsite_ri_tensor,
    )?;
    Ok(())
}

fn validate_kfock_hadamard_scale_source_label(
    kind: GxtbKfockHadamardClusterKind,
    field: &str,
    expected: Option<&'static str>,
    actual: Option<&'static str>,
) -> Result<()> {
    if expected == actual {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "g-xTB get_kfock {:?} {field} source-label mismatch: expected {:?}, got {:?}",
        kind, expected, actual
    )))
}

#[derive(Debug, Clone)]
pub struct GxtbKfockShellHadamardTerm<'source, 'scale> {
    pub source: ArrayView2<'source, Real>,
    pub scale: ArrayView2<'scale, Real>,
    pub prefactor: Real,
}

#[derive(Debug, Clone)]
pub struct GxtbKfockAtomHadamardTerm<'source, 'scale> {
    pub source: ArrayView2<'source, Real>,
    pub scale: ArrayView2<'scale, Real>,
    pub prefactor: Real,
}

#[derive(Debug, Clone)]
pub struct GxtbKfockTensorHadamardTerm<'source, 'scale> {
    pub source: ArrayView2<'source, Real>,
    pub tensor: ArrayView4<'scale, Real>,
    pub prefactor: Real,
}

#[derive(Debug, Clone)]
pub struct GxtbKfockHadamardCluster<'source, 'scale> {
    pub kind: GxtbKfockHadamardClusterKind,
    pub shell: Option<GxtbKfockShellHadamardTerm<'source, 'scale>>,
    pub atom: Option<GxtbKfockAtomHadamardTerm<'source, 'scale>>,
    pub onsite_fx: Option<GxtbKfockTensorHadamardTerm<'source, 'scale>>,
    pub onsite_ri: Option<GxtbKfockTensorHadamardTerm<'source, 'scale>>,
}

/// Assemble a Hadamard cluster from recovered descriptor-named source matrices.
///
/// This is the safe Rust bridge between the decompiled cluster contract and the
/// existing AO-block helper implementations. It does not resolve final
/// BO/onsite-RI chemistry labels; callers must still provide the source
/// workspaces and scale tensors corresponding to the recovered descriptors.
pub fn gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors<'sources, 'scales>(
    kind: GxtbKfockHadamardClusterKind,
    sources: &GxtbKfockHadamardDescriptorSources<'sources>,
    scales: &GxtbKfockHadamardScaleInputs<'scales>,
) -> Result<GxtbKfockHadamardCluster<'sources, 'scales>> {
    let mut cluster = GxtbKfockHadamardCluster {
        kind,
        shell: None,
        atom: None,
        onsite_fx: None,
        onsite_ri: None,
    };

    for call in kind.recovered_call_contract() {
        let descriptor = call.source.ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock {:?} {:?} call is missing recovered source descriptor",
                kind, call.op
            ))
        })?;
        let source = sources.get(descriptor).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock {:?} {:?} needs recovered source descriptor {:?}",
                kind, call.op, descriptor
            ))
        })?;

        match call.op {
            GxtbKfockHadamardOp::Shell => {
                cluster.shell = Some(GxtbKfockShellHadamardTerm {
                    source,
                    scale: scales.shell_scale,
                    prefactor: scales.shell_prefactor,
                });
            }
            GxtbKfockHadamardOp::Atom => {
                cluster.atom = Some(GxtbKfockAtomHadamardTerm {
                    source,
                    scale: scales.atom_scale,
                    prefactor: scales.atom_prefactor,
                });
            }
            GxtbKfockHadamardOp::OnsiteFx => {
                cluster.onsite_fx = Some(GxtbKfockTensorHadamardTerm {
                    source,
                    tensor: scales.onsite_fx_tensor,
                    prefactor: scales.onsite_fx_prefactor,
                });
            }
            GxtbKfockHadamardOp::OnsiteRi => {
                cluster.onsite_ri = Some(GxtbKfockTensorHadamardTerm {
                    source,
                    tensor: scales.onsite_ri_tensor,
                    prefactor: scales.onsite_ri_prefactor,
                });
            }
        }
    }

    validate_gxtb_get_kfock_hadamard_cluster(&cluster)?;
    Ok(cluster)
}

/// Assemble and apply one recovered `get_kfock` Hadamard cluster.
///
/// This is the direct production boundary for the descriptor-driven recovered
/// helper clusters. Default SCC exchange still multiplies this family by
/// [`GXTB_KFOCK_HADAMARD_GATE`] until the
/// upstream source-producer descriptors are fully wired, but the finite AO
/// update itself is implemented and tested here.
pub fn gxtb_get_kfock_hadamard_cluster_add_from_recovered_descriptors<'sources, 'scales>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    kind: GxtbKfockHadamardClusterKind,
    sources: &GxtbKfockHadamardDescriptorSources<'sources>,
    scales: &GxtbKfockHadamardScaleInputs<'scales>,
) -> Result<()> {
    let cluster =
        gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors(kind, sources, scales)?;
    gxtb_get_kfock_hadamard_cluster_add(target, basis, &cluster)
}

/// Apply all recovered `get_kfock` Hadamard clusters from descriptor-complete sources.
///
/// This is the non-lossy production boundary for the decompiled finite
/// `get_kfock` call groups.  It keeps `iStack_bc0`, `iStack_b60`, `iStack_b00`,
/// `iStack_aa0`, `iStack_a40`, and `iStack_9e0` as independent source windows.
/// The older alias entry points below remain as compatibility wrappers for
/// tests that intentionally reproduce the reviewed-but-lossy collapsed model.
pub fn gxtb_kfock_hadamard_add_complete_scaled<'sources, 'scales>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    sources: &GxtbKfockHadamardDescriptorSources<'sources>,
    scales: &GxtbKfockHadamardClusterScaleSet<'scales>,
) -> Result<()> {
    let clusters = [
        GxtbKfockHadamardClusterKind::Cluster1,
        GxtbKfockHadamardClusterKind::Cluster2,
        GxtbKfockHadamardClusterKind::Cluster3,
    ]
    .into_iter()
    .map(|kind| {
        gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors(kind, sources, scales.get(kind))
    })
    .collect::<Result<Vec<_>>>()?;

    for cluster in clusters {
        gxtb_get_kfock_hadamard_cluster_add(target, basis, &cluster)?;
    }
    Ok(())
}

/// Apply all recovered `get_kfock` Hadamard clusters from descriptor-complete sources
/// while sharing one scale set across clusters.
pub fn gxtb_kfock_hadamard_add_complete<'a>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    sources: &GxtbKfockHadamardDescriptorSources<'a>,
    scales: &GxtbKfockHadamardScaleInputs<'a>,
) -> Result<()> {
    let scale_set = GxtbKfockHadamardClusterScaleSet::from_shared(scales);
    gxtb_kfock_hadamard_add_complete_scaled(target, basis, sources, &scale_set)
}

/// Apply the three recovered finite `get_kfock` Hadamard clusters in x64 order.
///
/// This composes the reviewed descriptor-alias groups with the per-cluster
/// helper contracts: cluster 1 consumes explicit `var_760`, cluster 2 consumes
/// the current `iStack_d0` slice through `iStack_bc0/iStack_b60/iStack_b00`,
/// and cluster 3 consumes the current `var_4a8` slice through
/// `iStack_aa0/iStack_a40/iStack_9e0`. The default SCF exchange object still
/// keeps this recovered branch under
/// [`GXTB_KFOCK_HADAMARD_GATE`]; this helper
/// only removes caller-side orchestration from the decompile-backed path.
pub fn gxtb_kfock_hadamard_add_aliases<'a>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    inputs: GxtbKfockHadamardAliasInputs<'a>,
    scales: &GxtbKfockHadamardScaleInputs<'a>,
) -> Result<()> {
    let scale_set = GxtbKfockHadamardClusterScaleSet::from_shared(scales);
    gxtb_kfock_hadamard_add_aliases_scaled(target, basis, inputs, &scale_set)
}

/// Apply recovered finite `get_kfock` Hadamard clusters with distinct scale sources.
///
/// This is the preferred decompile-backed entry point for the cluster sequence:
/// it preserves both descriptor aliasing and the x64 evidence that each cluster
/// can read scale/tensor state from a different hidden object base. Runtime
/// chemistry is scaled by [`GXTB_KFOCK_HADAMARD_GATE`] through the combined SCC
/// exchange object.
pub fn gxtb_kfock_hadamard_add_aliases_scaled<'a>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    inputs: GxtbKfockHadamardAliasInputs<'a>,
    scales: &GxtbKfockHadamardClusterScaleSet<'a>,
) -> Result<()> {
    let sources = gxtb_get_kfock_hadamard_descriptor_sources_from_recovered_aliases(inputs);
    gxtb_kfock_hadamard_add_complete_scaled(target, basis, &sources, scales)
}

/// Apply recovered Hadamard clusters after checking scale/tensor source labels.
///
/// This helper is meant for the next binary-wiring layer: it accepts the same
/// numerical scale views as the unlabeled cluster-scale path, but first checks
/// that the caller's source labels match the reviewed x64 object expressions.
/// Validation happens before descriptor assembly, so label mismatches cannot
/// leave partially written AO exchange output.
pub fn gxtb_kfock_hadamard_add_aliases_labeled_scales<'a>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    inputs: GxtbKfockHadamardAliasInputs<'a>,
    scales: &GxtbKfockHadamardClusterScaleSet<'a>,
    labels: &GxtbKfockHadamardClusterScaleSourceLabelSet,
) -> Result<()> {
    for kind in [
        GxtbKfockHadamardClusterKind::Cluster1,
        GxtbKfockHadamardClusterKind::Cluster2,
        GxtbKfockHadamardClusterKind::Cluster3,
    ] {
        gxtb_validate_kfock_hadamard_scale_source_labels(kind, labels.get(kind))?;
    }
    gxtb_kfock_hadamard_add_aliases_scaled(target, basis, inputs, scales)
}

/// Apply one recovered `get_kfock` Hadamard cluster through safe Rust helpers.
///
/// This is a decompile-backed orchestration boundary, not the full `get_kfock`
/// implementation. It preserves the recovered helper set and order while the
/// caller supplies explicit source matrices, scale descriptors, and prefactors.
pub fn gxtb_get_kfock_hadamard_cluster_add(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    cluster: &GxtbKfockHadamardCluster<'_, '_>,
) -> Result<()> {
    validate_gxtb_get_kfock_hadamard_cluster(cluster)?;
    for &helper in cluster.kind.helper_order() {
        match helper {
            GxtbKfockHadamardOp::Shell => {
                let term = cluster.shell.as_ref().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB get_kfock {:?} is missing shell_hadamard_add input",
                        cluster.kind
                    ))
                })?;
                gxtb_shell_hadamard_add(
                    target,
                    term.source.view(),
                    basis,
                    term.scale.view(),
                    term.prefactor,
                )?;
            }
            GxtbKfockHadamardOp::Atom => {
                let term = cluster.atom.as_ref().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB get_kfock {:?} is missing atom_hadamard_add input",
                        cluster.kind
                    ))
                })?;
                gxtb_atom_hadamard_add(
                    target,
                    term.source.view(),
                    basis,
                    term.scale.view(),
                    term.prefactor,
                )?;
            }
            GxtbKfockHadamardOp::OnsiteFx => {
                let term = cluster.onsite_fx.as_ref().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB get_kfock {:?} is missing onsite_fx_hadamard_add input",
                        cluster.kind
                    ))
                })?;
                gxtb_onsite_fx_tensor_hadamard_add(
                    target,
                    term.source.view(),
                    basis,
                    term.tensor.view(),
                    term.prefactor,
                )?;
            }
            GxtbKfockHadamardOp::OnsiteRi => {
                let term = cluster.onsite_ri.as_ref().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB get_kfock {:?} is missing onsite_ri_hadamard_add input",
                        cluster.kind
                    ))
                })?;
                gxtb_onsite_ri_tensor_hadamard_add(
                    target,
                    term.source.view(),
                    basis,
                    term.tensor.view(),
                    term.prefactor,
                )?;
            }
        }
    }
    Ok(())
}

fn validate_gxtb_get_kfock_hadamard_cluster(
    cluster: &GxtbKfockHadamardCluster<'_, '_>,
) -> Result<()> {
    for (helper, present) in [
        (GxtbKfockHadamardOp::Shell, cluster.shell.is_some()),
        (GxtbKfockHadamardOp::Atom, cluster.atom.is_some()),
        (GxtbKfockHadamardOp::OnsiteFx, cluster.onsite_fx.is_some()),
        (GxtbKfockHadamardOp::OnsiteRi, cluster.onsite_ri.is_some()),
    ] {
        if present && !cluster.kind.has_helper(helper) {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock {:?} does not contain recovered helper {:?}",
                cluster.kind, helper
            )));
        }
    }
    Ok(())
}

/// Add the decompiled shell-pair Hadamard AO-block contribution.
///
/// The x64 `shell_hadamard_add` worker uses the same core FMA shape as the
/// onsite-RI helper family: skip tiny scalars and add a scaled source AO block
/// into the target. The caller owns the chemistry-specific scalar source; this
/// helper only ports the directed shell-pair AO block operation.
pub fn gxtb_shell_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    shell_pair_scale: ArrayView2<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB shell Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    validate_ofx_matrix_inputs(basis, "g-xTB shell Hadamard add", target.view(), source)?;
    if shell_pair_scale.dim() != (basis.nsh, basis.nsh) {
        return Err(Error::InvalidInput(format!(
            "g-xTB shell Hadamard scale must have shape ({}, {}), got {:?}",
            basis.nsh,
            basis.nsh,
            shell_pair_scale.dim()
        )));
    }

    for col_shell in 0..basis.nsh {
        let col_start = basis.iao_sh[col_shell];
        let col_end = col_start + basis.nao_sh[col_shell];
        for row_shell in 0..basis.nsh {
            let scale = shell_pair_scale[[row_shell, col_shell]];
            if !scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB shell Hadamard scale ({row_shell},{col_shell}) must be finite, got {scale}"
                )));
            }
            let effective_scale = prefactor * scale;
            if !effective_scale.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB shell Hadamard effective scale ({row_shell},{col_shell}) is invalid: {effective_scale}"
                )));
            }
            if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                continue;
            }

            let row_start = basis.iao_sh[row_shell];
            let row_end = row_start + basis.nao_sh[row_shell];
            for mu in row_start..row_end {
                for nu in col_start..col_end {
                    target[[mu, nu]] += effective_scale * source[[mu, nu]];
                }
            }
        }
    }

    Ok(())
}

/// Add the decompiled atom-pair Hadamard AO-block contribution.
///
/// This is the atom-granular counterpart to `gxtb_shell_hadamard_add`. The
/// recovered `atom_hadamard_add` worker consumes one scalar per directed atom
/// pair and applies it to every AO block whose row shell belongs to the row
/// atom and whose column shell belongs to the column atom.
pub fn gxtb_atom_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    atom_pair_scale: ArrayView2<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB atom Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    validate_ofx_matrix_inputs(basis, "g-xTB atom Hadamard add", target.view(), source)?;
    let nat = basis.nsh_at.len();
    if atom_pair_scale.dim() != (nat, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB atom Hadamard scale must have shape ({nat}, {nat}), got {:?}",
            atom_pair_scale.dim()
        )));
    }

    for col_atom in 0..nat {
        for row_atom in 0..nat {
            let scale = atom_pair_scale[[row_atom, col_atom]];
            if !scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB atom Hadamard scale ({row_atom},{col_atom}) must be finite, got {scale}"
                )));
            }
            let effective_scale = prefactor * scale;
            if !effective_scale.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB atom Hadamard effective scale ({row_atom},{col_atom}) is invalid: {effective_scale}"
                )));
            }
            if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                continue;
            }

            for local_col in 0..basis.nsh_at[col_atom] {
                let col_shell = basis.ish_at[col_atom] + local_col;
                let col_start = basis.iao_sh[col_shell];
                let col_end = col_start + basis.nao_sh[col_shell];
                for local_row in 0..basis.nsh_at[row_atom] {
                    let row_shell = basis.ish_at[row_atom] + local_row;
                    let row_start = basis.iao_sh[row_shell];
                    let row_end = row_start + basis.nao_sh[row_shell];
                    for mu in row_start..row_end {
                        for nu in col_start..col_end {
                            target[[mu, nu]] += effective_scale * source[[mu, nu]];
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Add the decompiled onsite-RI Hadamard AO block contribution.
///
/// The x64 `onsite_ri_hadamard_add` wrapper dispatches to `fcn.08028410`, whose
/// inner loop loads a scalar, skips it when `abs(scalar) < epsilon(1.0)`, and
/// performs `target_block += scalar * source_block` over each same-shell AO
/// block. This helper keeps the chemistry-specific scalar source explicit for
/// now: `shell_scale[ish] * prefactor` is the scalar consumed by that loop.
pub fn gxtb_onsite_ri_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    shell_scale: &[Real],
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-RI Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    if shell_scale.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-RI Hadamard needs {} shell scales, got {}",
            basis.nsh,
            shell_scale.len()
        )));
    }
    validate_ofx_matrix_inputs(basis, "g-xTB onsite-RI Hadamard add", target.view(), source)?;

    for (ish, &scale) in shell_scale.iter().enumerate() {
        if !scale.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-RI Hadamard shell scale {ish} must be finite, got {scale}"
            )));
        }
        let effective_scale = prefactor * scale;
        if !effective_scale.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB onsite-RI Hadamard effective shell scale {ish} is invalid: {effective_scale}"
            )));
        }
        if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
            continue;
        }

        let ao_start = basis.iao_sh[ish];
        let ao_end = ao_start + basis.nao_sh[ish];
        for mu in ao_start..ao_end {
            for nu in ao_start..ao_end {
                target[[mu, nu]] += effective_scale * source[[mu, nu]];
            }
        }
    }

    Ok(())
}

/// Replay the onsite-RI p-shell target update observed at the finite `get_kfock` callsite.
///
/// ARM64 water call-2 after-callsite snapshots show the visible onsite-RI
/// helper updating the O-local p-shell diagonal of `sp_plus_0x0` from the `x7`
/// source and the small square-prefix `x6` descriptor. The observed scalar is
/// `-2.0 * x6[0,1]` applied through the existing same-shell onsite-RI Hadamard
/// primitive. This remains a diagnostic bridge for source/target ownership;
/// active SCC exchange wiring stays in the combined runtime.
pub fn gxtb_get_kfock_apply_onsite_ri_observed_p_diagonal_target_update(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    secondary: ArrayView2<'_, Real>,
    basis: &BasisSet,
    atom: usize,
) -> Result<()> {
    const LABEL: &str = "g-xTB get_kfock observed onsite-RI p diagonal target update";
    validate_ofx_matrix_inputs(basis, LABEL, target.view(), source)?;
    if secondary.dim() != (2, 2) {
        return Err(Error::InvalidInput(format!(
            "{LABEL} needs secondary x6 square-prefix shape (2, 2), got {:?}",
            secondary.dim()
        )));
    }
    for ((row, col), &value) in secondary.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "{LABEL} secondary x6({row},{col}) must be finite, got {value}"
            )));
        }
    }
    if atom >= basis.nsh_at.len() {
        return Err(Error::InvalidInput(format!(
            "{LABEL} atom index {atom} is outside {} atoms",
            basis.nsh_at.len()
        )));
    }

    let shell_start = basis.ish_at[atom];
    let shell_end = shell_start
        .checked_add(basis.nsh_at[atom])
        .ok_or_else(|| Error::InvalidInput(format!("{LABEL} atom {atom} shell range overflow")))?;
    let mut p_shell = None;
    for shell in shell_start..shell_end {
        if shell_angular_from_ao_count(basis.nao_sh[shell], shell)? == 1 && p_shell.is_none() {
            p_shell = Some(shell);
        }
    }
    let p_shell = p_shell.ok_or_else(|| {
        Error::InvalidInput(format!(
            "{LABEL} atom {atom} needs a p shell for the observed callsite update"
        ))
    })?;

    let p_scale = -2.0 * secondary[[0, 1]];
    if !p_scale.is_finite() {
        return Err(Error::Numerical(format!(
            "{LABEL} p-shell scale is invalid: {p_scale}"
        )));
    }
    let mut shell_scale = vec![0.0; basis.nsh];
    shell_scale[p_shell] = p_scale;
    gxtb_onsite_ri_hadamard_add(target, source, basis, &shell_scale, 1.0)
}

/// Replay the observed onsite exchange-correction target update.
///
/// SI Sec. 1.16 separates the onsite Fock-exchange correction and the
/// rotational-invariance correction. The finite `get_kfock` helper sequence
/// applies those observed target updates in the same order: onsite-FX first,
/// then onsite-RI. This helper only composes the two existing observed
/// callsite primitives; it does not promote the recovered branch into default
/// SCC exchange.
pub fn gxtb_kfock_observed_onsite_target_update(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    onsite_fx_secondary: ArrayView2<'_, Real>,
    onsite_ri_secondary: ArrayView2<'_, Real>,
    basis: &BasisSet,
    atom: usize,
) -> Result<()> {
    gxtb_get_kfock_apply_onsite_fx_observed_sp_target_update(
        target,
        source.clone(),
        onsite_fx_secondary,
        basis,
        atom,
    )?;
    gxtb_get_kfock_apply_onsite_ri_observed_p_diagonal_target_update(
        target,
        source,
        onsite_ri_secondary,
        basis,
        atom,
    )
}

/// Replay an observed onsite exchange-correction update from a density/overlap source family.
///
/// SI Sec. 1.16 defines the onsite Fock-exchange and rotational-invariance
/// corrections. The finite `get_kfock` helper clusters consume three recovered
/// `S * P`/`0.5 * S * P * S`/`P` source families derived from density and overlap, then apply
/// the observed onsite-FX and onsite-RI helper pair. This wrapper names that
/// paper/source boundary and keeps the recovered cluster selector as provenance
/// for which density/overlap source family is consumed.
pub fn gxtb_kfock_observed_onsite_from_sources(
    target: &mut Array2<Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    source_family: GxtbKfockHadamardClusterKind,
    onsite_fx_secondary: ArrayView2<'_, Real>,
    onsite_ri_secondary: ArrayView2<'_, Real>,
    basis: &BasisSet,
    atom: usize,
) -> Result<()> {
    let sources = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice,
        overlap,
    )?;
    let source = match source_family {
        GxtbKfockHadamardClusterKind::Cluster1 => sources.cluster1_overlap_density.view(),
        GxtbKfockHadamardClusterKind::Cluster2 => sources.cluster2_overlap_density_overlap.view(),
        GxtbKfockHadamardClusterKind::Cluster3 => sources.cluster3_density.view(),
    };

    gxtb_kfock_observed_onsite_target_update(
        target,
        source,
        onsite_fx_secondary,
        onsite_ri_secondary,
        basis,
        atom,
    )
}

/// Replay the observed local BO/onsite exchange-correction sequence.
///
/// The finite `get_kfock` helper chain applies the atom-pair BO correction only
/// for the first local cluster, then applies the SI Sec. 1.16 onsite-FX and
/// onsite-RI helper pair for each recovered density/overlap source family. This
/// bridge names that cluster-local order for producer recovery while leaving
/// the observed scale operands explicit and outside default SCF activation.
pub fn gxtb_kfock_observed_bo_onsite_from_sources(
    target: &mut Array2<Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    source_family: GxtbKfockHadamardClusterKind,
    structure: &Structure,
    onsite_fx_secondary: ArrayView2<'_, Real>,
    onsite_ri_secondary: ArrayView2<'_, Real>,
    basis: &BasisSet,
    atom: usize,
) -> Result<()> {
    if source_family == GxtbKfockHadamardClusterKind::Cluster1 {
        gxtb_kfock_cluster1_bo_from_density_overlap(
            target,
            density_spin_slice.clone(),
            overlap.clone(),
            structure,
            basis,
        )?;
    }

    gxtb_kfock_observed_onsite_from_sources(
        target,
        density_spin_slice,
        overlap,
        source_family,
        onsite_fx_secondary,
        onsite_ri_secondary,
        basis,
        atom,
    )
}

/// Add the decompiled onsite-FX rank-4 tensor Hadamard AO-block contribution.
///
/// `new_exchange_fock` builds slot `0x178`/descriptor offset `0x1a0` as a
/// rank-4 tensor. The recovered `onsite_fx_hadamard_add` worker multiplies each
/// selected scalar by a caller prefactor, skips values below `epsilon(1.0)`,
/// and applies `target[B_shell AO block, A_shell AO block] += scalar *
/// source[...]`. The scalar source stays explicit until the full `get_kfock`
/// source-field wiring is recovered.
pub fn gxtb_onsite_fx_tensor_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    gxtb_rank4_atom_shell_hadamard_add(
        target,
        source,
        basis,
        tensor,
        prefactor,
        "g-xTB onsite-FX tensor Hadamard add slot 0x178",
    )
}

/// Add the released cluster-3 onsite-FX rank-3 `cache+0x1a0` contribution.
///
/// Unlike the constructor-owned rank-4 atom-pair tensor, `get_gons` emits one
/// atom-local `(target shell, source shell)` matrix per atom. The third
/// `onsite_fx_hadamard_add` call applies those scales only to AO blocks on the
/// same atom. Its recovered literal prefactor is supplied explicitly by the
/// caller (`0.5` in the finite `get_kfock` path).
pub fn gxtb_onsite_fx_onecenter_tensor_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    onecenter_tensor: ArrayView3<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB onsite-FX one-center Hadamard add cache+0x1a0",
        target.view(),
        source,
    )?;
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    let natoms = basis.nsh_at.len();
    let expected = (max_local_shells, max_local_shells, natoms);
    if onecenter_tensor.dim() != expected {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center tensor must have shape {expected:?}, got {:?}",
            onecenter_tensor.dim()
        )));
    }

    for atom in 0..natoms {
        let shell_start = basis.ish_at[atom];
        for local_source in 0..basis.nsh_at[atom] {
            let source_shell = shell_start + local_source;
            let col_start = basis.iao_sh[source_shell];
            let col_end = col_start + basis.nao_sh[source_shell];
            for local_target in 0..basis.nsh_at[atom] {
                let scale = onecenter_tensor[[local_target, local_source, atom]];
                if !scale.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB onsite-FX one-center scale ({local_target},{local_source},{atom}) must be finite, got {scale}"
                    )));
                }
                let effective_scale = prefactor * scale;
                if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                    continue;
                }
                let target_shell = shell_start + local_target;
                let row_start = basis.iao_sh[target_shell];
                let row_end = row_start + basis.nao_sh[target_shell];
                for mu in row_start..row_end {
                    for nu in col_start..col_end {
                        target[[mu, nu]] += effective_scale * source[[mu, nu]];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Replay the onsite-FX s/p target update observed at the finite `get_kfock` callsite.
///
/// ARM64 water call-2 snapshots show the visible onsite-FX helper updating the
/// O-local s/p block of `sp_plus_0x0` from the `x7` source and AO-shaped `x6`
/// secondary descriptor. This helper ports only that observed callsite
/// relationship: s/p off-diagonal terms use the transposed source with
/// `0.5 * x6[s,p]`, while p-shell diagonal terms use `0.5 * x6[s,last_p]`.
/// It is a diagnostic bridge for source/target ownership recovery, not the
/// final production onsite-FX tensor helper.
pub fn gxtb_get_kfock_apply_onsite_fx_observed_sp_target_update(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    secondary: ArrayView2<'_, Real>,
    basis: &BasisSet,
    atom: usize,
) -> Result<()> {
    const LABEL: &str = "g-xTB get_kfock observed onsite-FX s/p target update";
    validate_ofx_matrix_inputs(basis, LABEL, target.view(), source)?;
    if secondary.dim() != target.dim() {
        return Err(Error::InvalidInput(format!(
            "{LABEL} needs secondary x6 shape {:?}, got {:?}",
            target.dim(),
            secondary.dim()
        )));
    }
    for ((row, col), &value) in secondary.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "{LABEL} secondary x6({row},{col}) must be finite, got {value}"
            )));
        }
    }
    if atom >= basis.nsh_at.len() {
        return Err(Error::InvalidInput(format!(
            "{LABEL} atom index {atom} is outside {} atoms",
            basis.nsh_at.len()
        )));
    }

    let shell_start = basis.ish_at[atom];
    let shell_end = shell_start
        .checked_add(basis.nsh_at[atom])
        .ok_or_else(|| Error::InvalidInput(format!("{LABEL} atom {atom} shell range overflow")))?;
    let mut s_shell = None;
    let mut p_shell = None;
    for shell in shell_start..shell_end {
        match shell_angular_from_ao_count(basis.nao_sh[shell], shell)? {
            0 if s_shell.is_none() => s_shell = Some(shell),
            1 if p_shell.is_none() => p_shell = Some(shell),
            _ => {}
        }
    }
    let s_shell = s_shell.ok_or_else(|| {
        Error::InvalidInput(format!(
            "{LABEL} atom {atom} needs an s shell for the observed callsite update"
        ))
    })?;
    let p_shell = p_shell.ok_or_else(|| {
        Error::InvalidInput(format!(
            "{LABEL} atom {atom} needs a p shell for the observed callsite update"
        ))
    })?;

    let s_ao = basis.iao_sh[s_shell];
    let p_start = basis.iao_sh[p_shell];
    let p_end = p_start
        .checked_add(basis.nao_sh[p_shell])
        .ok_or_else(|| Error::InvalidInput(format!("{LABEL} p-shell AO range overflow")))?;
    let p_diag_scale = 0.5 * secondary[[s_ao, p_end - 1]];
    if !p_diag_scale.is_finite() {
        return Err(Error::Numerical(format!(
            "{LABEL} p diagonal scale is invalid: {p_diag_scale}"
        )));
    }

    for p_ao in p_start..p_end {
        let sp_scale = 0.5 * secondary[[s_ao, p_ao]];
        if !sp_scale.is_finite() {
            return Err(Error::Numerical(format!(
                "{LABEL} s/p scale for AO {p_ao} is invalid: {sp_scale}"
            )));
        }
        target[[s_ao, p_ao]] += sp_scale * source[[p_ao, s_ao]];
        target[[p_ao, s_ao]] += sp_scale * source[[s_ao, p_ao]];
        target[[p_ao, p_ao]] += p_diag_scale * source[[p_ao, p_ao]];
    }

    for ((row, col), &value) in target.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::Numerical(format!(
                "{LABEL} target({row},{col}) became invalid: {value}"
            )));
        }
    }

    Ok(())
}

/// Add an atom-local onsite-FX one-center shell tensor to a source vector.
///
/// This is the SI Sec. 1.16 same-center counterpart to the generic recovered
/// vector worker below: source AOs are reduced by shell on the current atom,
/// then the one-center shell descriptor maps those shell sums back to every AO
/// in the current atom's target shells.
pub fn gxtb_onsite_fx_onecenter_shell_tensor_symv_current_atom(
    target: &mut [Real],
    source: &[Real],
    basis: &BasisSet,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
    current_atom: usize,
) -> Result<()> {
    if target.len() != basis.nao || source.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center symv needs source/target vectors with {} AOs, got target={} source={}",
            basis.nao,
            target.len(),
            source.len()
        )));
    }
    let (max_shells, nat) =
        validate_gxtb_fock_atom_shell_basis(basis, "onsite-FX one-center symv")?;
    if current_atom >= nat {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center symv current atom {current_atom} is outside {nat} atoms"
        )));
    }
    if onecenter_shell_tensor.dim() != (max_shells, max_shells, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center symv tensor must have shape ({max_shells}, {max_shells}, {nat}), got {:?}",
            onecenter_shell_tensor.dim()
        )));
    }
    for (ao, &value) in source.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-FX one-center symv source AO {ao} must be finite, got {value}"
            )));
        }
    }
    for (ao, &value) in target.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-FX one-center symv target AO {ao} must start finite, got {value}"
            )));
        }
    }

    gxtb_onsite_fx_onecenter_shell_tensor_symv_apply_atom(
        target,
        source,
        basis,
        onecenter_shell_tensor,
        current_atom,
    )
}

fn gxtb_onsite_fx_onecenter_shell_tensor_symv_apply_atom(
    target: &mut [Real],
    source: &[Real],
    basis: &BasisSet,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
    current_atom: usize,
) -> Result<()> {
    for local_source in 0..basis.nsh_at[current_atom] {
        let source_shell = basis.ish_at[current_atom] + local_source;
        let source_start = basis.iao_sh[source_shell];
        let source_end = source_start + basis.nao_sh[source_shell];
        let shell_sum = source[source_start..source_end].iter().sum::<Real>();
        if !shell_sum.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB onsite-FX one-center symv source shell {source_shell} sum is invalid: {shell_sum}"
            )));
        }
        if shell_sum.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
            continue;
        }

        for local_target in 0..basis.nsh_at[current_atom] {
            let scale = onecenter_shell_tensor[[local_target, local_source, current_atom]];
            if !scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB onsite-FX one-center symv tensor scale ({local_target}, {local_source}, {current_atom}) must be finite, got {scale}"
                )));
            }
            let contribution = scale * shell_sum;
            if !contribution.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB onsite-FX one-center symv contribution ({local_target}, {local_source}, {current_atom}) is invalid: {contribution}"
                )));
            }
            let target_shell = basis.ish_at[current_atom] + local_target;
            let target_start = basis.iao_sh[target_shell];
            let target_end = target_start + basis.nao_sh[target_shell];
            for value in &mut target[target_start..target_end] {
                *value += contribution;
            }
        }
    }

    Ok(())
}

/// Apply the live one-center shell tensor over every atom-local block.
///
/// The source-setup `onsite_fx_symv` worker traverses the full molecule. The
/// current-atom primitive remains available for callsite diagnostics, while
/// normal dense KFOCK source setup must include every atom (not only atom 0).
pub fn gxtb_onsite_fx_onecenter_shell_tensor_symv(
    target: &mut [Real],
    source: &[Real],
    basis: &BasisSet,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
) -> Result<()> {
    if target.len() != basis.nao || source.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center symv needs source/target vectors with {} AOs, got target={} source={}",
            basis.nao,
            target.len(),
            source.len()
        )));
    }
    let (max_shells, nat) =
        validate_gxtb_fock_atom_shell_basis(basis, "onsite-FX one-center symv")?;
    if onecenter_shell_tensor.dim() != (max_shells, max_shells, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center symv tensor must have shape ({max_shells}, {max_shells}, {nat}), got {:?}",
            onecenter_shell_tensor.dim()
        )));
    }
    for (ao, &value) in source.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-FX one-center symv source AO {ao} must be finite, got {value}"
            )));
        }
    }
    for (ao, &value) in target.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-FX one-center symv target AO {ao} must start finite, got {value}"
            )));
        }
    }
    for atom in 0..nat {
        gxtb_onsite_fx_onecenter_shell_tensor_symv_apply_atom(
            target,
            source,
            basis,
            onecenter_shell_tensor,
            atom,
        )?;
    }
    Ok(())
}

/// Add the decompiled onsite-FX tensor symmetric-vector shell contraction.
///
/// The x64 `onsite_fx_symv` worker `fcn.08026608` first reduces the source AO
/// vector over each active source shell on an atom. If the shell sum is above
/// the recovered `epsilon(1.0)` threshold, it adds
/// `tensor[local_target, local_source, atom, atom] * shell_sum` to every AO in
/// each same-atom target shell. This is the vector primitive used by
/// `get_kfock` before the later Hadamard block additions.
pub fn gxtb_onsite_fx_tensor_symv(
    target: &mut [Real],
    source: &[Real],
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<()> {
    if target.len() != basis.nao || source.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX symv needs source/target vectors with {} AOs, got target={} source={}",
            basis.nao,
            target.len(),
            source.len()
        )));
    }
    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, "onsite-FX symv")?;
    if tensor.dim() != (max_shells, max_shells, nat, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX symv tensor must have shape ({max_shells}, {max_shells}, {nat}, {nat}), got {:?}",
            tensor.dim()
        )));
    }
    for (ao, &value) in source.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-FX symv source AO {ao} must be finite, got {value}"
            )));
        }
    }
    for (ao, &value) in target.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-FX symv target AO {ao} must start finite, got {value}"
            )));
        }
    }

    for atom in 0..nat {
        for local_source in 0..basis.nsh_at[atom] {
            let source_shell = basis.ish_at[atom] + local_source;
            let source_start = basis.iao_sh[source_shell];
            let source_end = source_start + basis.nao_sh[source_shell];
            let shell_sum = source[source_start..source_end].iter().sum::<Real>();
            if !shell_sum.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB onsite-FX symv source shell {source_shell} sum is invalid: {shell_sum}"
                )));
            }
            if shell_sum.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                continue;
            }

            for local_target in 0..basis.nsh_at[atom] {
                let scale = tensor[[local_target, local_source, atom, atom]];
                if !scale.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB onsite-FX symv tensor scale ({local_target}, {local_source}, {atom}, {atom}) must be finite, got {scale}"
                    )));
                }
                let contribution = scale * shell_sum;
                if !contribution.is_finite() {
                    return Err(Error::Numerical(format!(
                        "g-xTB onsite-FX symv contribution ({local_target}, {local_source}, {atom}) is invalid: {contribution}"
                    )));
                }
                let target_shell = basis.ish_at[atom] + local_target;
                let target_start = basis.iao_sh[target_shell];
                let target_end = target_start + basis.nao_sh[target_shell];
                for value in &mut target[target_start..target_end] {
                    *value += contribution;
                }
            }
        }
    }

    Ok(())
}

/// Add the decompiled onsite-RI rank-4 tensor Hadamard AO-block contribution.
///
/// `new_exchange_fock` builds slot `0x288` with layout
/// `(local_shell_B, local_shell_A, atom_B, atom_A)`. The recovered
/// `onsite_ri_hadamard_add` worker then multiplies each scalar by a caller
/// prefactor, skips values below `epsilon(1.0)`, and applies
/// `target[B_shell AO block, A_shell AO block] += scalar * source[...]`.
pub fn gxtb_onsite_ri_tensor_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    gxtb_rank4_atom_shell_hadamard_add(
        target,
        source,
        basis,
        tensor,
        prefactor,
        "g-xTB onsite-RI tensor Hadamard add slot 0x288",
    )
}

fn gxtb_rank4_atom_shell_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
    prefactor: Real,
    label: &str,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "{label} prefactor must be finite, got {prefactor}"
        )));
    }
    validate_ofx_matrix_inputs(basis, label, target.view(), source)?;
    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, label)?;
    if tensor.dim() != (max_shells, max_shells, nat, nat) {
        return Err(Error::InvalidInput(format!(
            "{label} must have shape ({max_shells}, {max_shells}, {nat}, {nat}), got {:?}",
            tensor.dim()
        )));
    }

    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            let shell_a = basis.ish_at[atom_a] + local_a;
            let col_start = basis.iao_sh[shell_a];
            let col_end = col_start + basis.nao_sh[shell_a];
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    let scale = tensor[[local_b, local_a, atom_b, atom_a]];
                    if !scale.is_finite() {
                        return Err(Error::InvalidInput(format!(
                            "{label} scale ({local_b}, {local_a}, {atom_b}, {atom_a}) must be finite, got {scale}"
                        )));
                    }
                    let effective_scale = prefactor * scale;
                    if !effective_scale.is_finite() {
                        return Err(Error::Numerical(format!(
                            "{label} effective scale ({local_b}, {local_a}, {atom_b}, {atom_a}) is invalid: {effective_scale}"
                        )));
                    }
                    if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                        continue;
                    }

                    let shell_b = basis.ish_at[atom_b] + local_b;
                    let row_start = basis.iao_sh[shell_b];
                    let row_end = row_start + basis.nao_sh[shell_b];
                    for mu in row_start..row_end {
                        for nu in col_start..col_end {
                            target[[mu, nu]] += effective_scale * source[[mu, nu]];
                        }
                    }
                }
            }
        }
    }

    Ok(())
}
