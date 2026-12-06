//! Shared density contracts use Bohr coordinates and C-order arrays.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldError(pub String);

impl std::fmt::Display for FieldError {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        output.write_str(&self.0)
    }
}
impl std::error::Error for FieldError {}
pub type Result<T> = std::result::Result<T, FieldError>;

/// Axes are voxel vectors. The final array axis varies fastest.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridSpec {
    pub origin: [f64; 3],
    pub axes: [[f64; 3]; 3],
    pub shape: [usize; 3],
}

impl GridSpec {
    pub fn len(&self) -> Result<usize> {
        if self.shape.contains(&0)
            || self
                .origin
                .iter()
                .chain(self.axes.iter().flatten())
                .any(|v| !v.is_finite())
        {
            return Err(FieldError(
                "field grid requires positive dimensions and finite coordinates".into(),
            ));
        }
        let determinant = crate::structure::determinant(self.axes);
        if !determinant.is_finite() || determinant.abs() <= f64::MIN_POSITIVE {
            return Err(FieldError("field grid axes must be nonsingular".into()));
        }
        self.shape
            .iter()
            .try_fold(1usize, |count, &size| count.checked_mul(size))
            .ok_or_else(|| FieldError("field grid dimensions overflow".into()))
    }

    pub fn point(&self, index: usize) -> [f64; 3] {
        let indices = [
            index / (self.shape[1] * self.shape[2]),
            index / self.shape[2] % self.shape[1],
            index % self.shape[2],
        ];
        std::array::from_fn(|c| {
            self.origin[c]
                + (0..3)
                    .map(|a| indices[a] as f64 * self.axes[a][c])
                    .sum::<f64>()
        })
    }
}

/// Producer-normalized Cartesian polynomials preserve the producer's AO order.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianPrimitive {
    pub center: [f64; 3],
    pub exponent: f64,
    pub ao_start: usize,
    pub nao: usize,
    pub powers: Vec<[u32; 3]>,
    pub transform: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct PairPrimitive {
    pub exponent: f64,
    pub center: [f64; 3],
    pub atom: usize,
    pub ao_start: usize,
    pub nao: usize,
    pub powers: Vec<[u32; 3]>,
    pub transform: Vec<f64>,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct PairGroup {
    pub ao_start: [usize; 2],
    pub nao: [usize; 2],
    pub translation: [f64; 3],
}
pub struct PairTask {
    pub primitives: [usize; 2],
    pub group: usize,
    pub lower: [i32; 3],
    pub extent: [usize; 3],
}
pub struct GridLevel {
    pub mesh: [usize; 3],
    pub tasks: Vec<PairTask>,
}
#[derive(Clone, Copy)]
pub struct DeviceDensityLayout {
    pub complex: bool,
    pub plane: usize,
    pub stride: usize,
    pub weight_plane: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityField {
    GradientNorm,
    Laplacian,
    ReducedGradient,
    SignLambda2Rho,
    Elf,
}
impl DensityField {
    pub fn name(self) -> &'static str {
        match self {
            Self::GradientNorm => "gradient_norm",
            Self::Laplacian => "laplacian",
            Self::ReducedGradient => "rdg",
            Self::SignLambda2Rho => "sign_lambda2_rho",
            Self::Elf => "elf",
        }
    }
}

/// Discriminants match the resident field packet consumed by device kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum Field {
    Density = 0,
    SpinDensity = 1,
    GradientX = 2,
    GradientY = 3,
    GradientZ = 4,
    KineticDensity = 5,
    Elf = 6,
    GradientNorm = 7,
    ReducedGradient = 8,
    SignedDensity = 9,
    Laplacian = 10,
    HessianXx = 11,
    HessianXy = 12,
    HessianXz = 13,
    HessianYy = 14,
    HessianYz = 15,
    HessianZz = 16,
}

impl From<DensityField> for Field {
    fn from(field: DensityField) -> Self {
        match field {
            DensityField::GradientNorm => Self::GradientNorm,
            DensityField::Laplacian => Self::Laplacian,
            DensityField::ReducedGradient => Self::ReducedGradient,
            DensityField::SignLambda2Rho => Self::SignedDensity,
            DensityField::Elf => Self::Elf,
        }
    }
}
impl Field {
    pub fn derived(self) -> Option<DensityField> {
        Some(match self {
            Self::GradientNorm => DensityField::GradientNorm,
            Self::Laplacian => DensityField::Laplacian,
            Self::ReducedGradient => DensityField::ReducedGradient,
            Self::SignedDensity => DensityField::SignLambda2Rho,
            Self::Elf => DensityField::Elf,
            _ => return None,
        })
    }
    pub fn core(self) -> Option<crate::field::FieldKind> {
        Some(match self {
            Self::Density => crate::field::FieldKind::Density,
            Self::SpinDensity => crate::field::FieldKind::SpinDensity,
            Self::KineticDensity => crate::field::FieldKind::KineticEnergyDensity,
            _ => return None,
        })
    }
}

/// Core quantities needed before dependent scalar analyses can run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreFields {
    pub gradients: bool,
    pub kinetic: bool,
}
impl CoreFields {
    pub const ALL: Self = Self {
        gradients: true,
        kinetic: true,
    };
    pub fn for_fields(fields: &[Field]) -> Self {
        Self {
            gradients: fields.iter().any(|field| {
                matches!(
                    field,
                    Field::GradientX
                        | Field::GradientY
                        | Field::GradientZ
                        | Field::GradientNorm
                        | Field::ReducedGradient
                        | Field::SignedDensity
                        | Field::Laplacian
                        | Field::HessianXx
                        | Field::HessianXy
                        | Field::HessianXz
                        | Field::HessianYy
                        | Field::HessianYz
                        | Field::HessianZz
                        | Field::Elf
                )
            }),
            kinetic: fields
                .iter()
                .any(|field| matches!(field, Field::KineticDensity | Field::Elf)),
        }
    }
    pub const fn count(self) -> usize {
        (if self.gradients { 4 } else { 1 }) + self.kinetic as usize
    }
    pub const fn contains(self, other: Self) -> bool {
        (!other.gradients || self.gradients) && (!other.kinetic || self.kinetic)
    }
    pub const fn union(self, other: Self) -> Self {
        Self {
            gradients: self.gradients || other.gradients,
            kinetic: self.kinetic || other.kinetic,
        }
    }
}

/// Symmetric Cartesian Hessian components in packet order.
pub const HESSIAN_AXES: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
pub const HESSIAN_FIELDS: [Field; 6] = [
    Field::HessianXx,
    Field::HessianXy,
    Field::HessianXz,
    Field::HessianYy,
    Field::HessianYz,
    Field::HessianZz,
];

/// Gaussian jets extend the first-derivative core without changing other producers.
/// Packets contain the core planes followed by six symmetric Hessian planes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JetFields {
    pub core: CoreFields,
    pub hessian: bool,
}

impl JetFields {
    pub const ALL: Self = Self::new(CoreFields::ALL, true);

    pub const fn new(mut core: CoreFields, hessian: bool) -> Self {
        core.gradients |= hessian;
        Self { core, hessian }
    }

    pub fn for_fields(fields: &[Field]) -> Self {
        let request = Request::for_fields(fields);
        Self::new(
            CoreFields::for_fields(fields),
            request.hessian || request.nci,
        )
    }

    pub const fn count(self) -> usize {
        self.core.count() + if self.hessian { 6 } else { 0 }
    }

    pub const fn ao_count(self) -> usize {
        if self.hessian {
            10
        } else if self.core.gradients || self.core.kinetic {
            4
        } else {
            1
        }
    }

    pub const fn union(self, other: Self) -> Self {
        Self::new(self.core.union(other.core), self.hessian || other.hessian)
    }
}

/// A conservative box for irregular samples. Flat axes retain a nonsingular metric.
pub fn point_bounds(points: &[[f64; 3]]) -> Result<GridSpec> {
    let Some(&first) = points.first() else {
        return Err(FieldError(
            "Gaussian point batches must not be empty".into(),
        ));
    };
    let mut low = first;
    let mut high = first;
    for point in points {
        for a in 0..3 {
            if !point[a].is_finite() {
                return Err(FieldError("field coordinates must be finite".into()));
            }
            low[a] = low[a].min(point[a]);
            high[a] = high[a].max(point[a]);
        }
    }
    let grid = GridSpec {
        origin: low,
        axes: std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                if a != b {
                    0.
                } else if high[a] > low[a] {
                    high[a] - low[a]
                } else {
                    1.
                }
            })
        }),
        shape: [2; 3],
    };
    grid.len()?;
    Ok(grid)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Request {
    pub elf: bool,
    pub hessian: bool,
    pub nci: bool,
}
impl Request {
    pub fn for_fields(fields: &[Field]) -> Self {
        Self {
            elf: fields.contains(&Field::Elf),
            hessian: fields.iter().any(|field| {
                matches!(
                    field,
                    Field::HessianXx
                        | Field::HessianXy
                        | Field::HessianXz
                        | Field::HessianYy
                        | Field::HessianYz
                        | Field::HessianZz
                )
            }),
            nci: fields
                .iter()
                .any(|field| matches!(field, Field::Laplacian | Field::SignedDensity)),
        }
    }
    pub fn needs_gradients(fields: &[Field]) -> bool {
        fields
            .iter()
            .any(|field| matches!(field, Field::GradientNorm | Field::ReducedGradient))
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Integral {
    pub value: f64,
    pub volume_bohr3: f64,
}

pub const DEFAULT_FIELD_SPACING_ANGSTROM: f64 = 0.04;
pub const AO_CUTOFF: f64 = 1e-15;

/// Select a bounded sampling shape without changing an explicit caller grid.
pub fn automatic_grid_shape(
    lengths: [f64; 3],
    mut spacing: f64,
    periodic: bool,
) -> Result<[usize; 3]> {
    if lengths.iter().any(|v| !v.is_finite() || *v <= 0.0) || !spacing.is_finite() || spacing <= 0.0
    {
        return Err(FieldError(
            "field lengths and spacing must be positive and finite".into(),
        ));
    }
    loop {
        let shape = lengths.map(|length| {
            ((length / spacing).ceil() as usize)
                .saturating_add(usize::from(!periodic))
                .max(2)
        });
        let points = shape
            .iter()
            .try_fold(1usize, |count, &size| count.checked_mul(size))
            .unwrap_or(usize::MAX);
        if shape.iter().all(|&size| size <= 161) && points <= 2_000_000 {
            return Ok(shape);
        }
        let longest = lengths.into_iter().fold(0.0_f64, f64::max);
        spacing *= (points as f64 / 2_000_000.0)
            .cbrt()
            .max(longest / (160.0 * spacing))
            .max(1.01);
    }
}
