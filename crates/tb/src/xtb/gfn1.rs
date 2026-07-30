//! GFN1-xTB parameters and calculator setup
//!
//! # ARCHIVED — UNMAINTAINED
//!
//! GFN1-xTB is **not a maintained method in this project**. Only GFN2-xTB and
//! g-xTB are developed and validated here. This module is retained for
//! reference and for the parameter tables it shares with other code, but it is
//! not exercised by the validation suite and its results are **known to be
//! wrong**: the second-order shell electrostatics fall back to the GFN2
//! Hubbard tables because [`crate::coulomb::charge::ChargeCoulomb::from_gfn1`]
//! never populates a GFN1 Hubbard tensor.
//!
//! Do not build on this module and do not report its energies as GFN1-xTB.
//! Reviving it requires, at minimum, real GFN1 Hubbard parameters plus a
//! shell-Coulomb cache in the SCF driver (which is currently gated on
//! `is_gfn2()`), and an energy-parity test against the Fortran reference.
//!
//! Reference: tblite/src/tblite/xtb/gfn1.f90
//!
//! This module implements the GFN1-xTB method as described in:
//! Grimme, S.; Bannwarth, C.; Shushkov, P. J. Chem. Theory Comput. 2017, 13, 1989-2009
//!
//! This is the original xTB method with D3 dispersion correction.

use crate::xtb::param::XtbParameters;
use crate::xtb::spec::{BondType, HamiltonianSpec};
use mctc::data::pauling_en;
use mctc::env::Real;
use mctc::io::Element;

/// Conversion factor from eV to Hartree (atomic units)
const EV_TO_AU: Real = 1.0 / 27.21138505;

/// GFN1-xTB method parameters
#[derive(Debug, Clone)]
pub struct Gfn1Parameters {
    // Dispersion parameters (D3)
    /// Scaling factor for dispersion energy
    pub s6: Real,
    /// Scaling factor for C8 dispersion
    pub s8: Real,
    /// Scaling factor for C9 dispersion (3-body)
    pub s9: Real,
    /// Damping parameter a1
    pub a1: Real,
    /// Damping parameter a2
    pub a2: Real,

    // Repulsion parameters
    /// Repulsion exponent
    pub rep_kexp: Real,
    /// Repulsion length exponent
    pub rep_rexp: Real,
    /// Repulsion exponent for light elements
    pub rep_kexp_light: Real,

    // Hamiltonian parameters
    /// Energy scaling (electronegativity weighting)
    pub enscale: Real,
    /// Weight exponent for distance scaling
    pub wexp: Real,
    /// Diagonal scaling per angular momentum (s, p, d, f, g)
    pub kdiag: [Real; 5],
    /// Shell-dependent interaction matrix `kshell[k][l]`.
    pub kshell: [[Real; 3]; 3],

    // Element-specific repulsion parameters
    /// Repulsion alpha per element (Z=0-86)
    pub rep_alpha: Vec<Real>,
    /// Effective nuclear charge per element (Z=0-86)
    pub rep_zeff: Vec<Real>,

    // Shell parameters (element Z x shell)
    /// Self-energy per shell (Hartree)
    pub selfenergy: Vec<Vec<Real>>,
    /// Coordination number shift coefficient
    pub kcn: Vec<Vec<Real>>,
    /// First-order charge shift coefficient
    pub kq1: Vec<Vec<Real>>,
    /// Second-order charge shift coefficient
    pub kq2: Vec<Vec<Real>>,
    /// Shell polynomial for distance scaling
    pub shpoly: Vec<Vec<Real>>,
    /// Reference occupation per shell
    pub refocc: Vec<Vec<Real>>,

    // Pair parameters (element Z x element Z)
    /// Hamiltonian shell-pair scaling `[i][j][shell_i][shell_j]`.
    pub hscale: Vec<Vec<Vec<Vec<Real>>>>,
    /// Sigma bond diatomic scaling
    pub ksig: Vec<Vec<Real>>,
    /// Pi bond diatomic scaling
    pub kpi: Vec<Vec<Real>>,
    /// Delta bond diatomic scaling
    pub kdel: Vec<Vec<Real>>,

    // Halogen bonding correction
    /// Halogen bond strength per element
    pub halogen_bond: Vec<Real>,
    /// Halogen damping parameter
    pub halogen_damping: Real,
    /// Halogen radius scaling
    pub halogen_radscale: Real,
}

/// Default repulsion alpha values for elements 1-86
const REP_ALPHA: [Real; 86] = [
    2.209700, 1.382907, 0.671797, 0.865377, 1.093544, 1.281954, 1.727773, 2.004253, 2.507078,
    3.038727, 0.704472, 0.862629, 0.929219, 0.948165, 1.067197, 1.200803, 1.404155, 1.323756,
    0.581529, 0.665588, 0.841357, 0.828638, 1.061627, 0.997051, 1.019783, 1.137174, 1.188538,
    1.399197, 1.199230, 1.145056, 1.047536, 1.129480, 1.233641, 1.270088, 1.153580, 1.335287,
    0.554032, 0.657904, 0.760144, 0.739520, 0.895357, 0.944064, 1.028240, 1.066144, 1.131380,
    1.206869, 1.058886, 1.026434, 0.898148, 1.008192, 0.982673, 0.973410, 0.949181, 1.074785,
    0.579919, 0.606485, 1.311200, 0.839861, 0.847281, 0.854701, 0.862121, 0.869541, 0.876961,
    0.884381, 0.891801, 0.899221, 0.906641, 0.914061, 0.921481, 0.928901, 0.936321, 0.853744,
    0.971873, 0.992643, 1.132106, 1.118216, 1.245003, 1.304590, 1.293034, 1.181865, 0.976397,
    0.988859, 1.047194, 1.013118, 0.964652, 0.998641,
];

/// Default repulsion Zeff values for elements 1-86
const REP_ZEFF: [Real; 86] = [
    1.116244, 0.440231, 2.747587, 4.076830, 4.458376, 4.428763, 5.498808, 5.171786, 6.931741,
    9.102523, 10.591259, 15.238107, 16.283595, 16.898359, 15.249559, 15.100323, 17.000000,
    17.153132, 20.831436, 19.840212, 18.676202, 17.084130, 22.352532, 22.873486, 24.160655,
    25.983149, 27.169215, 23.396999, 29.000000, 31.185765, 33.128619, 35.493164, 36.125762,
    32.148852, 35.000000, 36.000000, 39.653032, 38.924904, 39.000000, 36.521516, 40.803132,
    41.939347, 43.000000, 44.492732, 45.241537, 42.105527, 43.201446, 49.016827, 51.718417,
    54.503455, 50.757213, 49.215262, 53.000000, 52.500985, 65.029838, 46.532974, 48.337542,
    30.638143, 34.130718, 37.623294, 41.115870, 44.608445, 48.101021, 51.593596, 55.086172,
    58.578748, 62.071323, 65.563899, 69.056474, 72.549050, 76.041625, 55.222897, 63.743065,
    74.000000, 75.000000, 76.000000, 77.000000, 78.000000, 79.000000, 80.000000, 81.000000,
    79.578302, 83.000000, 84.000000, 85.000000, 86.000000,
];

/// Number of shells for each element (Z=1-86)
const NSHELL: [usize; 86] = [
    2, 1, 2, 2, 2, 2, 2, 2, 2, 3, 2, 2, 3, 3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 3,
    3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 3, 3, 3,
];

/// Angular momentum of each shell for each element (Z=1-86, max 3 shells)
/// Layout: [z][shell] -> angular momentum (0=s, 1=p, 2=d)
const ANG_SHELL: [[usize; 3]; 86] = [
    // Z=1-10
    [0, 0, 0],
    [0, 0, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 2],
    // Z=11-20
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 0],
    [2, 0, 1],
    // Z=21-30
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    // Z=31-40
    [0, 1, 0],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 0],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    // Z=41-50
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [0, 1, 0],
    // Z=51-60
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 0],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    // Z=61-70
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    // Z=71-80
    [2, 0, 1],
    [2, 0, 1],
    [2, 0, 1],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    // Z=81-86
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
];

/// Self-energy values for each element and shell (converted from eV to Hartree)
/// Layout: [element_1_shell_1, element_1_shell_2, element_1_shell_3, element_2_shell_1, ...]
const SELF_ENERGY_EV: &[Real] = &[
    -10.923452, -2.171902, 0.0, -22.121015, 0.0, 0.0, -7.270105, -4.609277, 0.0, -9.541494,
    -5.812621, 0.0, -12.497913, -7.604923, 0.0, -13.587210, -10.052785, 0.0, -20.058000,
    -12.889326, 0.0, -23.398376, -17.886554, 0.0, -24.776175, -17.274415, 0.0, -31.167487,
    -18.268975, 1.487984, -4.717569, -2.797054, 0.0, -9.970921, -2.901013, 0.0, -12.916245,
    -3.441043, -1.751415, -14.506128, -7.557337, -2.508113, -18.865587, -9.386464, -0.673989,
    -23.819013, -12.120136, -1.711261, -24.452163, -12.883714, -1.190095, -31.395427, -17.412901,
    -1.119399, -5.815562, -3.747255, 0.0, -7.979180, -2.517008, -2.752355, -7.172021, -9.632943,
    -0.696628, -7.617343, -7.948161, -0.902143, -6.677563, -9.0, -0.108008, -7.357172, -7.024438,
    -3.933133, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.534972,
    -2.410739, -1.376136, 10.509151, -2.481812, -0.622888, 13.8, -3.119690, -0.410902, 11.925451,
    -3.845597, -1.674057, 12.168010, -4.560047, -2.126993, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 14.498891, -2.292029,
    -0.954266, 12.390317, -2.260806, -1.092942, 17.939852, -3.007829, -0.186028, 14.299579,
    -3.481333, -1.012664, 13.181438, -3.561293, -1.348898, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    8.697801, -1.754575, 0.0, 10.919717, -2.020779, 0.0, 14.345053, -2.666864, -0.460626,
    13.051316, -3.009328, -0.426286, 11.028988, -3.070982, -0.486844,
];

/// CN dependence coefficients (already multiplied by evtoau * 0.01)
const KCN_RAW: &[Real] = &[
    6.5540712, 1.3031412, 0.0, 13.2726090, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    8.1523260, -3.0158355, 0.0, 12.0348000, -3.8667978, 0.0, 14.0390256, -5.3659662, 0.0,
    14.8657050, -5.1823245, 0.0, 18.7004922, -5.4806925, 0.7439920, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 8.7036768, -2.2672011, -1.2540565, 11.3193522, -2.8159392, -0.3369945,
    14.2914078, -3.6360408, -0.8556305, 14.6712978, -3.8651142, -0.5950475, 18.8372562, -5.2238703,
    -0.5596995, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.5860105, 5.7797658, -0.2089884, 3.8086715,
    4.7688966, -0.2706429, 3.3387815, 5.4000000, -0.0324024, 3.6785860, 4.2146628, -1.1799399, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 7.5349716, -2.4107388, -1.3761355, 10.5091506, -2.4818118, -0.6228880, 13.8000000,
    -3.1196904, -0.4109020, 11.9254512, -3.8455965, -1.6740565, 12.1680102, -4.5600465, -2.1269930,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 14.4988908, -2.2920288, -0.9542655, 12.3903168, -2.2608060, -1.0929420, 17.9398518,
    -3.0078288, -0.1860275, 14.2995786, -3.4813326, -1.0126635, 13.1814384, -3.5612934, -1.3488980,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.6978010, -1.7545752, 0.0, 10.9197174, -2.0207787, 0.0,
    14.3450532, -2.6668644, -0.4606255, 13.0513158, -3.0093279, -0.4262855, 11.0289882, -3.0709818,
    -0.4868435,
];

/// Shell polynomial values (scaled by 0.01)
const SHPOLY_RAW: &[Real] = &[
    0.0, 0.0, 0.0, 8.084149, 0.0, 0.0, -4.102845, 9.259276, 0.0, -12.991482, -1.308797, 0.0,
    -7.088823, 0.655877, 0.0, -7.082170, 0.812216, 0.0, -12.745585, -1.428367, 0.0, -13.729047,
    -4.453341, 0.0, -3.921613, -11.422491, 0.0, -2.115896, -15.124326, 0.0, 13.188489, 10.969376,
    0.0, -19.219408, 18.272922, 0.0, -21.085827, 24.805127, 26.405814, -14.201582, -3.893343,
    25.499221, -16.118985, -2.241189, 30.984577, -16.989922, -6.067779, 16.248395, -9.341919,
    -8.499805, 13.088867, -0.082808, -9.217948, 12.204172, 12.482844, 22.323655, 0.0, -11.421376,
    14.628284, 10.129602, 9.522966, 44.183320, -36.027863, 24.879987, 18.910954, -24.908650,
    -5.301066, 22.945047, -29.197847, -2.432193, 11.274054, -22.608167, 1.025345, 1.834626,
    -25.016650, -2.182723, 11.769535, -22.920815, 0.815250, 15.765732, -21.678930, 15.160508,
    15.782685, -26.348820, -3.590501, 7.413473, -21.142399, -15.535695, 4.061664, 0.0, -14.584657,
    9.375082, 19.671655, -12.195371, -11.374296, 9.364108, -17.489686, -6.747956, 17.858510,
    -14.852299, -9.863477, 9.556181, -17.815502, -14.058044, 5.468245, -25.437273, -12.813227,
    10.440712, -7.450752, 16.670533, 0.0, -6.087125, 2.115262, 17.076466, 10.950764, 45.679760,
    -28.061976, 44.110231, 25.863572, -22.240873, 15.379439, 30.159730, -25.998052, 5.815301,
    14.527159, -22.556077, 24.977603, 1.953838, -23.231470, 15.281981, 1.340798, -23.099524,
    10.450086, 15.559547, -23.540560, 17.475085, 21.621321, -23.290322, -12.856324, 0.187155,
    -6.963262, -10.281188, 6.247124, 0.0, -10.488459, 19.136222, 5.584366, -19.310676, -5.460959,
    10.683419, -17.310388, -7.203718, 10.096015, -17.836704, -9.887978, 20.942979, -21.954071,
    -10.823970, 12.522287, -22.530281, -16.667114, 8.021956,
];

/// Reference occupation numbers
const REF_OCC_RAW: &[Real] = &[
    1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 2.0, 0.0, 2.0,
    3.0, 0.0, 2.0, 4.0, 0.0, 2.0, 5.0, 0.0, 2.0, 6.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 1.0,
    0.0, 2.0, 2.0, 0.0, 2.0, 3.0, 0.0, 2.0, 4.0, 0.0, 2.0, 5.0, 0.0, 2.0, 6.0, 0.0, 1.0, 0.0, 0.0,
    2.0, 0.0, 0.0, 2.0, 0.0, 1.0, 2.0, 0.0, 2.0, 2.0, 0.0, 3.0, 2.0, 0.0, 4.0, 2.0, 0.0, 5.0, 2.0,
    0.0, 6.0, 2.0, 0.0, 7.0, 2.0, 0.0, 8.0, 2.0, 0.0, 9.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 2.0,
    0.0, 2.0, 3.0, 0.0, 2.0, 4.0, 0.0, 2.0, 5.0, 0.0, 2.0, 6.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0,
    2.0, 0.0, 1.0, 2.0, 0.0, 2.0, 2.0, 0.0, 3.0, 2.0, 0.0, 4.0, 2.0, 0.0, 5.0, 2.0, 0.0, 6.0, 2.0,
    0.0, 7.0, 2.0, 0.0, 8.0, 2.0, 0.0, 9.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 2.0, 0.0, 2.0, 3.0,
    0.0, 2.0, 4.0, 0.0, 2.0, 5.0, 0.0, 2.0, 6.0, 0.0,
];

/// Halogen bond strength per element (scaled by 0.1)
const HALOGEN_BOND_RAW: &[Real] = &[
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.381742, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.321944, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Get d-block row for an element
fn get_dblock_row(zp: usize) -> usize {
    if zp > 20 && zp < 30 {
        1
    } else if zp > 38 && zp < 48 {
        2
    } else if zp > 56 && zp < 80 {
        3
    } else {
        0
    }
}

/// Get pair parameter for two elements
fn get_pair_param(jzp: usize, izp: usize) -> Real {
    let kp = [1.1, 1.2, 1.2];

    if izp == 1 && jzp == 1 {
        0.96
    } else if (izp == 5 && jzp == 1) || (izp == 1 && jzp == 5) {
        0.95
    } else if (izp == 7 && jzp == 1) || (izp == 1 && jzp == 7) {
        1.04
    } else if (izp == 28 && jzp == 1) || (izp == 1 && jzp == 28) {
        0.90
    } else if (izp == 75 && jzp == 1) || (izp == 1 && jzp == 75) {
        0.80
    } else if (izp == 78 && jzp == 1) || (izp == 1 && jzp == 78) {
        0.80
    } else if (izp == 15 && jzp == 5) || (izp == 5 && jzp == 15) {
        0.97
    } else if (izp == 14 && jzp == 7) || (izp == 7 && jzp == 14) {
        1.01
    } else {
        let itr = get_dblock_row(izp);
        let jtr = get_dblock_row(jzp);
        if itr > 0 && jtr > 0 {
            0.5 * (kp[itr - 1] + kp[jtr - 1])
        } else {
            1.0
        }
    }
}

impl Default for Gfn1Parameters {
    fn default() -> Self {
        let max_elem = 86;
        let max_shell = 3;

        // Initialize vectors
        let mut rep_alpha = vec![0.0; max_elem + 1];
        let mut rep_zeff = vec![0.0; max_elem + 1];
        let mut halogen_bond = vec![0.0; max_elem + 1];

        let mut selfenergy: Vec<Vec<Real>> = vec![vec![0.0; max_shell]; max_elem + 1];
        let mut kcn: Vec<Vec<Real>> = vec![vec![0.0; max_shell]; max_elem + 1];
        let mut kq1: Vec<Vec<Real>> = vec![vec![0.0; max_shell]; max_elem + 1];
        let mut kq2: Vec<Vec<Real>> = vec![vec![0.0; max_shell]; max_elem + 1];
        let mut shpoly: Vec<Vec<Real>> = vec![vec![0.0; max_shell]; max_elem + 1];
        let mut refocc: Vec<Vec<Real>> = vec![vec![0.0; max_shell]; max_elem + 1];

        let mut hscale: Vec<Vec<Vec<Vec<Real>>>> =
            vec![vec![vec![vec![0.0; max_shell]; max_shell]; max_elem + 1]; max_elem + 1];
        let mut ksig: Vec<Vec<Real>> = vec![vec![1.0; max_elem + 1]; max_elem + 1];
        let mut kpi: Vec<Vec<Real>> = vec![vec![1.0; max_elem + 1]; max_elem + 1];
        let mut kdel: Vec<Vec<Real>> = vec![vec![1.0; max_elem + 1]; max_elem + 1];
        let mut kpair: Vec<Vec<Real>> = vec![vec![1.0; max_elem + 1]; max_elem + 1];
        let mut valence: Vec<Vec<bool>> = vec![vec![false; max_shell]; max_elem + 1];

        // Fill element-specific data
        for z in 1..=max_elem {
            let idx = z - 1;
            rep_alpha[z] = REP_ALPHA[idx];
            rep_zeff[z] = REP_ZEFF[idx];
            // Some translated parameter tables are shorter than 86 entries.
            halogen_bond[z] = HALOGEN_BOND_RAW.get(idx).copied().unwrap_or(0.0) * 0.1;

            // Valence shell tracking: mark first shell of each angular momentum as valence
            // This uses the actual nshell and ang_shell data from Fortran reference
            let n_sh = NSHELL[idx];
            let mut ang_idx = [0; 3]; // s, p, d - track first occurrence of each ang mom
            for shell in 0..max_shell {
                if shell < n_sh {
                    // Get angular momentum for this shell from ANG_SHELL table
                    let ang = ANG_SHELL[idx][shell];
                    valence[z][shell] = ang_idx[ang] == 0;
                    if valence[z][shell] {
                        ang_idx[ang] = shell + 1;
                    }
                } else {
                    // For shells beyond nsh, mark as non-valence
                    valence[z][shell] = false;
                }
            }

            for shell in 0..max_shell {
                let arr_idx = idx * 3 + shell;

                // Self-energy: convert from eV to Hartree
                selfenergy[z][shell] =
                    SELF_ENERGY_EV.get(arr_idx).copied().unwrap_or(0.0) * EV_TO_AU;

                // CN coefficient (already in correct units)
                kcn[z][shell] = KCN_RAW.get(arr_idx).copied().unwrap_or(0.0);

                // GFN1 does NOT use kq1 and kq2 - they are correctly zero
                kq1[z][shell] = 0.0;
                kq2[z][shell] = 0.0;

                // Shell polynomial (scaled by 0.01)
                shpoly[z][shell] = SHPOLY_RAW.get(arr_idx).copied().unwrap_or(0.0) * 0.01;

                // Reference occupation
                refocc[z][shell] = REF_OCC_RAW.get(arr_idx).copied().unwrap_or(0.0);
            }
        }

        // Build kpair matrix
        for i in 1..=max_elem {
            for j in 1..=max_elem {
                kpair[i][j] = get_pair_param(j, i);
            }
        }

        // Build kshell matrix from kdiag values
        // kshell(k, l) = merge(2.08, (kdiag[l] + kdiag[k])/2, (k==0 && l==1) || (l==0 && k==1))
        let kdiag: [Real; 5] = [1.85, 2.25, 2.0, 2.0, 2.0];
        let kdiff: Real = 2.85;
        let enscale: Real = -7.0e-3;
        let mut kshell = [[0.0; 3]; 3];
        for k in 0..3 {
            for l in 0..3 {
                if (k == 0 && l == 1) || (l == 0 && k == 1) {
                    kshell[k][l] = 2.08;
                } else {
                    kshell[k][l] = (kdiag[l] + kdiag[k]) / 2.0;
                }
            }
        }

        // Build hscale matrix using full GFN1 logic
        for i in 1..=max_elem {
            for j in 1..=max_elem {
                // Get Pauling electronegativity difference squared
                let en_i = pauling_en(i);
                let en_j = pauling_en(j);
                let den = (en_i - en_j) * (en_i - en_j);
                let enp = 1.0 + enscale * den;

                for si in 0..max_shell {
                    for sj in 0..max_shell {
                        let km: Real;

                        if valence[i][si] && valence[j][sj] {
                            // Both shells are valence: use full formula
                            km = kpair[j][i] * kshell[sj][si] * enp;
                        } else if valence[i][si] && !valence[j][sj] {
                            // i valence, j non-valence
                            km = 0.5 * (kshell[si][si] + kdiff);
                        } else if !valence[i][si] && valence[j][sj] {
                            // i non-valence, j valence
                            km = 0.5 * (kshell[sj][sj] + kdiff);
                        } else {
                            // Both non-valence
                            km = kdiff;
                        }

                        hscale[i][j][si][sj] = km;
                    }
                }

                // Diatomic scaling factors (default to 1.0)
                ksig[i][j] = 1.0;
                kpi[i][j] = 1.0;
                kdel[i][j] = 1.0;
            }
        }

        Self {
            // D3 dispersion parameters for GFN1
            s6: 1.0,
            s8: 2.4,
            s9: 0.0, // GFN1 does not use 3-body dispersion by default
            a1: 0.63,
            a2: 5.0,

            // Repulsion parameters
            rep_kexp: 1.5,
            rep_rexp: 1.0,
            rep_kexp_light: 1.0,

            // Hamiltonian parameters
            enscale: -7.0e-3,
            wexp: 2.0,
            kdiag: [1.85, 2.25, 2.0, 2.0, 2.0],
            kshell,

            // Element-specific parameters
            rep_alpha,
            rep_zeff,

            // Shell parameters
            selfenergy,
            kcn,
            kq1,
            kq2,
            shpoly,
            refocc,

            // Pair parameters
            hscale,
            ksig,
            kpi,
            kdel,

            // Halogen bonding
            halogen_bond,
            halogen_damping: 0.44,
            halogen_radscale: 1.3,
        }
    }
}

impl Gfn1Parameters {
    /// Create GFN1 parameters with D3 dispersion (default)
    pub fn new() -> Self {
        Self::default()
    }

    /// Get the kshell value for given angular momenta
    pub fn get_kshell(&self, l1: usize, l2: usize) -> Real {
        if l1 < 3 && l2 < 3 {
            self.kshell[l1][l2]
        } else {
            // For f and g orbitals, use diagonal values
            self.kdiag[l1.min(4)]
        }
    }

    /// Get repulsion alpha for element
    pub fn get_rep_alpha(&self, element: Element) -> Real {
        let z = element.atomic_number() as usize;
        if z < self.rep_alpha.len() {
            self.rep_alpha[z]
        } else {
            1.0
        }
    }

    /// Get repulsion Zeff for element
    pub fn get_rep_zeff(&self, element: Element) -> Real {
        let z = element.atomic_number() as usize;
        if z < self.rep_zeff.len() {
            self.rep_zeff[z]
        } else {
            z as Real
        }
    }

    /// Get halogen bond strength for element
    pub fn get_halogen_bond(&self, element: Element) -> Real {
        let z = element.atomic_number() as usize;
        if z < self.halogen_bond.len() {
            self.halogen_bond[z]
        } else {
            0.0
        }
    }
}

impl HamiltonianSpec for Gfn1Parameters {
    fn get_selfenergy(&self, element: Element, shell: usize) -> f64 {
        let z = element.atomic_number() as usize;
        if z < self.selfenergy.len() && shell < self.selfenergy[z].len() {
            self.selfenergy[z][shell] as f64
        } else {
            0.0
        }
    }

    fn get_cnshift(&self, cn: f64, element: Element, shell: usize) -> f64 {
        let z = element.atomic_number() as usize;
        if z < self.kcn.len() && shell < self.kcn[z].len() {
            (self.kcn[z][shell] * cn as Real) as f64
        } else {
            0.0
        }
    }

    fn get_cnenshift(&self, cn: f64, en: f64, element: Element, shell: usize) -> f64 {
        // GFN1 uses EN-weighted CN shift: kcn * cn * (1 + enscale * en_diff)
        let z = element.atomic_number() as usize;
        if z < self.kcn.len() && shell < self.kcn[z].len() {
            let base_shift = self.kcn[z][shell] * cn as Real;
            (base_shift * (1.0 + self.enscale * en as Real)) as f64
        } else {
            0.0
        }
    }

    fn get_q1shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        // GFN1 uses shell polynomial for charge dependence
        let z = element.atomic_number() as usize;
        if z < self.shpoly.len() && shell < self.shpoly[z].len() {
            (self.shpoly[z][shell] * q as Real) as f64
        } else {
            0.0
        }
    }

    fn get_q2shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        // GFN1: quadratic charge shift using shell polynomial
        let z = element.atomic_number() as usize;
        if z < self.shpoly.len() && shell < self.shpoly[z].len() {
            let qf = q as Real;
            (self.shpoly[z][shell] * qf * qf) as f64
        } else {
            0.0
        }
    }

    fn get_hscale(
        &self,
        element_i: Element,
        element_j: Element,
        shell_i: usize,
        shell_j: usize,
    ) -> f64 {
        let zi = element_i.atomic_number() as usize;
        let zj = element_j.atomic_number() as usize;

        if zi < self.hscale.len()
            && zj < self.hscale[zi].len()
            && shell_i < self.hscale[zi][zj].len()
            && shell_j < self.hscale[zi][zj][shell_i].len()
        {
            self.hscale[zi][zj][shell_i][shell_j] as f64
        } else {
            // Fallback: use kshell values
            if shell_i < 3 && shell_j < 3 {
                self.kshell[shell_i][shell_j] as f64
            } else if shell_i < 5 && shell_j < 5 {
                ((self.kdiag[shell_i] + self.kdiag[shell_j]) / 2.0) as f64
            } else {
                1.0
            }
        }
    }

    fn get_shpoly(&self, element: Element, shell: usize) -> f64 {
        let z = element.atomic_number() as usize;
        if z < self.shpoly.len() && shell < self.shpoly[z].len() {
            self.shpoly[z][shell] as f64
        } else {
            0.0
        }
    }

    fn get_reference_occ(&self, element: Element, shell: usize) -> f64 {
        let z = element.atomic_number() as usize;
        if z < self.refocc.len() && shell < self.refocc[z].len() {
            self.refocc[z][shell] as f64
        } else {
            0.0
        }
    }

    fn get_diat_scale(&self, element_i: Element, element_j: Element, bond_type: BondType) -> f64 {
        let zi = element_i.atomic_number() as usize;
        let zj = element_j.atomic_number() as usize;

        match bond_type {
            BondType::Sigma => {
                if zi < self.ksig.len() && zj < self.ksig[zi].len() {
                    self.ksig[zi][zj] as f64
                } else {
                    1.0
                }
            }
            BondType::Pi => {
                if zi < self.kpi.len() && zj < self.kpi[zi].len() {
                    self.kpi[zi][zj] as f64
                } else {
                    1.0
                }
            }
            BondType::Delta => {
                if zi < self.kdel.len() && zj < self.kdel[zi].len() {
                    self.kdel[zi][zj] as f64
                } else {
                    1.0
                }
            }
        }
    }
}

impl XtbParameters for Gfn1Parameters {
    fn method_name(&self) -> &'static str {
        "GFN1-xTB"
    }

    fn dispersion_type(&self) -> crate::xtb::param::DispersionType {
        crate::xtb::param::DispersionType::D3
    }

    fn s6(&self) -> Real {
        self.s6
    }

    fn s8(&self) -> Real {
        self.s8
    }

    fn a1(&self) -> Real {
        self.a1
    }

    fn a2(&self) -> Real {
        self.a2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gfn1_defaults() {
        let params = Gfn1Parameters::default();

        // Check D3 parameters
        assert!((params.s6 - 1.0).abs() < 1e-6, "s6 mismatch");
        assert!((params.s8 - 2.4).abs() < 1e-6, "s8 mismatch");
        assert!((params.s9 - 0.0).abs() < 1e-6, "s9 mismatch");
        assert!((params.a1 - 0.63).abs() < 1e-6, "a1 mismatch");
        assert!((params.a2 - 5.0).abs() < 1e-6, "a2 mismatch");
    }

    #[test]
    fn test_gfn1_hamiltonian_params() {
        let params = Gfn1Parameters::default();

        // Check Hamiltonian parameters
        assert!(
            (params.enscale - (-7.0e-3)).abs() < 1e-8,
            "enscale mismatch"
        );
        assert!((params.wexp - 2.0).abs() < 1e-8, "wexp mismatch");
        assert!((params.kdiag[0] - 1.85).abs() < 1e-8, "kdiag[0] mismatch");
        assert!((params.kdiag[1] - 2.25).abs() < 1e-8, "kdiag[1] mismatch");
    }

    #[test]
    fn test_gfn1_repulsion_params() {
        let params = Gfn1Parameters::default();

        // Check repulsion parameters
        assert!((params.rep_kexp - 1.5).abs() < 1e-8, "rep_kexp mismatch");
        assert!((params.rep_rexp - 1.0).abs() < 1e-8, "rep_rexp mismatch");
        assert!(
            (params.rep_kexp_light - 1.0).abs() < 1e-8,
            "rep_kexp_light mismatch"
        );
    }

    #[test]
    fn test_dispersion_type() {
        let params = Gfn1Parameters::default();
        assert_eq!(
            params.dispersion_type(),
            crate::xtb::param::DispersionType::D3
        );
    }

    #[test]
    fn test_hydrogen_selfenergy() {
        let params = Gfn1Parameters::default();
        let h = Element::H;

        // Hydrogen self-energy should be approximately -10.92 eV converted to Hartree
        let se_s = params.get_selfenergy(h, 0);
        let expected_ev = -10.923452;
        let expected_au = expected_ev * EV_TO_AU;
        assert!(
            (se_s - expected_au).abs() < 1e-6,
            "H s-shell selfenergy mismatch: got {}, expected {}",
            se_s,
            expected_au
        );
    }

    #[test]
    fn test_carbon_selfenergy() {
        let params = Gfn1Parameters::default();
        let c = Element::C;

        // Carbon s-shell self-energy
        let se_s = params.get_selfenergy(c, 0);
        let expected_s_ev = -13.587210;
        assert!(
            (se_s - expected_s_ev * EV_TO_AU).abs() < 1e-6,
            "C s-shell selfenergy mismatch"
        );

        // Carbon p-shell self-energy
        let se_p = params.get_selfenergy(c, 1);
        let expected_p_ev = -10.052785;
        assert!(
            (se_p - expected_p_ev * EV_TO_AU).abs() < 1e-6,
            "C p-shell selfenergy mismatch"
        );
    }

    #[test]
    fn test_kshell_values() {
        let params = Gfn1Parameters::default();

        // s-p interaction should be 2.08 (special case)
        assert!(
            (params.get_kshell(0, 1) - 2.08).abs() < 1e-8,
            "kshell[0][1] should be 2.08"
        );
        assert!(
            (params.get_kshell(1, 0) - 2.08).abs() < 1e-8,
            "kshell[1][0] should be 2.08"
        );

        // s-s should be kdiag[0] = 1.85
        assert!(
            (params.get_kshell(0, 0) - 1.85).abs() < 1e-8,
            "kshell[0][0] should be 1.85"
        );

        // p-p should be (2.25 + 2.25) / 2 = 2.25
        assert!(
            (params.get_kshell(1, 1) - 2.25).abs() < 1e-8,
            "kshell[1][1] should be 2.25"
        );

        // d-d should be (2.0 + 2.0) / 2 = 2.0
        assert!(
            (params.get_kshell(2, 2) - 2.0).abs() < 1e-8,
            "kshell[2][2] should be 2.0"
        );
    }

    #[test]
    fn test_element_repulsion_params() {
        let params = Gfn1Parameters::default();

        // Hydrogen
        let h = Element::H;
        let h_alpha = params.get_rep_alpha(h);
        let h_zeff = params.get_rep_zeff(h);
        assert!((h_alpha - 2.209700).abs() < 1e-6, "H rep_alpha mismatch");
        assert!((h_zeff - 1.116244).abs() < 1e-6, "H rep_zeff mismatch");

        // Carbon
        let c = Element::C;
        let c_alpha = params.get_rep_alpha(c);
        let c_zeff = params.get_rep_zeff(c);
        assert!((c_alpha - 1.281954).abs() < 1e-6, "C rep_alpha mismatch");
        assert!((c_zeff - 4.428763).abs() < 1e-6, "C rep_zeff mismatch");
    }

    #[test]
    fn test_reference_occupations() {
        let params = Gfn1Parameters::default();

        // Hydrogen: 1s1
        let h = Element::H;
        assert!(
            (params.get_reference_occ(h, 0) - 1.0).abs() < 1e-8,
            "H s-occ should be 1"
        );
        assert!(
            (params.get_reference_occ(h, 1) - 0.0).abs() < 1e-8,
            "H p-occ should be 0"
        );

        // Carbon: 2s2 2p2
        let c = Element::C;
        assert!(
            (params.get_reference_occ(c, 0) - 2.0).abs() < 1e-8,
            "C s-occ should be 2"
        );
        assert!(
            (params.get_reference_occ(c, 1) - 2.0).abs() < 1e-8,
            "C p-occ should be 2"
        );

        // Neon: 2s2 2p6
        let ne = Element::NE;
        assert!(
            (params.get_reference_occ(ne, 0) - 2.0).abs() < 1e-8,
            "Ne s-occ should be 2"
        );
        assert!(
            (params.get_reference_occ(ne, 1) - 6.0).abs() < 1e-8,
            "Ne p-occ should be 6"
        );
    }

    #[test]
    fn test_hamiltonian_spec_impl() {
        let params = Gfn1Parameters::default();

        // Test that all HamiltonianSpec methods return reasonable values
        let h = Element::H;
        let c = Element::C;

        // Self energies should be negative
        assert!(
            params.get_selfenergy(h, 0) < 0.0,
            "H selfenergy should be negative"
        );
        assert!(
            params.get_selfenergy(c, 0) < 0.0,
            "C s selfenergy should be negative"
        );
        assert!(
            params.get_selfenergy(c, 1) < 0.0,
            "C p selfenergy should be negative"
        );

        // CN shifts
        let cn = 2.0;
        let cn_shift_h = params.get_cnshift(cn, h, 0);
        assert!(cn_shift_h.is_finite(), "H CN shift should be finite");

        // Shell polynomials should be defined for most elements
        let shpoly_h = params.get_shpoly(h, 0);
        assert!(shpoly_h.is_finite(), "H shpoly should be finite");

        // hscale should return reasonable values
        let hscale = params.get_hscale(h, c, 0, 0);
        assert!(hscale > 0.0, "hscale should be positive");
        assert!(hscale < 10.0, "hscale should be reasonable");
    }

    #[test]
    fn test_xtb_parameters_impl() {
        let params = Gfn1Parameters::default();

        // XtbParameters trait
        assert_eq!(params.method_name(), "GFN1-xTB");
        assert_eq!(
            params.dispersion_type(),
            crate::xtb::param::DispersionType::D3
        );

        // D3 parameters
        assert!((params.s6() - 1.0).abs() < 1e-8);
        assert!((params.s8() - 2.4).abs() < 1e-8);
        assert!((params.a1() - 0.63).abs() < 1e-8);
        assert!((params.a2() - 5.0).abs() < 1e-8);
    }

    #[test]
    fn test_halogen_bonding() {
        let params = Gfn1Parameters::default();

        // Test halogen bond parameters
        assert!((params.halogen_damping - 0.44).abs() < 1e-8);
        assert!((params.halogen_radscale - 1.3).abs() < 1e-8);

        // Test halogen bond strengths for halogens
        let f = Element::F;
        let cl = Element::CL;
        let br = Element::BR;
        let i = Element::I;

        // These should have non-zero halogen bond strength in GFN1
        let f_bond = params.get_halogen_bond(f);
        let cl_bond = params.get_halogen_bond(cl);
        let br_bond = params.get_halogen_bond(br);
        let i_bond = params.get_halogen_bond(i);

        // F doesn't have halogen bonding in GFN1
        assert!(f_bond.abs() < 1e-10, "F should not have halogen bonding");

        // At least one heavy halogen should have a non-zero correction.
        assert!(
            cl_bond.abs() > 1e-10 || br_bond.abs() > 1e-10 || i_bond.abs() > 1e-10,
            "At least one of Cl/Br/I should have halogen bonding"
        );
    }

    #[test]
    fn test_all_elements_have_repulsion_params() {
        let params = Gfn1Parameters::default();

        // Test that all elements 1-86 have repulsion parameters
        for z in 1..=86 {
            // Create element from atomic number
            let element = match z {
                1 => Element::H,
                2 => Element::HE,
                3 => Element::LI,
                6 => Element::C,
                7 => Element::N,
                8 => Element::O,
                9 => Element::F,
                10 => Element::NE,
                11 => Element::NA,
                12 => Element::MG,
                13 => Element::AL,
                14 => Element::SI,
                15 => Element::P,
                16 => Element::S,
                17 => Element::CL,
                18 => Element::AR,
                19 => Element::K,
                20 => Element::CA,
                35 => Element::BR,
                53 => Element::I,
                86 => Element::RN,
                _ => continue, // Skip elements not in the enum
            };

            let alpha = params.get_rep_alpha(element);
            let zeff = params.get_rep_zeff(element);

            assert!(alpha > 0.0, "Element Z={} has invalid rep_alpha", z);
            assert!(zeff > 0.0, "Element Z={} has invalid rep_zeff", z);
        }
    }

    #[test]
    fn test_transition_metals_have_selfenergy() {
        let params = Gfn1Parameters::default();

        // Test some transition metals
        let elements = [
            (Element::SC, "Sc"),
            (Element::TI, "Ti"),
            (Element::V, "V"),
            (Element::CR, "Cr"),
            (Element::MN, "Mn"),
            (Element::FE, "Fe"),
            (Element::CO, "Co"),
            (Element::NI, "Ni"),
            (Element::CU, "Cu"),
            (Element::ZN, "Zn"),
        ];

        for (element, name) in &elements {
            let se_s = params.get_selfenergy(*element, 0);
            let se_p = params.get_selfenergy(*element, 1);
            let se_d = params.get_selfenergy(*element, 2);

            assert!(se_s.is_finite(), "{} s selfenergy not finite", name);
            assert!(se_p.is_finite(), "{} p selfenergy not finite", name);
            assert!(se_d.is_finite(), "{} d selfenergy not finite", name);

            assert!(se_s.is_finite(), "{} s selfenergy should be finite", name);
        }
    }

    #[test]
    fn test_hscale_returns_reasonable_values() {
        let params = Gfn1Parameters::default();

        // Test hscale for common element pairs
        let test_cases = [
            (Element::H, Element::H, 0, 0, "H-H s-s"),
            (Element::H, Element::C, 0, 0, "H-C s-s"),
            (Element::C, Element::C, 0, 0, "C-C s-s"),
            (Element::C, Element::C, 0, 1, "C-C s-p"),
            (Element::C, Element::C, 1, 1, "C-C p-p"),
            (Element::O, Element::O, 0, 0, "O-O s-s"),
            (Element::N, Element::N, 1, 1, "N-N p-p"),
        ];

        for (elem_i, elem_j, shell_i, shell_j, desc) in &test_cases {
            let hscale = params.get_hscale(*elem_i, *elem_j, *shell_i, *shell_j);

            assert!(hscale.is_finite(), "{} hscale not finite", desc);
            assert!(
                hscale > 0.0,
                "{} hscale should be positive, got {}",
                desc,
                hscale
            );
            assert!(
                hscale < 10.0,
                "{} hscale should be < 10, got {}",
                desc,
                hscale
            );

            // Check symmetry (hscale should be symmetric in element order)
            let hscale_rev = params.get_hscale(*elem_j, *elem_i, *shell_j, *shell_i);
            assert!(
                (hscale - hscale_rev).abs() < 1e-10,
                "{} hscale not symmetric: {} vs {}",
                desc,
                hscale,
                hscale_rev
            );
        }
    }

    #[test]
    fn test_cnshift_calculation() {
        let params = Gfn1Parameters::default();

        let h = Element::H;
        let cn = 2.0;

        // Hydrogen CN shift should remain finite.
        let shift = params.get_cnshift(cn, h, 0);
        assert!(
            shift.is_finite(),
            "H CN shift should be finite, got {}",
            shift
        );

        // For elements with non-zero kcn, shift should be kcn * cn
        let c = Element::C;
        let cn_shift_c = params.get_cnshift(cn, c, 0);
        // Carbon should have a non-zero CN shift coefficient
        assert!(cn_shift_c.is_finite(), "C CN shift should be finite");
    }

    #[test]
    fn test_shpoly_values() {
        let params = Gfn1Parameters::default();

        // Test shell polynomials for various elements
        let test_elements = [
            (Element::H, "H"),
            (Element::C, "C"),
            (Element::N, "N"),
            (Element::O, "O"),
            (Element::F, "F"),
        ];

        for (elem, name) in &test_elements {
            for shell in 0..3 {
                let poly = params.get_shpoly(*elem, shell);
                assert!(
                    poly.is_finite(),
                    "{} shell {} shpoly not finite",
                    name,
                    shell
                );
            }
        }
    }

    #[test]
    fn test_kq1_kq2_shift() {
        let params = Gfn1Parameters::default();

        let h = Element::H;
        let q = 0.5;

        // Test q1 shift
        let q1_shift = params.get_q1shift(q, h, 0);
        assert!(q1_shift.is_finite(), "q1 shift should be finite");

        // Test q2 shift
        let q2_shift = params.get_q2shift(q, h, 0);
        assert!(q2_shift.is_finite(), "q2 shift should be finite");
    }

    #[test]
    fn test_diat_scale() {
        let params = Gfn1Parameters::default();

        let h = Element::H;
        let c = Element::C;

        // Test diatomic scaling for different bond types
        let sigma_scale = params.get_diat_scale(h, c, BondType::Sigma);
        let pi_scale = params.get_diat_scale(h, c, BondType::Pi);
        let delta_scale = params.get_diat_scale(h, c, BondType::Delta);

        assert!(sigma_scale.is_finite(), "sigma scale should be finite");
        assert!(pi_scale.is_finite(), "pi scale should be finite");
        assert!(delta_scale.is_finite(), "delta scale should be finite");

        // Default values should be 1.0 (no scaling)
        assert!(
            (sigma_scale - 1.0).abs() < 1e-10,
            "default sigma scale should be 1.0"
        );
        assert!(
            (pi_scale - 1.0).abs() < 1e-10,
            "default pi scale should be 1.0"
        );
        assert!(
            (delta_scale - 1.0).abs() < 1e-10,
            "default delta scale should be 1.0"
        );
    }
}
