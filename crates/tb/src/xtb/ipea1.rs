//! IPEA1-xTB parameters for ionization potentials and electron affinities
//!
//! # ARCHIVED — UNMAINTAINED
//!
//! IPEA1-xTB is **not a maintained method in this project**. Only GFN2-xTB and
//! g-xTB are developed and validated here. This module is retained for
//! reference only: it is not exercised by the validation suite and its results
//! are **known to be wrong**, for the same reason as [`crate::xtb::gfn1`] —
//! [`crate::coulomb::charge::ChargeCoulomb::from_ipea1`] never populates a
//! Hubbard tensor, so the SCF falls back to GFN2 shell electrostatics.
//!
//! Do not build on this module and do not report its energies as IPEA1-xTB.
//!
//! Reference: tblite/src/tblite/xtb/ipea1.f90
//!
//! IPEA1-xTB is a variant of GFN1-xTB specifically parameterized for
//! ionization potentials and electron affinities. It uses the same basic
//! Hamiltonian structure as GFN1 but with different parameter values.
//!
//! Reference publication:
//! Asgeirsson, V.; Birgisson, O.; Bjornsson, R.; Becker, M.; Weber, C.
//! J. Chem. Theory Comput. 2021, 17, 4921-4937

use crate::xtb::param::XtbParameters;
use crate::xtb::spec::{BondType, HamiltonianSpec};
use mctc::data::pauling_en;
use mctc::env::Real;
use mctc::io::Element;

/// Conversion factor from eV to Hartree (atomic units)
const EV_TO_AU: Real = 1.0 / 27.211386245988;

/// IPEA1-xTB method parameters
#[derive(Debug, Clone)]
pub struct Ipea1Parameters {
    // Dispersion parameters (D3)
    pub s6: Real,
    pub s8: Real,
    pub s9: Real,
    pub a1: Real,
    pub a2: Real,
    // Repulsion parameters
    pub rep_kexp: Real,
    pub rep_rexp: Real,
    pub rep_kexp_light: Real,
    // Hamiltonian parameters
    pub enscale: Real,
    pub wexp: Real,
    pub kdiag: [Real; 5],
    pub kshell: [[Real; 3]; 3],
    // Element-specific parameters
    pub rep_alpha: Vec<Real>,
    pub rep_zeff: Vec<Real>,
    // Shell parameters
    pub selfenergy: Vec<Vec<Real>>,
    pub kcn: Vec<Vec<Real>>,
    pub kq1: Vec<Vec<Real>>,
    pub kq2: Vec<Vec<Real>>,
    pub shpoly: Vec<Vec<Real>>,
    pub refocc: Vec<Vec<Real>>,
    // Pair parameters
    pub hscale: Vec<Vec<Vec<Vec<Real>>>>,
    pub ksig: Vec<Vec<Real>>,
    pub kpi: Vec<Vec<Real>>,
    pub kdel: Vec<Vec<Real>>,
    // Halogen bonding
    pub halogen_bond: Vec<Real>,
    pub halogen_damping: Real,
    pub halogen_radscale: Real,
}

// IPEA1-specific parameter data
const IPEA1_REP_ALPHA: [Real; 86] = [
    2.133166, 1.382907, 0.630666, 0.830517, 1.066430, 1.206815, 1.622255, 2.002624, 2.538852,
    3.038727, 0.678744, 0.796201, 0.929219, 0.948165, 1.047895, 1.170894, 1.404155, 1.323756,
    0.581529, 0.665588, 0.760117, 0.817434, 1.067056, 0.984779, 1.034098, 1.136974, 1.202626,
    1.405045, 1.224139, 1.093312, 0.982124, 1.076416, 1.227794, 1.229699, 1.153580, 1.335287,
    0.554032, 0.657904, 0.760144, 0.709735, 0.909696, 0.961038, 1.028240, 1.066144, 1.131380,
    1.226066, 1.029976, 0.928849, 0.822482, 0.954713, 0.976956, 0.954405, 0.949181, 1.074785,
    0.579919, 0.606485, 1.311200, 0.839861, 0.847281, 0.854701, 0.862121, 0.869541, 0.876961,
    0.884381, 0.891801, 0.899221, 0.906641, 0.914061, 0.921481, 0.928901, 0.936321, 0.831440,
    1.001602, 1.054268, 1.295110, 1.163798, 1.280092, 1.356651, 1.464120, 1.147709, 0.959310,
    0.975700, 0.952375, 1.013118, 0.964652, 0.998641,
];

const IPEA1_REP_ZEFF: [Real; 86] = [
    1.292559, 0.440231, 2.747587, 4.557601, 5.255954, 4.427268, 5.500005, 5.178714, 7.370899,
    9.102523, 9.192606, 12.176772, 16.283595, 16.898359, 16.296596, 15.831707, 17.000000,
    17.153132, 20.831436, 19.840212, 23.231297, 15.054336, 21.158314, 22.335723, 21.161245,
    24.885518, 25.477503, 17.151988, 24.562118, 35.552646, 36.575935, 39.096346, 38.315669,
    34.959310, 35.000000, 36.000000, 39.653032, 38.924904, 39.000000, 37.288814, 35.440124,
    38.163829, 43.000000, 44.492732, 45.241537, 41.939426, 47.198422, 49.016827, 51.718417,
    54.503455, 52.995653, 50.537298, 53.000000, 52.500985, 65.029838, 46.532974, 48.337542,
    30.638143, 34.130718, 37.623294, 41.115870, 44.608445, 48.101021, 51.593596, 55.086172,
    58.578748, 62.071323, 65.563899, 69.056474, 72.549050, 76.041625, 55.350542, 50.858491,
    74.000000, 75.000000, 76.000000, 77.000000, 78.000000, 79.000000, 80.000000, 84.050696,
    101.661715, 83.000000, 84.000000, 85.000000, 86.000000,
];

// Self-energy values in eV (to be converted to Hartree)
const IPEA1_SELF_ENERGY_EV: &[Real] = &[
    -10.707266, -0.563603, 0.0, -23.906092, 0.0, 0.0, -6.670066, -2.822838, 0.0, -9.566850,
    -5.682275, 0.0, -12.300833, -6.934149, 0.0, -13.352965, -9.391571, 0.0, -19.560900, -12.058158,
    0.0, -23.315400, -16.562405, 0.0, -24.400275, -16.913750, 0.0, -31.553900, -18.175600,
    1.961700, -4.867000, -2.464200, 0.0, -10.122350, -2.409250, 0.0, -12.967925, -2.822775,
    -1.596725, -14.517325, -7.148525, -2.335600, -18.822100, -8.948700, -0.480300, -23.710500,
    -11.618000, -1.490700, -24.293450, -12.322700, -0.917300, -31.188050, -16.730900, -1.015800,
    -6.108800, -3.969600, 0.0, -8.260400, -2.500000, -2.500000, -7.413600, -9.364800, -0.600000,
    -7.854000, -7.673600, -0.800000, -6.911200, -8.716800, -0.100000, -7.586000, -6.732800,
    -4.000000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.534972,
    -2.410739, -1.376136, 10.509151, -2.481812, -0.622888, 13.8, -3.119690, -0.410902, 11.925451,
    -3.845597, -1.674057, 12.168010, -4.560047, -2.126993, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 14.498891, -2.292029,
    -0.954266, 12.390317, -2.260806, -1.092942, 17.939852, -3.007829, -0.186028, 14.299579,
    -3.481333, -1.012664, 13.181438, -3.561293, -1.348898, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.697801, -1.754575, 0.0,
    10.919717, -2.020779, 0.0, 14.345053, -2.666864, -0.460626, 13.051316, -3.009328, -0.426286,
    11.028988, -3.070982, -0.486844,
];

// CN dependence coefficients (already multiplied by evtoau * 0.01)
const IPEA1_KCN_RAW: &[Real] = &[
    6.5540712,
    1.3031412,
    0.0,
    13.2726090,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    8.1523260,
    -3.0158355,
    0.0,
    12.0348000,
    -3.8667978,
    0.0,
    14.0390256,
    -5.3659662,
    0.0,
    14.8657050,
    -5.1823245,
    0.0,
    18.7004922,
    -5.4806925,
    0.7439920,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    8.7036768,
    -2.2672011,
    -1.2540565,
    11.3193522,
    -2.8159392,
    -0.3369945,
    14.2914078,
    -3.6360408,
    -0.8556305,
    14.6712978,
    -3.8651142,
    -0.5950475,
    18.8372562,
    -5.2238703,
    -0.5596995,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    3.5860105,
    5.7797658,
    -0.2089884,
    3.8086715,
    4.7688966,
    -0.2706429,
    3.3387815,
    5.4000000,
    -0.0324024,
    3.6785860,
    4.2146628,
    -1.1799399,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -5.3699856,
    -1.7533377,
    -1.0012989,
    -7.4843930,
    -1.7682948,
    -0.4442040,
    -9.8220000,
    -2.2317785,
    -0.2935015,
    -8.4802515,
    -2.7311398,
    -1.1907393,
    -8.6536500,
    -3.2400338,
    -1.5117093,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -10.3135080,
    -1.6285935,
    -0.6780465,
    -8.8124755,
    -1.6080045,
    -0.7771020,
    -12.7528970,
    -2.1384495,
    -0.1324485,
    -10.1696310,
    -2.4752475,
    -0.7199895,
    -9.3756465,
    -2.5321335,
    -0.9592135,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -6.1785155,
    -1.2475535,
    0.0,
    -7.7558390,
    -1.4368355,
    0.0,
    -10.1914740,
    -1.8954755,
    -0.3273045,
    -9.2730935,
    -2.1388575,
    -0.3018990,
    -7.8339925,
    -2.1826930,
    -0.3448745,
];

// Shell polynomial values (scaled by 0.01)
const IPEA1_SHPOLY_RAW: &[Real] = &[
    0.0,
    0.0,
    0.0,
    8.084149,
    0.0,
    0.0,
    -4.102845,
    9.259276,
    0.0,
    -12.991482,
    -1.308797,
    0.0,
    -7.088823,
    0.655877,
    0.0,
    -7.082170,
    0.812216,
    0.0,
    -12.745585,
    -1.428367,
    0.0,
    -13.729047,
    -4.453341,
    0.0,
    -3.921613,
    -11.422491,
    0.0,
    -2.115896,
    -15.124326,
    0.0,
    13.188489,
    10.969376,
    0.0,
    -19.219408,
    18.272922,
    0.0,
    -21.085827,
    24.805127,
    26.405814,
    -14.201582,
    -3.893343,
    25.499221,
    -16.118985,
    -2.241189,
    30.984577,
    -16.989922,
    -6.067779,
    16.248395,
    -9.341919,
    -8.499805,
    13.088867,
    -0.082808,
    -9.217948,
    12.204172,
    12.482844,
    22.323655,
    0.0,
    -11.421376,
    14.628284,
    10.129602,
    9.522966,
    44.183320,
    -36.027863,
    24.879987,
    18.910954,
    -24.908650,
    -5.301066,
    22.945047,
    -29.197847,
    -2.432193,
    11.274054,
    -22.608167,
    1.025345,
    1.834626,
    -25.016650,
    -2.182723,
    11.769535,
    -22.920815,
    0.815250,
    15.765732,
    -21.678930,
    15.160508,
    15.782685,
    -26.348820,
    -3.590501,
    7.413473,
    -21.142399,
    -15.535695,
    4.061664,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -5.3699856,
    -1.7533377,
    -1.0012989,
    -7.4843930,
    -1.7682948,
    -0.4442040,
    -9.8220000,
    -2.2317785,
    -0.2935015,
    -8.4802515,
    -2.7311398,
    -1.1907393,
    -8.6536500,
    -3.2400338,
    -1.5117093,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -10.3135080,
    -1.6285935,
    -0.6780465,
    -8.8124755,
    -1.6080045,
    -0.7771020,
    -12.7528970,
    -2.1384495,
    -0.1324485,
    -10.1696310,
    -2.4752475,
    -0.7199895,
    -9.3756465,
    -2.5321335,
    -0.9592135,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -6.1785155,
    -1.2475535,
    0.0,
    -7.7558390,
    -1.4368355,
    0.0,
    -10.1914740,
    -1.8954755,
    -0.3273045,
    -9.2730935,
    -2.1388575,
    -0.3018990,
    -7.8339925,
    -2.1826930,
    -0.3448745,
];

const IPEA1_REF_OCC_RAW: &[Real] = &[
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

const IPEA1_HALOGEN_BOND_RAW: &[Real] = &[
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.381742, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.321944, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0,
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

impl Default for Ipea1Parameters {
    fn default() -> Self {
        let max_elem = 86;
        let max_shell = 3;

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

        for z in 1..=max_elem {
            let idx = z - 1;
            rep_alpha[z] = IPEA1_REP_ALPHA[idx];
            rep_zeff[z] = IPEA1_REP_ZEFF[idx];
            // Some translated parameter tables are shorter than 86 entries.
            halogen_bond[z] = IPEA1_HALOGEN_BOND_RAW.get(idx).copied().unwrap_or(0.0) * 0.1;

            // Valence shell tracking: mark first shell of each angular momentum as valence
            let mut ang_idx = [0; 3]; // s, p, d
            for shell in 0..max_shell {
                // Get angular momentum for this shell (based on shell index)
                let ang = if shell == 0 {
                    0
                } else if shell == 1 {
                    1
                } else {
                    2
                };
                valence[z][shell] = ang_idx[ang] == 0;
                if valence[z][shell] {
                    ang_idx[ang] = shell + 1;
                }
            }

            for shell in 0..max_shell {
                let arr_idx = idx * 3 + shell;
                selfenergy[z][shell] =
                    IPEA1_SELF_ENERGY_EV.get(arr_idx).copied().unwrap_or(0.0) * EV_TO_AU;
                kcn[z][shell] = IPEA1_KCN_RAW.get(arr_idx).copied().unwrap_or(0.0);
                // IPEA1 does NOT use kq1 and kq2 - they are correctly zero
                kq1[z][shell] = 0.0;
                kq2[z][shell] = 0.0;
                shpoly[z][shell] = IPEA1_SHPOLY_RAW.get(arr_idx).copied().unwrap_or(0.0) * 0.01;
                refocc[z][shell] = IPEA1_REF_OCC_RAW.get(arr_idx).copied().unwrap_or(0.0);
            }
        }

        // Build kpair matrix
        for i in 1..=max_elem {
            for j in 1..=max_elem {
                kpair[i][j] = get_pair_param(j, i);
            }
        }

        let kdiag: [Real; 5] = [2.15, 2.30, 2.0, 2.0, 2.0];
        let kdiff: Real = 2.25;
        let enscale: Real = -7.0e-3;
        let mut kshell = [[0.0; 3]; 3];
        for k in 0..3 {
            for l in 0..3 {
                if (k == 0 && l == 1) || (l == 0 && k == 1) {
                    kshell[k][l] = 2.25;
                } else {
                    kshell[k][l] = (kdiag[l] + kdiag[k]) / 2.0;
                }
            }
        }

        // Build hscale matrix using full IPEA1 logic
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

                ksig[i][j] = 1.0;
                kpi[i][j] = 1.0;
                kdel[i][j] = 1.0;
            }
        }

        Self {
            s6: 1.0,
            s8: 2.4,
            s9: 0.0,
            a1: 0.63,
            a2: 5.0,
            rep_kexp: 1.5,
            rep_rexp: 1.0,
            rep_kexp_light: 1.0,
            enscale: -7.0e-3,
            wexp: 2.0,
            kdiag,
            kshell,
            rep_alpha,
            rep_zeff,
            selfenergy,
            kcn,
            kq1,
            kq2,
            shpoly,
            refocc,
            hscale,
            ksig,
            kpi,
            kdel,
            halogen_bond,
            halogen_damping: 0.44,
            halogen_radscale: 1.3,
        }
    }
}

impl Ipea1Parameters {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_kshell(&self, l1: usize, l2: usize) -> Real {
        if l1 < 3 && l2 < 3 {
            self.kshell[l1][l2]
        } else {
            self.kdiag[l1.min(4)]
        }
    }

    pub fn get_rep_alpha(&self, element: Element) -> Real {
        let z = element.atomic_number() as usize;
        if z < self.rep_alpha.len() {
            self.rep_alpha[z]
        } else {
            1.0
        }
    }

    pub fn get_rep_zeff(&self, element: Element) -> Real {
        let z = element.atomic_number() as usize;
        if z < self.rep_zeff.len() {
            self.rep_zeff[z]
        } else {
            z as Real
        }
    }

    pub fn get_halogen_bond(&self, element: Element) -> Real {
        let z = element.atomic_number() as usize;
        if z < self.halogen_bond.len() {
            self.halogen_bond[z]
        } else {
            0.0
        }
    }
}

impl HamiltonianSpec for Ipea1Parameters {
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
        let z = element.atomic_number() as usize;
        if z < self.kcn.len() && shell < self.kcn[z].len() {
            let base_shift = self.kcn[z][shell] * cn as Real;
            (base_shift * (1.0 + self.enscale * en as Real)) as f64
        } else {
            0.0
        }
    }

    fn get_q1shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let z = element.atomic_number() as usize;
        if z < self.shpoly.len() && shell < self.shpoly[z].len() {
            (self.shpoly[z][shell] * q as Real) as f64
        } else {
            0.0
        }
    }

    fn get_q2shift(&self, q: f64, element: Element, shell: usize) -> f64 {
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
        } else if shell_i < 3 && shell_j < 3 {
            self.kshell[shell_i][shell_j] as f64
        } else if shell_i < 5 && shell_j < 5 {
            ((self.kdiag[shell_i] + self.kdiag[shell_j]) / 2.0) as f64
        } else {
            1.0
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

impl XtbParameters for Ipea1Parameters {
    fn method_name(&self) -> &'static str {
        "IPEA1-xTB"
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
    fn test_ipea1_defaults() {
        let params = Ipea1Parameters::default();
        assert!((params.s6 - 1.0).abs() < 1e-6);
        assert!((params.s8 - 2.4).abs() < 1e-6);
        assert!((params.a1 - 0.63).abs() < 1e-6);
        assert!((params.a2 - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_ipea1_hamiltonian_params() {
        let params = Ipea1Parameters::default();
        assert!((params.enscale - (-7.0e-3)).abs() < 1e-8);
        assert!((params.wexp - 2.0).abs() < 1e-8);
        assert!((params.kdiag[0] - 2.15).abs() < 1e-8);
        assert!((params.kdiag[1] - 2.30).abs() < 1e-8);
    }

    #[test]
    fn test_ipea1_kshell_values() {
        let params = Ipea1Parameters::default();
        assert!((params.get_kshell(0, 1) - 2.25).abs() < 1e-8);
        assert!((params.get_kshell(1, 0) - 2.25).abs() < 1e-8);
        assert!((params.get_kshell(0, 0) - 2.15).abs() < 1e-8);
        assert!((params.get_kshell(1, 1) - 2.30).abs() < 1e-8);
    }

    #[test]
    fn test_dispersion_type() {
        let params = Ipea1Parameters::default();
        assert_eq!(
            params.dispersion_type(),
            crate::xtb::param::DispersionType::D3
        );
    }

    #[test]
    fn test_hydrogen_selfenergy() {
        let params = Ipea1Parameters::default();
        let h = Element::H;
        let se_s = params.get_selfenergy(h, 0);
        let expected_ev = -10.707266;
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
        let params = Ipea1Parameters::default();
        let c = Element::C;
        let se_s = params.get_selfenergy(c, 0);
        let expected_s_ev = -13.352965;
        assert!(
            (se_s - expected_s_ev * EV_TO_AU).abs() < 1e-6,
            "C s-shell selfenergy mismatch"
        );
        let se_p = params.get_selfenergy(c, 1);
        let expected_p_ev = -9.391571;
        assert!(
            (se_p - expected_p_ev * EV_TO_AU).abs() < 1e-6,
            "C p-shell selfenergy mismatch"
        );
    }

    #[test]
    fn test_element_repulsion_params() {
        let params = Ipea1Parameters::default();
        let h = Element::H;
        let h_alpha = params.get_rep_alpha(h);
        let h_zeff = params.get_rep_zeff(h);
        assert!(
            (h_alpha - 2.133166).abs() < 1e-6,
            "H rep_alpha mismatch for IPEA1"
        );
        assert!(
            (h_zeff - 1.292559).abs() < 1e-6,
            "H rep_zeff mismatch for IPEA1"
        );
        let c = Element::C;
        let c_alpha = params.get_rep_alpha(c);
        let c_zeff = params.get_rep_zeff(c);
        assert!(
            (c_alpha - 1.206815).abs() < 1e-6,
            "C rep_alpha mismatch for IPEA1"
        );
        assert!(
            (c_zeff - 4.427268).abs() < 1e-6,
            "C rep_zeff mismatch for IPEA1"
        );
    }

    #[test]
    fn test_reference_occupations() {
        let params = Ipea1Parameters::default();
        let h = Element::H;
        assert!(
            (params.get_reference_occ(h, 0) - 1.0).abs() < 1e-8,
            "H s-occ should be 1"
        );
        assert!(
            (params.get_reference_occ(h, 1) - 0.0).abs() < 1e-8,
            "H p-occ should be 0"
        );
        let c = Element::C;
        assert!(
            (params.get_reference_occ(c, 0) - 2.0).abs() < 1e-8,
            "C s-occ should be 2"
        );
        assert!(
            (params.get_reference_occ(c, 1) - 2.0).abs() < 1e-8,
            "C p-occ should be 2"
        );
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
}
