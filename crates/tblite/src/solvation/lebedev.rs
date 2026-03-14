//! Lebedev quadrature grid for spherical integration
//!
//! This module provides Lebedev grids for numerical integration over the unit sphere.
//! These grids are optimal for integrating spherical harmonics up to a given angular momentum.
//!
//! Reference: V. I. Lebedev and D. N. Laikov, "A quadrature formula for the sphere
//! of the 131st algebraic order of accuracy," Dokl. Akad. Nauk SSSR, 1999.
//! Reference: tblite/src/tblite/mesh/lebedev.f90

use mctc::env::Real;
use ndarray::{Array1, Array2};

/// Available Lebedev-Laikov grid sizes (number of points for each grid order)
pub const GRID_SIZE: [usize; 32] = [
    6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194, 230, 266, 302, 350, 434, 590, 770, 974, 1202,
    1454, 1730, 2030, 2354, 2702, 3074, 3470, 3890, 4334, 4802, 5294, 5810,
];

/// Get grid size for a given grid order (1-based index)
pub fn grid_size(order: usize) -> usize {
    if order >= 1 && order <= GRID_SIZE.len() {
        GRID_SIZE[order - 1]
    } else {
        0
    }
}

/// Find the largest grid order that has <= n_points
/// Uses bisection to find the appropriate grid
pub fn list_bisection(n_points: usize) -> usize {
    if n_points == 0 {
        return 1;
    }
    let mut low = 0;
    let mut high = GRID_SIZE.len() - 1;

    // Find the largest index where GRID_SIZE[i] <= n_points
    while low < high {
        let mid = (low + high + 1) / 2;
        if GRID_SIZE[mid] <= n_points {
            low = mid;
        } else {
            high = mid - 1;
        }
    }

    // Return 1-based index
    low + 1
}

/// Lebedev grid for spherical integration
#[derive(Debug, Clone)]
pub struct LebedevGrid {
    /// Number of grid points
    pub npoints: usize,
    /// Grid points on unit sphere (npoints x 3)
    pub points: Array2<Real>,
    /// Quadrature weights (npoints)
    pub weights: Array1<Real>,
}

/// Lebedev grid order
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LebedevOrder {
    Order3 = 3,
    Order5 = 5,
    Order7 = 7,
    Order9 = 9,
    Order11 = 11,
    Order13 = 13,
    Order15 = 15,
    Order17 = 17,
    Order19 = 19,
    Order21 = 21,
    Order23 = 23,
    Order25 = 25,
    Order27 = 27,
    Order29 = 29,
    Order31 = 31,
    Order35 = 35,
    Order41 = 41,
    Order47 = 47,
    Order53 = 53,
    Order59 = 59,
    Order65 = 65,
    Order71 = 71,
    Order77 = 77,
    Order83 = 83,
    Order89 = 89,
    Order95 = 95,
    Order101 = 101,
    Order107 = 107,
    Order113 = 113,
    Order119 = 119,
    Order125 = 125,
    Order131 = 131,
}

impl LebedevOrder {
    /// Get number of points for this order
    pub fn npoints(self) -> usize {
        match self {
            LebedevOrder::Order3 => 6,
            LebedevOrder::Order5 => 14,
            LebedevOrder::Order7 => 26,
            LebedevOrder::Order9 => 38,
            LebedevOrder::Order11 => 50,
            LebedevOrder::Order13 => 74,
            LebedevOrder::Order15 => 86,
            LebedevOrder::Order17 => 110,
            LebedevOrder::Order19 => 146,
            LebedevOrder::Order21 => 170,
            LebedevOrder::Order23 => 194,
            LebedevOrder::Order25 => 230,
            LebedevOrder::Order27 => 266,
            LebedevOrder::Order29 => 302,
            LebedevOrder::Order31 => 350,
            LebedevOrder::Order35 => 434,
            LebedevOrder::Order41 => 590,
            LebedevOrder::Order47 => 770,
            LebedevOrder::Order53 => 974,
            LebedevOrder::Order59 => 1202,
            LebedevOrder::Order65 => 1454,
            LebedevOrder::Order71 => 1730,
            LebedevOrder::Order77 => 2030,
            LebedevOrder::Order83 => 2354,
            LebedevOrder::Order89 => 2702,
            LebedevOrder::Order95 => 3074,
            LebedevOrder::Order101 => 3470,
            LebedevOrder::Order107 => 3890,
            LebedevOrder::Order113 => 4334,
            LebedevOrder::Order119 => 4802,
            LebedevOrder::Order125 => 5294,
            LebedevOrder::Order131 => 5810,
        }
    }

    /// Get maximum angular momentum this grid can integrate exactly
    pub fn max_angular_momentum(self) -> usize {
        self as usize
    }

    /// Convert a 1-based tblite/Fortran Lebedev grid index into the translated Rust selector.
    pub fn from_grid_index(index: usize) -> Result<Self, String> {
        match index {
            1 => Ok(LebedevOrder::Order3),
            2 => Ok(LebedevOrder::Order5),
            3 => Ok(LebedevOrder::Order7),
            4 => Ok(LebedevOrder::Order9),
            5 => Ok(LebedevOrder::Order11),
            6 => Ok(LebedevOrder::Order13),
            7 => Ok(LebedevOrder::Order15),
            8 => Ok(LebedevOrder::Order17),
            9 => Ok(LebedevOrder::Order19),
            10 => Ok(LebedevOrder::Order21),
            11 => Ok(LebedevOrder::Order23),
            12 => Ok(LebedevOrder::Order25),
            13 => Ok(LebedevOrder::Order27),
            14 => Ok(LebedevOrder::Order29),
            15 => Ok(LebedevOrder::Order31),
            16 => Ok(LebedevOrder::Order35),
            17 => Ok(LebedevOrder::Order41),
            18 => Ok(LebedevOrder::Order47),
            19 => Ok(LebedevOrder::Order53),
            20 => Ok(LebedevOrder::Order59),
            21 => Ok(LebedevOrder::Order65),
            22 => Ok(LebedevOrder::Order71),
            23 => Ok(LebedevOrder::Order77),
            unsupported => Err(format!(
                "Lebedev grid index {unsupported} is not translated yet; explicit support currently stops at index 23"
            )),
        }
    }
}

/// Grid point with Cartesian coordinates
#[derive(Debug, Clone, Copy)]
pub struct GridPoint {
    pub x: Real,
    pub y: Real,
    pub z: Real,
}

impl GridPoint {
    pub fn from_array(arr: &[Real]) -> Self {
        Self {
            x: arr[0],
            y: arr[1],
            z: arr[2],
        }
    }
}

impl LebedevGrid {
    /// Create Lebedev grid of specified order
    pub fn new(order: LebedevOrder) -> Self {
        let npoints = order.npoints();
        let (points, weights) = Self::generate_grid_data(order);
        Self {
            npoints,
            points: Array2::from_shape_vec((npoints, 3), points).unwrap(),
            weights: Array1::from_vec(weights),
        }
    }

    /// Create Lebedev grid appropriate for given angular momentum
    pub fn for_angular_momentum(l: usize) -> Self {
        let order = match l {
            0..=3 => LebedevOrder::Order3,
            4..=5 => LebedevOrder::Order5,
            6..=7 => LebedevOrder::Order7,
            8..=9 => LebedevOrder::Order9,
            10..=11 => LebedevOrder::Order11,
            12..=13 => LebedevOrder::Order13,
            14..=15 => LebedevOrder::Order15,
            16..=17 => LebedevOrder::Order17,
            18..=19 => LebedevOrder::Order19,
            20..=21 => LebedevOrder::Order21,
            22..=23 => LebedevOrder::Order23,
            24..=25 => LebedevOrder::Order25,
            26..=27 => LebedevOrder::Order27,
            28..=29 => LebedevOrder::Order29,
            30..=31 => LebedevOrder::Order31,
            32..=35 => LebedevOrder::Order35,
            36..=41 => LebedevOrder::Order41,
            42..=47 => LebedevOrder::Order47,
            48..=53 => LebedevOrder::Order53,
            54..=59 => LebedevOrder::Order59,
            60..=65 => LebedevOrder::Order65,
            66..=71 => LebedevOrder::Order71,
            72..=77 => LebedevOrder::Order77,
            unsupported => panic!(
                "Lebedev angular momentum {unsupported} is not translated yet; explicit support currently stops at Order77"
            ),
        };
        Self::new(order)
    }

    /// Integrate a function over the sphere using this grid
    pub fn integrate<F>(&self, mut f: F) -> Real
    where
        F: FnMut(Real, Real, Real) -> Real,
    {
        let mut result = 0.0;
        for i in 0..self.npoints {
            let x = self.points[[i, 0]];
            let y = self.points[[i, 1]];
            let z = self.points[[i, 2]];
            result += f(x, y, z) * self.weights[i];
        }
        result
    }

    /// Get a single grid point and weight
    pub fn get_point(&self, idx: usize) -> ([Real; 3], Real) {
        let x = self.points[[idx, 0]];
        let y = self.points[[idx, 1]];
        let z = self.points[[idx, 2]];
        let weight = self.weights[idx];
        ([x, y, z], weight)
    }

    /// Generate 6 new points with Oh symmetry from (0,0,1)
    #[inline]
    fn gen_oh1(points: &mut Vec<Real>, weights: &mut Vec<Real>, num: &mut usize, v: Real) {
        let a = 1.0;
        points.extend_from_slice(&[a, 0.0, 0.0]);
        points.extend_from_slice(&[-a, 0.0, 0.0]);
        points.extend_from_slice(&[0.0, a, 0.0]);
        points.extend_from_slice(&[0.0, -a, 0.0]);
        points.extend_from_slice(&[0.0, 0.0, a]);
        points.extend_from_slice(&[0.0, 0.0, -a]);
        weights.extend_from_slice(&[v; 6]);
        *num += 6;
    }

    /// Generate 12 new points with Oh symmetry from (0,a,a), a=1/sqrt(2)
    #[inline]
    fn gen_oh2(points: &mut Vec<Real>, weights: &mut Vec<Real>, num: &mut usize, v: Real) {
        let a = (0.5 as Real).sqrt();
        points.extend_from_slice(&[0.0, a, a]);
        points.extend_from_slice(&[0.0, -a, a]);
        points.extend_from_slice(&[0.0, a, -a]);
        points.extend_from_slice(&[0.0, -a, -a]);
        points.extend_from_slice(&[a, 0.0, a]);
        points.extend_from_slice(&[-a, 0.0, a]);
        points.extend_from_slice(&[a, 0.0, -a]);
        points.extend_from_slice(&[-a, 0.0, -a]);
        points.extend_from_slice(&[a, a, 0.0]);
        points.extend_from_slice(&[-a, a, 0.0]);
        points.extend_from_slice(&[a, -a, 0.0]);
        points.extend_from_slice(&[-a, -a, 0.0]);
        weights.extend_from_slice(&[v; 12]);
        *num += 12;
    }

    /// Generate 8 new points with Oh symmetry from (a,a,a), a=1/sqrt(3)
    #[inline]
    fn gen_oh3(points: &mut Vec<Real>, weights: &mut Vec<Real>, num: &mut usize, v: Real) {
        let a = (1.0 / 3.0 as Real).sqrt();
        points.extend_from_slice(&[a, a, a]);
        points.extend_from_slice(&[-a, a, a]);
        points.extend_from_slice(&[a, -a, a]);
        points.extend_from_slice(&[-a, -a, a]);
        points.extend_from_slice(&[a, a, -a]);
        points.extend_from_slice(&[-a, a, -a]);
        points.extend_from_slice(&[a, -a, -a]);
        points.extend_from_slice(&[-a, -a, -a]);
        weights.extend_from_slice(&[v; 8]);
        *num += 8;
    }

    /// Generate 24 new points with Oh symmetry from (a,a,b), b=sqrt(1-2 a^2)
    #[inline]
    fn gen_oh4(points: &mut Vec<Real>, weights: &mut Vec<Real>, num: &mut usize, a: Real, v: Real) {
        let b = (1.0 - 2.0 * a * a).sqrt();
        points.extend_from_slice(&[a, a, b]);
        points.extend_from_slice(&[-a, a, b]);
        points.extend_from_slice(&[a, -a, b]);
        points.extend_from_slice(&[-a, -a, b]);
        points.extend_from_slice(&[a, a, -b]);
        points.extend_from_slice(&[-a, a, -b]);
        points.extend_from_slice(&[a, -a, -b]);
        points.extend_from_slice(&[-a, -a, -b]);
        points.extend_from_slice(&[a, b, a]);
        points.extend_from_slice(&[-a, b, a]);
        points.extend_from_slice(&[a, -b, a]);
        points.extend_from_slice(&[-a, -b, a]);
        points.extend_from_slice(&[a, b, -a]);
        points.extend_from_slice(&[-a, b, -a]);
        points.extend_from_slice(&[a, -b, -a]);
        points.extend_from_slice(&[-a, -b, -a]);
        points.extend_from_slice(&[b, a, a]);
        points.extend_from_slice(&[-b, a, a]);
        points.extend_from_slice(&[b, -a, a]);
        points.extend_from_slice(&[-b, -a, a]);
        points.extend_from_slice(&[b, a, -a]);
        points.extend_from_slice(&[-b, a, -a]);
        points.extend_from_slice(&[b, -a, -a]);
        points.extend_from_slice(&[-b, -a, -a]);
        weights.extend_from_slice(&[v; 24]);
        *num += 24;
    }

    /// Generate 24 new points with Oh symmetry from (a,b,0), b=sqrt(1-a^2)
    #[inline]
    fn gen_oh5(points: &mut Vec<Real>, weights: &mut Vec<Real>, num: &mut usize, a: Real, v: Real) {
        let b = (1.0 - a * a).sqrt();
        points.extend_from_slice(&[a, b, 0.0]);
        points.extend_from_slice(&[-a, b, 0.0]);
        points.extend_from_slice(&[a, -b, 0.0]);
        points.extend_from_slice(&[-a, -b, 0.0]);
        points.extend_from_slice(&[b, a, 0.0]);
        points.extend_from_slice(&[-b, a, 0.0]);
        points.extend_from_slice(&[b, -a, 0.0]);
        points.extend_from_slice(&[-b, -a, 0.0]);
        points.extend_from_slice(&[a, 0.0, b]);
        points.extend_from_slice(&[-a, 0.0, b]);
        points.extend_from_slice(&[a, 0.0, -b]);
        points.extend_from_slice(&[-a, 0.0, -b]);
        points.extend_from_slice(&[b, 0.0, a]);
        points.extend_from_slice(&[-b, 0.0, a]);
        points.extend_from_slice(&[b, 0.0, -a]);
        points.extend_from_slice(&[-b, 0.0, -a]);
        points.extend_from_slice(&[0.0, a, b]);
        points.extend_from_slice(&[0.0, -a, b]);
        points.extend_from_slice(&[0.0, a, -b]);
        points.extend_from_slice(&[0.0, -a, -b]);
        points.extend_from_slice(&[0.0, b, a]);
        points.extend_from_slice(&[0.0, -b, a]);
        points.extend_from_slice(&[0.0, b, -a]);
        points.extend_from_slice(&[0.0, -b, -a]);
        weights.extend_from_slice(&[v; 24]);
        *num += 24;
    }

    /// Generate 48 new points with Oh symmetry from (a,b,c), c=sqrt(1-a^2-b^2)
    #[inline]
    fn gen_oh6(
        points: &mut Vec<Real>,
        weights: &mut Vec<Real>,
        num: &mut usize,
        a: Real,
        b: Real,
        v: Real,
    ) {
        let c = (1.0 - a * a - b * b).sqrt();
        points.extend_from_slice(&[a, b, c]);
        points.extend_from_slice(&[-a, b, c]);
        points.extend_from_slice(&[a, -b, c]);
        points.extend_from_slice(&[-a, -b, c]);
        points.extend_from_slice(&[a, b, -c]);
        points.extend_from_slice(&[-a, b, -c]);
        points.extend_from_slice(&[a, -b, -c]);
        points.extend_from_slice(&[-a, -b, -c]);
        points.extend_from_slice(&[a, c, b]);
        points.extend_from_slice(&[-a, c, b]);
        points.extend_from_slice(&[a, -c, b]);
        points.extend_from_slice(&[-a, -c, b]);
        points.extend_from_slice(&[a, c, -b]);
        points.extend_from_slice(&[-a, c, -b]);
        points.extend_from_slice(&[a, -c, -b]);
        points.extend_from_slice(&[-a, -c, -b]);
        points.extend_from_slice(&[b, a, c]);
        points.extend_from_slice(&[-b, a, c]);
        points.extend_from_slice(&[b, -a, c]);
        points.extend_from_slice(&[-b, -a, c]);
        points.extend_from_slice(&[b, a, -c]);
        points.extend_from_slice(&[-b, a, -c]);
        points.extend_from_slice(&[b, -a, -c]);
        points.extend_from_slice(&[-b, -a, -c]);
        points.extend_from_slice(&[b, c, a]);
        points.extend_from_slice(&[-b, c, a]);
        points.extend_from_slice(&[b, -c, a]);
        points.extend_from_slice(&[-b, -c, a]);
        points.extend_from_slice(&[b, c, -a]);
        points.extend_from_slice(&[-b, c, -a]);
        points.extend_from_slice(&[b, -c, -a]);
        points.extend_from_slice(&[-b, -c, -a]);
        points.extend_from_slice(&[c, a, b]);
        points.extend_from_slice(&[-c, a, b]);
        points.extend_from_slice(&[c, -a, b]);
        points.extend_from_slice(&[-c, -a, b]);
        points.extend_from_slice(&[c, a, -b]);
        points.extend_from_slice(&[-c, a, -b]);
        points.extend_from_slice(&[c, -a, -b]);
        points.extend_from_slice(&[-c, -a, -b]);
        points.extend_from_slice(&[c, b, a]);
        points.extend_from_slice(&[-c, b, a]);
        points.extend_from_slice(&[c, -b, a]);
        points.extend_from_slice(&[-c, -b, a]);
        points.extend_from_slice(&[c, b, -a]);
        points.extend_from_slice(&[-c, b, -a]);
        points.extend_from_slice(&[c, -b, -a]);
        points.extend_from_slice(&[-c, -b, -a]);
        weights.extend_from_slice(&[v; 48]);
        *num += 48;
    }

    /// 6-point Lebedev grid (order 3)
    fn ld0006() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(6 * 3);
        let mut weights = Vec::with_capacity(6);
        let mut num = 1;
        let v = 0.1666666666666667;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        (points, weights)
    }

    /// 14-point Lebedev grid (order 5)
    fn ld0014() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(14 * 3);
        let mut weights = Vec::with_capacity(14);
        let mut num = 1;
        let v = 0.6666666666666667e-1;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.7500000000000000e-1;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        (points, weights)
    }

    /// 26-point Lebedev grid (order 7)
    fn ld0026() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(26 * 3);
        let mut weights = Vec::with_capacity(26);
        let mut num = 1;
        let v = 0.4761904761904762e-1;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.3809523809523810e-1;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = 0.3214285714285714e-1;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        (points, weights)
    }

    /// 38-point Lebedev grid (order 9)
    fn ld0038() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(38 * 3);
        let mut weights = Vec::with_capacity(38);
        let mut num = 1;
        let v = 0.9523809523809524e-2;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.3214285714285714e-1;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.4597008433809831;
        let v = 0.2857142857142857e-1;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        (points, weights)
    }

    /// 50-point Lebedev grid (order 11)
    fn ld0050() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(50 * 3);
        let mut weights = Vec::with_capacity(50);
        let mut num = 1;
        let v = 0.1269841269841270e-1;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.2257495590828924e-1;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = 0.2109375000000000e-1;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.3015113445777636;
        let v = 0.2017333553791887e-1;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        (points, weights)
    }

    /// 74-point Lebedev grid (order 13)
    fn ld0074() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(74 * 3);
        let mut weights = Vec::with_capacity(74);
        let mut num = 1;
        let v = 0.5130671797338464e-3;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.1660406956574204e-1;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = -0.2958603896103896e-1;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.4803844614152614;
        let v = 0.2657620708215946e-1;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3207726489807764;
        let v = 0.1652217099371571e-1;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        (points, weights)
    }

    /// 86-point Lebedev grid (order 15)
    fn ld0086() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(86 * 3);
        let mut weights = Vec::with_capacity(86);
        let mut num = 1;
        let v = 0.1154401154401154e-1;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.1194390908585628e-1;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.3696028464541502;
        let v = 0.1111055571060340e-1;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6943540066026664;
        let v = 0.1187650129453714e-1;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3742430390903412;
        let v = 0.1181230374690448e-1;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        (points, weights)
    }

    /// 110-point Lebedev grid (order 17)
    fn ld0110() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(110 * 3);
        let mut weights = Vec::with_capacity(110);
        let mut num = 1;
        let v = 0.3828270494937162e-2;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.9793737512487512e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.1851156353447362;
        let v = 0.8211737283191111e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6904210483822922;
        let v = 0.9942814891178103e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3956894730559419;
        let v = 0.9595471336070963e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4783690288121502;
        let v = 0.9694996361663028e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        (points, weights)
    }

    /// 146-point Lebedev grid (order 23)
    fn ld0146() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(146 * 3);
        let mut weights = Vec::with_capacity(146);
        let mut num = 1;
        let v = 0.5996313688621381e-3;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.7372999718620756e-2;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = 0.7210515360144488e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.6764410400114264;
        let v = 0.7116355493117555e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4174961227965453;
        let v = 0.6753829486314477e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1574676672039082;
        let v = 0.7574394159054034e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1403553811713183;
        let b = 0.4493328323269557;
        let v = 0.6991087353303262e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        (points, weights)
    }

    /// 170-point Lebedev grid (order 29)
    fn ld0170() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(170 * 3);
        let mut weights = Vec::with_capacity(170);
        let mut num = 1;
        let v = 0.5544842902037365e-2;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.6071332770670752e-2;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = 0.6383674773515093e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.2551252621114134;
        let v = 0.5183387587747790e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6743601460362766;
        let v = 0.6317929009813725e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4318910696719410;
        let v = 0.6201670006589077e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2613931360335988;
        let v = 0.5477143385137348e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4990453161796037;
        let b = 0.1446630744325115e0;
        let v = 0.5968383987681156e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        (points, weights)
    }

    /// 194-point Lebedev grid (order 35)
    fn ld0194() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(194 * 3);
        let mut weights = Vec::with_capacity(194);
        let mut num = 1;
        let v = 0.1782340447244611e-2;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.5716905949977102e-2;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = 0.5573383178848738e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.6712973442695226;
        let v = 0.5608704082587997e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2892465627575439;
        let v = 0.5158237711805383e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4446933178717437;
        let v = 0.5518771467273614e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1299335447650067e0;
        let v = 0.4106777028169394e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3457702197611283;
        let v = 0.5051846064614808e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1590417105383530e0;
        let b = 0.8360360154824589e0;
        let v = 0.5530248916233094e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        (points, weights)
    }

    /// 230-point Lebedev grid (order 41)
    fn ld0230() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(230 * 3);
        let mut weights = Vec::with_capacity(230);
        let mut num = 1;
        let v = -0.5522639919727325e-1;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.4450274607445226e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.4492044687397611;
        let v = 0.4496841067921404e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2520419490210201;
        let v = 0.5049153450478750e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6981906658447242;
        let v = 0.3976408018051883e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6587405243460960;
        let v = 0.4401400650381014e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4038544050097660e-1;
        let v = 0.1724544350544401e-1;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5823842309715585;
        let v = 0.4231083095357343e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3545877390518688;
        let v = 0.5198069864064399e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2272181808998187;
        let b = 0.4864661535886647;
        let v = 0.4695720972568883e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        (points, weights)
    }

    /// 266-point Lebedev grid (order 47)
    fn ld0266() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(266 * 3);
        let mut weights = Vec::with_capacity(266);
        let mut num = 1;
        let v = -0.1313769127326952e-2;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = -0.2522728704859336e-2;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = 0.4186853881700583e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.7039373391585475;
        let v = 0.5315167977810885e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1012526248572414e0;
        let v = 0.4047142377086219e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4647448726420539;
        let v = 0.4112482394406990e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3277420654971629;
        let v = 0.3595584899758782e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6620338663699974;
        let v = 0.4256131351428158e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.8506508083520399;
        let v = 0.4229582700647240e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3233484542692899;
        let b = 0.1153112011009701e0;
        let v = 0.4080914225780505e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2314790158712601;
        let b = 0.5244939240922365;
        let v = 0.4071467593830964e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        (points, weights)
    }

    /// 302-point Lebedev grid (order 53)
    fn ld0302() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(302 * 3);
        let mut weights = Vec::with_capacity(302);
        let mut num = 1;
        let v = 0.8545911725128148e-3;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.3599119285025571e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.3515640345570105;
        let v = 0.3449788424305883e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6566329410219612;
        let v = 0.3604822601419882e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4729054132581005;
        let v = 0.3576729661743367e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.9618308522614784e-1;
        let v = 0.2352101413689164e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2219645236294178;
        let v = 0.3108953122413675e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.7011766416089545;
        let v = 0.3650045807677255e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2644152887060663;
        let v = 0.2982344963171804e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5718955891878961;
        let v = 0.3600820932216460e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2510034751770465;
        let b = 0.8000727494073952;
        let v = 0.3571540554273387e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1233548532583327e0;
        let b = 0.4127724083168531;
        let v = 0.3392312205006170e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        (points, weights)
    }

    /// 350-point Lebedev grid (order 59)
    fn ld0350() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(350 * 3);
        let mut weights = Vec::with_capacity(350);
        let mut num = 1;
        let v = 0.3006796749453936e-2;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.3050627745650771e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.7068965463912316;
        let v = 0.1621104600288991e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4794682625712025;
        let v = 0.3005701484901752e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1927533154878019;
        let v = 0.2990992529653774e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6930357961327123;
        let v = 0.2982170644107595e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3608302115520091;
        let v = 0.2721564237310992e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6498486161496169;
        let v = 0.3033513795811141e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1932945013230339;
        let v = 0.3007949555218533e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3800494919899303;
        let v = 0.2881964603055307e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2899558825499574;
        let b = 0.7934537856582316;
        let v = 0.2958357626535696e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.9684121455103957e-1;
        let b = 0.8280801506686862;
        let v = 0.3036020026407088e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1833434647041659;
        let b = 0.9074658265305127;
        let v = 0.2832187403926303e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        (points, weights)
    }

    /// 434-point Lebedev grid (order 65)
    fn ld0434() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(434 * 3);
        let mut weights = Vec::with_capacity(434);
        let mut num = 1;
        let v = 0.5265897968224436e-3;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.2548219972002607e-2;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = 0.2512317418927307e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.6909346307509111;
        let v = 0.2530403801186355e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1774836054609158;
        let v = 0.2014279020918528e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4914342637784746;
        let v = 0.2501725168402936e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6456664707424256;
        let v = 0.2513267174597564e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2861289010307638;
        let v = 0.2302694782227416e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.7568084367178018e-1;
        let v = 0.1462495621594614e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3927259763368002;
        let v = 0.2445373437312980e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.8818132877794288;
        let v = 0.2417442375638981e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.9776428111182649;
        let v = 0.1910951282179532e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2054823696403044;
        let b = 0.8689460322872412;
        let v = 0.2416930044324775e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5905157048925271;
        let b = 0.7999278543857286;
        let v = 0.2512236854563495e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5550152361076807;
        let b = 0.7717462626915901;
        let v = 0.2496644054553086e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.9371809858553722;
        let b = 0.3344363145343455;
        let v = 0.2236607760437849e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        (points, weights)
    }

    /// 590-point Lebedev grid (order 71)
    fn ld0590() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(590 * 3);
        let mut weights = Vec::with_capacity(590);
        let mut num = 1;
        let v = 0.3095121295306187e-3;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.1852379698597489e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.7040954938227469;
        let v = 0.1871790639277744e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6807744066455243;
        let v = 0.1858812585438317e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6372546939258752;
        let v = 0.1852028828296213e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5044419707800358;
        let v = 0.1846715956151242e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4215761784010967;
        let v = 0.1818471778162769e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3317920736472123;
        let v = 0.1749564657281154e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2384736701421887;
        let v = 0.1617210647254411e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1459036449157763;
        let v = 0.1384737234851692e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6095034115507196e-1;
        let v = 0.9764331165051050e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6116843442009876;
        let v = 0.1857161196774078e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3964755348199858;
        let v = 0.1705153996395864e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1724782009907724;
        let v = 0.1300321685886048e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5610263808622060;
        let b = 0.3518280927733519;
        let v = 0.1842866472905286e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4742392842551980;
        let b = 0.2634716655937950;
        let v = 0.1802658934377451e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5984126497885380;
        let b = 0.1816640840360209;
        let v = 0.1849830560443660e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3791035407695563;
        let b = 0.1720795225656878;
        let v = 0.1713904507106709e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2778673190586244;
        let b = 0.8213021581932511e-1;
        let v = 0.1555213603396808e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5033564271075117;
        let b = 0.8999205842074875e-1;
        let v = 0.1802239128008525e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        (points, weights)
    }

    fn ld0770() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(770 * 3);
        let mut weights = Vec::with_capacity(770);
        let mut num = 0;

        let v = 0.2192942088181184e-3;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.1436433617319080e-2;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = 0.1421940344335877e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.5087204410502360e-1;
        let v = 0.6798123511050502e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1228198790178831;
        let v = 0.9913184235294912e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2026890814408786;
        let v = 0.1180207833238949e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2847745156464294;
        let v = 0.1296599602080921e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3656719078978026;
        let v = 0.1365871427428316e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4428264886713469;
        let v = 0.1402988604775325e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5140619627249735;
        let v = 0.1418645563595609e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6306401219166803;
        let v = 0.1421376741851662e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6716883332022612;
        let v = 0.1423996475490962e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6979792685336881;
        let v = 0.1431554042178567e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1446865674195309;
        let v = 0.9254401499865368e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3390263475411216;
        let v = 0.1250239995053509e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5335804651263506;
        let v = 0.1394365843329230e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6944024393349413e-1;
        let b = 0.2355187894242326;
        let v = 0.1127089094671749e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2269004109529460;
        let b = 0.4102182474045730;
        let v = 0.1345753760910670e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.8025574607775339e-1;
        let b = 0.6214302417481605;
        let v = 0.1424957283316783e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1467999527896572;
        let b = 0.3245284345717394;
        let v = 0.1261523341237750e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1571507769824727;
        let b = 0.5224482189696630;
        let v = 0.1392547106052696e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2365702993157246;
        let b = 0.6017546634089558;
        let v = 0.1418761677877656e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.7714815866765732e-1;
        let b = 0.4346575516141163;
        let v = 0.1338366684479554e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3062936666210730;
        let b = 0.4908826589037616;
        let v = 0.1393700862676131e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3822477379524787;
        let b = 0.5648768149099500;
        let v = 0.1415914757466932e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);

        debug_assert_eq!(num, 770);
        (points, weights)
    }

    /// 974-point Lebedev grid (order 53)
    fn ld0974() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(974 * 3);
        let mut weights = Vec::with_capacity(974);
        let mut num = 1;

        let v = 0.1438294190527431e-3;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.1125772288287004e-2;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.4292963545341347e-1;
        let v = 0.4948029341949241e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1051426854086404;
        let v = 0.7357990109125470e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1750024867623087;
        let v = 0.8889132771304384e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2477653379650257;
        let v = 0.9888347838921435e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3206567123955957;
        let v = 0.1053299681709471e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3916520749849983;
        let v = 0.1092778807014578e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4590825874187624;
        let v = 0.1114389394063227e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5214563888415861;
        let v = 0.1123724788051555e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6253170244654199;
        let v = 0.1125239325243814e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6637926744523170;
        let v = 0.1126153271815905e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6910410398498301;
        let v = 0.1130286931123841e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.7052907007457760;
        let v = 0.1134986534363955e-2;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1236686762657990;
        let v = 0.6823367927109931e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2940777114468387;
        let v = 0.9454158160447096e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4697753849207649;
        let v = 0.1074429975385679e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6334563241139567;
        let v = 0.1129300086569132e-2;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5974048614181342e-1;
        let b = 0.2029128752777523;
        let v = 0.8436884500901954e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1375760408473636;
        let b = 0.4602621942484054;
        let v = 0.1075255720448885e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3391016526336286;
        let b = 0.5030673999662036;
        let v = 0.1108577236864462e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1271675191439820;
        let b = 0.2817606422442134;
        let v = 0.9566475323783357e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2693120740413512;
        let b = 0.4331561291720157;
        let v = 0.1080663250717391e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1419786452601918;
        let b = 0.6256167358580814;
        let v = 0.1126797131196295e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6709284600738255e-1;
        let b = 0.3798395216859157;
        let v = 0.1022568715358061e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.7057738183256172e-1;
        let b = 0.5517505421423520;
        let v = 0.1108960267713108e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2783888477882155;
        let b = 0.6029619156159187;
        let v = 0.1122790653435766e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1979578938917407;
        let b = 0.3589606329589096;
        let v = 0.1032401847117460e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2087307061103274;
        let b = 0.5348666438135476;
        let v = 0.1107249382283854e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4055122137872836;
        let b = 0.5674997546074373;
        let v = 0.1121780048519972e-2;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);

        debug_assert_eq!(num - 1, 974);
        (points, weights)
    }

    /// 1202-point Lebedev grid (order 59)
    fn ld1202() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(1202 * 3);
        let mut weights = Vec::with_capacity(1202);
        let mut num = 1;

        let v = 0.1105189233267572e-3;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.9205232738090741e-3;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = 0.9133159786443561e-3;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.3712636449657089e-1;
        let v = 0.3690421898017899e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.9140060412262223e-1;
        let v = 0.5603990928680660e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1531077852469906;
        let v = 0.6865297629282609e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2180928891660612;
        let v = 0.7720338551145630e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2839874532200175;
        let v = 0.8301545958894795e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3491177600963764;
        let v = 0.8686692550179628e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4121431461444309;
        let v = 0.8927076285846890e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4718993627149127;
        let v = 0.9060820238568219e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5273145452842337;
        let v = 0.9119777254940867e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6209475332444019e+0;
        let v = 0.9128720138604181e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6569722711857291;
        let v = 0.9130714935691735e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6841788309070143;
        let v = 0.9152873784554116e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.7012604330123631;
        let v = 0.9187436274321654e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1072382215478166;
        let v = 0.5176977312965694e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2582068959496968;
        let v = 0.7331143682101417e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4172752955306717;
        let v = 0.8463232836379928e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5700366911792503;
        let v = 0.9031122694253992e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.9827986018263947;
        let b = 0.1771774022615325;
        let v = 0.6485778453163257e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.9624249230326228;
        let b = 0.2475716463426288;
        let v = 0.7435030910982369e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.9402007994128811;
        let b = 0.3354616289066489;
        let v = 0.7998527891839054e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.9320822040143202;
        let b = 0.3173615246611977;
        let v = 0.8101731497468018e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.9043674199393299;
        let b = 0.4090268427085357;
        let v = 0.8483389574594331e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.8912407560074747;
        let b = 0.3854291150669224;
        let v = 0.8556299257311812e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.8676435628462708;
        let b = 0.4932221184851285;
        let v = 0.8803208679738260e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.8581979986041619;
        let b = 0.4785320675922435;
        let v = 0.8811048182425720e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.8396753624049856;
        let b = 0.4507422593157064;
        let v = 0.8850282341265444e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.8165288564022188;
        let b = 0.5632123020762100;
        let v = 0.9021342299040653e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.8015469370783529;
        let b = 0.5434303569693900;
        let v = 0.9010091677105086e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.7773563069070351;
        let b = 0.5123518486419871;
        let v = 0.9022692938426915e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.7661621213900394;
        let b = 0.6394279634749102;
        let v = 0.9158016174693465e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.7553584143533510;
        let b = 0.6269805509024392;
        let v = 0.9131578003189435e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.7344305757559503;
        let b = 0.6031161693096310;
        let v = 0.9107813579482705e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.7043837184021765;
        let b = 0.5693702498468441;
        let v = 0.9105760258970126e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);

        debug_assert_eq!(num - 1, 1202);
        (points, weights)
    }

    /// 1454-point Lebedev grid (order 65)
    fn ld1454() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(1454 * 3);
        let mut weights = Vec::with_capacity(1454);
        let mut num = 1;

        let v = 0.7777160743261247e-4;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.7557646413004701e-3;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.3229290663413854e-1;
        let v = 0.2841633806090617e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.8036733271462222e-1;
        let v = 0.4374419127053555e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1354289960531653;
        let v = 0.5417174740872172e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1938963861114426;
        let v = 0.6148000891358593e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2537343715011275;
        let v = 0.6664394485800705e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3135251434752570;
        let v = 0.7025039356923220e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3721558339375338;
        let v = 0.7268511789249627e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4286809575195696;
        let v = 0.7422637534208629e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4822510128282994;
        let v = 0.7509545035841214e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5320679333566263;
        let v = 0.7548535057718401e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6172998195394274;
        let v = 0.7554088969774001e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6510679849127481;
        let v = 0.7553147174442808e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6777315251687360;
        let v = 0.7564767653292297e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6963109410648741;
        let v = 0.7587991808518730e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.7058935009831749;
        let v = 0.7608261832033027e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.9955546194091857;
        let v = 0.4021680447874916e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.9734115901794209;
        let v = 0.5804871793945964e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.9275693732388626;
        let v = 0.6792151955945159e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.8568022422795103;
        let v = 0.7336741211286294e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.7623495553719372;
        let v = 0.7581866300989608e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5707522908892223;
        let b = 0.4387028039889501;
        let v = 0.7538257859800743e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5196463388403083;
        let b = 0.3858908414762617;
        let v = 0.7483517247053123e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4646337531215351;
        let b = 0.3301937372343854;
        let v = 0.7371763661112059e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4063901697557691;
        let b = 0.2725423573563777;
        let v = 0.7183448895756934e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3456329466643087;
        let b = 0.2139510237495250;
        let v = 0.6895815529822191e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2831395121050332;
        let b = 0.1555922309786647;
        let v = 0.6480105801792886e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2197682022925330;
        let b = 0.9892878979686097e-1;
        let v = 0.5897558896594636e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1564696098650355;
        let b = 0.4598642910675510e-1;
        let v = 0.5095708849247346e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6027356673721295;
        let b = 0.3376625140173426;
        let v = 0.7536906428909755e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5496032320255096;
        let b = 0.2822301309727988;
        let v = 0.7472505965575118e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4921707755234567;
        let b = 0.2248632342592540;
        let v = 0.7343017132279698e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4309422998598483;
        let b = 0.1666224723456479;
        let v = 0.7130871582177445e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3664108182313672;
        let b = 0.1086964901822169;
        let v = 0.6817022032112776e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2990189057758436;
        let b = 0.5251989784120085e-1;
        let v = 0.6380941145604121e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6268724013144998;
        let b = 0.2297523657550023;
        let v = 0.7550381377920310e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5707324144834607;
        let b = 0.1723080607093800;
        let v = 0.7478646640144802e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5096360901960365;
        let b = 0.1140238465390513;
        let v = 0.7335918720601220e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4438729938312456;
        let b = 0.5611522095882537e-1;
        let v = 0.7110120527658118e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6419978471082389;
        let b = 0.1164174423140873;
        let v = 0.7571363978689501e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5817218061802611;
        let b = 0.5797589531445219e-1;
        let v = 0.7489908329079234e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);

        debug_assert_eq!(num - 1, 1454);
        (points, weights)
    }

    /// 1730-point Lebedev grid (order 71)
    fn ld1730() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(1730 * 3);
        let mut weights = Vec::with_capacity(1730);
        let mut num = 1;

        let v = 0.6309049437420976e-4;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.6398287705571748e-3;
        Self::gen_oh2(&mut points, &mut weights, &mut num, v);
        let v = 0.6357185073530720e-3;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.2860923126194662e-1;
        let v = 0.2221207162188168e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.7142556767711522e-1;
        let v = 0.3475784022286848e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1209199540995559;
        let v = 0.4350742443589804e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1738673106594379;
        let v = 0.4978569136522127e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2284645438467734;
        let v = 0.5435036221998053e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2834807671701512;
        let v = 0.5765913388219542e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3379680145467339;
        let v = 0.6001200359226003e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3911355454819537;
        let v = 0.6162178172717512e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4422860353001403;
        let v = 0.6265218152438485e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4907781568726057;
        let v = 0.6323987160974212e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5360006153211468;
        let v = 0.6350767851540569e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6142105973596603;
        let v = 0.6354362775297107e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6459300387977504;
        let v = 0.6352302462706235e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6718056125089225;
        let v = 0.6358117881417972e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6910888533186254;
        let v = 0.6373101590310117e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.7030467416823252;
        let v = 0.6390428961368665e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.8354951166354646e-1;
        let v = 0.3186913449946576e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2050143009099486;
        let v = 0.4678028558591711e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3370208290706637;
        let v = 0.5538829697598626e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4689051484233963;
        let v = 0.6044475907190476e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5939400424557334;
        let v = 0.6313575103509012e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1394983311832261;
        let b = 0.4097581162050343e-1;
        let v = 0.4078626431855630e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1967999180485014;
        let b = 0.8851987391293348e-1;
        let v = 0.4759933057812725e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2546183732548967;
        let b = 0.1397680182969819;
        let v = 0.5268151186413440e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3121281074713875;
        let b = 0.1929452542226526;
        let v = 0.5643048560507316e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3685981078502492;
        let b = 0.2467898337061562;
        let v = 0.5914501076613073e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4233760321547856;
        let b = 0.3003104124785409;
        let v = 0.6104561257874195e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4758671236059246;
        let b = 0.3526684328175033;
        let v = 0.6230252860707806e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5255178579796463;
        let b = 0.4031134861145713;
        let v = 0.6305618761760796e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5718025633734589;
        let b = 0.4509426448342351;
        let v = 0.6343092767597889e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2686927772723415;
        let b = 0.4711322502423248e-1;
        let v = 0.5176268945737826e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3306006819904809;
        let b = 0.9784487303942695e-1;
        let v = 0.5564840313313692e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3904906850594983;
        let b = 0.1505395810025273;
        let v = 0.5856426671038980e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4479957951904390;
        let b = 0.2039728156296050;
        let v = 0.6066386925777091e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5027076848919780;
        let b = 0.2571529941121107;
        let v = 0.6208824962234458e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5542087392260217;
        let b = 0.3092191375815670;
        let v = 0.6296314297822907e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6020850887375187;
        let b = 0.3593807506130276;
        let v = 0.6340423756791859e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4019851409179594;
        let b = 0.5063389934378671e-1;
        let v = 0.5829627677107342e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4635614567449800;
        let b = 0.1032422269160612;
        let v = 0.6048693376081110e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5215860931591575;
        let b = 0.1566322094006254;
        let v = 0.6202362317732461e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5758202499099271;
        let b = 0.2098082827491099;
        let v = 0.6299005328403779e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6259893683876795;
        let b = 0.2618824114553391;
        let v = 0.6347722390609353e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5313795124811891;
        let b = 0.5263245019338556e-1;
        let v = 0.6203778981238834e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5893317955931995;
        let b = 0.1061059730982005;
        let v = 0.6308414671239979e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6426246321215801;
        let b = 0.1594171564034221;
        let v = 0.6362706466959498e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6511904367376113;
        let b = 0.5354789536565540e-1;
        let v = 0.6375414170333233e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);

        debug_assert_eq!(num - 1, 1730);
        (points, weights)
    }

    fn ld2030() -> (Vec<Real>, Vec<Real>) {
        let mut points = Vec::with_capacity(2030 * 3);
        let mut weights = Vec::with_capacity(2030);
        let mut num = 1;

        let v = 0.4656031899197431e-4;
        Self::gen_oh1(&mut points, &mut weights, &mut num, v);
        let v = 0.5421549195295507e-3;
        Self::gen_oh3(&mut points, &mut weights, &mut num, v);
        let a = 0.2540835336814348e-1;
        let v = 0.1778522133346553e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6399322800504915e-1;
        let v = 0.2811325405682796e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1088269469804125;
        let v = 0.3548896312631459e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1570670798818287;
        let v = 0.4090310897173364e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2071163932282514;
        let v = 0.4493286134169965e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.2578914044450844;
        let v = 0.4793728447962723e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3085687558169623;
        let v = 0.5015415319164265e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3584719706267024;
        let v = 0.5175127372677937e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4070135594428709;
        let v = 0.5285522262081019e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4536618626222638;
        let v = 0.5356832703713962e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4979195686463577;
        let v = 0.5397914736175170e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5393075111126999;
        let v = 0.5416899441599930e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6115617676843916;
        let v = 0.5419308476889938e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6414308435160159;
        let v = 0.5416936902030596e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6664099412721607;
        let v = 0.5419544338703164e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6859161771214913;
        let v = 0.5428983656630975e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6993625593503890;
        let v = 0.5442286500098193e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.7062393387719380;
        let v = 0.5452250345057301e-3;
        Self::gen_oh4(&mut points, &mut weights, &mut num, a, v);
        let a = 0.7479028168349763e-1;
        let v = 0.2568002497728530e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1848951153969366;
        let v = 0.3827211700292145e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.3059529066581305;
        let v = 0.4579491561917824e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.4285556101021362;
        let v = 0.5042003969083574e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.5468758653496526;
        let v = 0.5312708889976025e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.6565821978343439;
        let v = 0.5438401790747117e-3;
        Self::gen_oh5(&mut points, &mut weights, &mut num, a, v);
        let a = 0.1253901572367117;
        let b = 0.3681917226439641e-1;
        let v = 0.3316041873197344e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.1775721510383941;
        let b = 0.7982487607213301e-1;
        let v = 0.3899113567153771e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2305693358216114;
        let b = 0.1264640966592335;
        let v = 0.4343343327201309e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2836502845992063;
        let b = 0.1751585683418957;
        let v = 0.4679415262318919e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3361794746232590;
        let b = 0.2247995907632670;
        let v = 0.4930847981631031e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3875979172264824;
        let b = 0.2745299257422246;
        let v = 0.5115031867540091e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4374019316999074;
        let b = 0.3236373482441118;
        let v = 0.5245217148457367e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4851275843340022;
        let b = 0.3714967859436741;
        let v = 0.5332041499895321e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5303391803806868;
        let b = 0.4175353646321745;
        let v = 0.5384583126021542e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5726197380596287;
        let b = 0.4612084406355461;
        let v = 0.5411067210798852e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.2431520732564863;
        let b = 0.4258040133043952e-1;
        let v = 0.4259797391468714e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3002096800895869;
        let b = 0.8869424306722721e-1;
        let v = 0.4604931368460021e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3558554457457432;
        let b = 0.1368811706510655;
        let v = 0.4871814878255202e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4097782537048887;
        let b = 0.1860739985015033;
        let v = 0.5072242910074885e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4616337666067458;
        let b = 0.2354235077395853;
        let v = 0.5217069845235350e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5110707008417874;
        let b = 0.2842074921347011;
        let v = 0.5315785966280310e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5577415286163795;
        let b = 0.3317784414984102;
        let v = 0.5376833708758905e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6013060431366950;
        let b = 0.3775299002040700;
        let v = 0.5408032092069521e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.3661596767261781;
        let b = 0.4599367887164592e-1;
        let v = 0.4842744917904866e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4237633153506581;
        let b = 0.9404893773654421e-1;
        let v = 0.5048926076188130e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4786328454658452;
        let b = 0.1431377109091971;
        let v = 0.5202607980478373e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5305702076789774;
        let b = 0.1924186388843570;
        let v = 0.5309932388325743e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5793436224231788;
        let b = 0.2411590944775190;
        let v = 0.5377419770895208e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6247069017094747;
        let b = 0.2886871491583605;
        let v = 0.5411696331677717e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.4874315552535204;
        let b = 0.4804978774953206e-1;
        let v = 0.5197996293282420e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5427337322059053;
        let b = 0.9716857199366665e-1;
        let v = 0.5311120836622945e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.5943493747246700;
        let b = 0.1465205839795055;
        let v = 0.5384309319956951e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6421314033564943;
        let b = 0.1953579449803574;
        let v = 0.5421859504051886e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6020628374713980;
        let b = 0.4916375015738108e-1;
        let v = 0.5390948355046314e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);
        let a = 0.6529222529856881;
        let b = 0.9861621540127005e-1;
        let v = 0.5433312705027845e-3;
        Self::gen_oh6(&mut points, &mut weights, &mut num, a, b, v);

        debug_assert_eq!(num - 1, 2030);
        (points, weights)
    }

    /// Generate grid points and weights
    fn generate_grid_data(order: LebedevOrder) -> (Vec<Real>, Vec<Real>) {
        let (points, mut weights) = match order {
            LebedevOrder::Order3 => Self::ld0006(),
            LebedevOrder::Order5 => Self::ld0014(),
            LebedevOrder::Order7 => Self::ld0026(),
            LebedevOrder::Order9 => Self::ld0038(),
            LebedevOrder::Order11 => Self::ld0050(),
            LebedevOrder::Order13 => Self::ld0074(),
            LebedevOrder::Order15 => Self::ld0086(),
            LebedevOrder::Order17 => Self::ld0110(),
            LebedevOrder::Order19 => Self::ld0146(),
            LebedevOrder::Order21 => Self::ld0170(),
            LebedevOrder::Order23 => Self::ld0194(),
            LebedevOrder::Order25 => Self::ld0230(),
            LebedevOrder::Order27 => Self::ld0266(),
            LebedevOrder::Order29 => Self::ld0302(),
            LebedevOrder::Order31 => Self::ld0350(),
            LebedevOrder::Order35 => Self::ld0434(),
            LebedevOrder::Order41 => Self::ld0590(),
            LebedevOrder::Order47 => Self::ld0770(),
            LebedevOrder::Order53 => Self::ld0974(),
            LebedevOrder::Order59 => Self::ld1202(),
            LebedevOrder::Order65 => Self::ld1454(),
            LebedevOrder::Order71 => Self::ld1730(),
            LebedevOrder::Order77 => Self::ld2030(),
            _ => panic!(
                "Lebedev grid {:?} is not translated yet; explicit support currently stops at Order77",
                order
            ),
        };

        // Scale weights by 4π (Fortran weights sum to 1, we need sum to 4π)
        let four_pi = 4.0 * std::f64::consts::PI;
        for w in &mut weights {
            *w *= four_pi;
        }

        (points, weights)
    }
}

/// Generate sphere surface points with Lebedev grid
pub fn generate_sphere_surface(
    center: &[Real; 3],
    radius: Real,
    order: LebedevOrder,
) -> (Array2<Real>, Array1<Real>) {
    let grid = LebedevGrid::new(order);
    let npoints = grid.npoints;

    let mut positions = Array2::zeros((npoints, 3));
    let mut weights = Array1::zeros(npoints);

    for i in 0..npoints {
        let gx = grid.points[[i, 0]];
        let gy = grid.points[[i, 1]];
        let gz = grid.points[[i, 2]];

        positions[[i, 0]] = center[0] + radius * gx;
        positions[[i, 1]] = center[1] + radius * gy;
        positions[[i, 2]] = center[2] + radius * gz;

        weights[i] = grid.weights[i] * radius * radius;
    }

    (positions, weights)
}

/// Get default Lebedev grid (order 5, 14 points)
pub fn default_grid() -> LebedevGrid {
    LebedevGrid::new(LebedevOrder::Order5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lebedev_grid_constant_integration() {
        // Integration of constant 1 over sphere = 4*pi
        let grid = LebedevGrid::new(LebedevOrder::Order3);
        let integral = grid.weights.sum();
        let expected = 4.0 * std::f64::consts::PI;
        assert!((integral - expected).abs() < 1e-6);
    }

    #[test]
    fn test_lebedev_grid_constant_integration_order14() {
        let grid = LebedevGrid::new(LebedevOrder::Order5);
        let integral = grid.weights.sum();
        let expected = 4.0 * std::f64::consts::PI;
        assert!((integral - expected).abs() < 1e-6);
    }

    #[test]
    fn test_lebedev_grid_constant_integration_order26() {
        let grid = LebedevGrid::new(LebedevOrder::Order7);
        let integral = grid.weights.sum();
        let expected = 4.0 * std::f64::consts::PI;
        assert!((integral - expected).abs() < 1e-6);
    }

    #[test]
    fn test_lebedev_grid_z2_integration() {
        // Integration of z^2 over sphere = 4*pi/3
        let grid = LebedevGrid::new(LebedevOrder::Order5);
        let mut integral = 0.0;
        for i in 0..grid.npoints {
            let z = grid.points[[i, 2]];
            integral += grid.weights[i] * z * z;
        }
        let expected = 4.0 * std::f64::consts::PI / 3.0;
        assert!((integral - expected).abs() < 1e-6);
    }

    #[test]
    fn test_lebedev_grid_symmetry() {
        let grid = LebedevGrid::new(LebedevOrder::Order5);
        // Check octahedral symmetry
        for i in 0..grid.npoints {
            let r = grid.points[[i, 0]].powi(2)
                + grid.points[[i, 1]].powi(2)
                + grid.points[[i, 2]].powi(2);
            assert!((r - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_generate_sphere_surface() {
        let center = [0.0, 0.0, 0.0];
        let radius = 2.0;
        let (positions, weights) = generate_sphere_surface(&center, radius, LebedevOrder::Order5);

        assert_eq!(positions.nrows(), 14);
        assert_eq!(weights.len(), 14);

        // Check all points are at correct distance
        for i in 0..14 {
            let dx = positions[[i, 0]] - center[0];
            let dy = positions[[i, 1]] - center[1];
            let dz = positions[[i, 2]] - center[2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            assert!((r - radius).abs() < 1e-6);
        }
    }

    #[test]
    fn test_grid_point_from_array() {
        let arr = vec![1.0, 2.0, 3.0];
        let point = GridPoint::from_array(&arr);
        assert_eq!(point.x, 1.0);
        assert_eq!(point.y, 2.0);
        assert_eq!(point.z, 3.0);
    }

    #[test]
    fn test_default_grid() {
        let grid = default_grid();
        assert_eq!(grid.npoints, 14);
    }

    #[test]
    fn test_grid_index_9_maps_to_order19() {
        let order = LebedevOrder::from_grid_index(9).unwrap();
        assert_eq!(order, LebedevOrder::Order19);
        assert_eq!(order.npoints(), 146);
        assert_eq!(order.max_angular_momentum(), 19);
    }

    #[test]
    fn test_grid_index_18_maps_to_order47() {
        let order = LebedevOrder::from_grid_index(18).unwrap();
        assert_eq!(order, LebedevOrder::Order47);
        assert_eq!(order.npoints(), 770);
    }

    #[test]
    fn test_grid_index_19_maps_to_order53() {
        let order = LebedevOrder::from_grid_index(19).unwrap();
        assert_eq!(order, LebedevOrder::Order53);
        assert_eq!(order.npoints(), 974);
        assert_eq!(order.max_angular_momentum(), 53);
    }

    #[test]
    fn test_grid_index_20_maps_to_order59() {
        let order = LebedevOrder::from_grid_index(20).unwrap();
        assert_eq!(order, LebedevOrder::Order59);
        assert_eq!(order.npoints(), 1202);
        assert_eq!(order.max_angular_momentum(), 59);
    }

    #[test]
    fn test_grid_index_21_maps_to_order65() {
        let order = LebedevOrder::from_grid_index(21).unwrap();
        assert_eq!(order, LebedevOrder::Order65);
        assert_eq!(order.npoints(), 1454);
        assert_eq!(order.max_angular_momentum(), 65);
    }

    #[test]
    fn test_grid_index_22_maps_to_order71() {
        let order = LebedevOrder::from_grid_index(22).unwrap();
        assert_eq!(order, LebedevOrder::Order71);
        assert_eq!(order.npoints(), 1730);
        assert_eq!(order.max_angular_momentum(), 71);
    }

    #[test]
    fn test_grid_index_23_maps_to_order77() {
        let order = LebedevOrder::from_grid_index(23).unwrap();
        assert_eq!(order, LebedevOrder::Order77);
        assert_eq!(order.npoints(), 2030);
        assert_eq!(order.max_angular_momentum(), 77);
    }

    #[test]
    fn test_order47_constant_integration() {
        let grid = LebedevGrid::new(LebedevOrder::Order47);
        let integral = grid.weights.sum();
        let expected = 4.0 * std::f64::consts::PI;
        assert!((integral - expected).abs() < 1e-6);
    }

    #[test]
    fn test_order53_constant_integration() {
        let grid = LebedevGrid::new(LebedevOrder::Order53);
        let integral = grid.weights.sum();
        let expected = 4.0 * std::f64::consts::PI;
        assert!((integral - expected).abs() < 1e-6);
    }

    #[test]
    fn test_order59_constant_integration() {
        let grid = LebedevGrid::new(LebedevOrder::Order59);
        let integral = grid.weights.sum();
        let expected = 4.0 * std::f64::consts::PI;
        assert!((integral - expected).abs() < 1e-6);
    }

    #[test]
    fn test_order65_constant_integration() {
        let grid = LebedevGrid::new(LebedevOrder::Order65);
        let integral = grid.weights.sum();
        let expected = 4.0 * std::f64::consts::PI;
        assert!((integral - expected).abs() < 1e-6);
    }

    #[test]
    fn test_order71_constant_integration() {
        let grid = LebedevGrid::new(LebedevOrder::Order71);
        let integral = grid.weights.sum();
        let expected = 4.0 * std::f64::consts::PI;
        assert!((integral - expected).abs() < 1e-6);
    }

    #[test]
    fn test_order77_constant_integration() {
        let grid = LebedevGrid::new(LebedevOrder::Order77);
        let integral = grid.weights.sum();
        let expected = 4.0 * std::f64::consts::PI;
        assert!((integral - expected).abs() < 1e-6);
    }

    #[test]
    fn test_for_angular_momentum_77_selects_order77() {
        let grid = LebedevGrid::for_angular_momentum(77);
        assert_eq!(grid.npoints, LebedevOrder::Order77.npoints());
    }

    #[test]
    fn test_all_grids_constant_integration() {
        // Test all implemented grids have correct constant integration
        let orders = [
            LebedevOrder::Order3,
            LebedevOrder::Order5,
            LebedevOrder::Order7,
            LebedevOrder::Order9,
            LebedevOrder::Order11,
            LebedevOrder::Order13,
            LebedevOrder::Order15,
            LebedevOrder::Order17,
            LebedevOrder::Order19,
            LebedevOrder::Order21,
            LebedevOrder::Order23,
            LebedevOrder::Order25,
            LebedevOrder::Order27,
            LebedevOrder::Order29,
            LebedevOrder::Order31,
            LebedevOrder::Order35,
            LebedevOrder::Order41,
            LebedevOrder::Order47,
            LebedevOrder::Order53,
            LebedevOrder::Order59,
            LebedevOrder::Order65,
            LebedevOrder::Order71,
            LebedevOrder::Order77,
        ];

        for &order in &orders {
            let grid = LebedevGrid::new(order);
            let integral = grid.weights.sum();
            let expected = 4.0 * std::f64::consts::PI;
            assert!(
                (integral - expected).abs() < 1e-10,
                "Order {:?} failed: integral = {}, expected = {}",
                order,
                integral,
                expected
            );
        }
    }

    #[test]
    fn test_all_grids_unit_sphere() {
        // Test all grid points lie on unit sphere
        let orders = [
            LebedevOrder::Order3,
            LebedevOrder::Order5,
            LebedevOrder::Order7,
            LebedevOrder::Order9,
            LebedevOrder::Order11,
            LebedevOrder::Order13,
            LebedevOrder::Order15,
            LebedevOrder::Order17,
            LebedevOrder::Order19,
            LebedevOrder::Order21,
            LebedevOrder::Order23,
            LebedevOrder::Order25,
            LebedevOrder::Order27,
            LebedevOrder::Order29,
            LebedevOrder::Order31,
            LebedevOrder::Order35,
            LebedevOrder::Order41,
            LebedevOrder::Order47,
            LebedevOrder::Order53,
            LebedevOrder::Order59,
            LebedevOrder::Order65,
            LebedevOrder::Order71,
            LebedevOrder::Order77,
        ];

        for &order in &orders {
            let grid = LebedevGrid::new(order);
            for i in 0..grid.npoints {
                let r = grid.points[[i, 0]].powi(2)
                    + grid.points[[i, 1]].powi(2)
                    + grid.points[[i, 2]].powi(2);
                assert!(
                    (r - 1.0).abs() < 1e-10,
                    "Order {:?} point {} not on unit sphere: r = {}",
                    order,
                    i,
                    r
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "not translated yet")]
    fn test_untranslated_higher_order_grid_errors_explicitly() {
        let _ = LebedevGrid::new(LebedevOrder::Order83);
    }

    #[test]
    #[should_panic(expected = "not translated yet")]
    fn test_untranslated_higher_angular_momentum_errors_explicitly() {
        let _ = LebedevGrid::for_angular_momentum(78);
    }
}
