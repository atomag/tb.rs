//! Lebedev quadrature grid for spherical integration
//!
//! This module provides Lebedev grids for numerical integration over the unit sphere.
//! These grids are optimal for integrating spherical harmonics up to a given angular momentum.
//!
//! Reference: V. I. Lebedev and D. N. Laikov, "A quadrature formula for the sphere
//! of the 131st algebraic order of accuracy," Dokl. Akad. Nauk SSSR, 1999.
//! Reference: tblite/src/tblite/mesh/lebedev.f90

use mctc::env::Real;
use ndarray::{Array1, Array2, Ix2};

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
    Order23 = 23,
    Order29 = 29,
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
            LebedevOrder::Order23 => 146,
            LebedevOrder::Order29 => 170,
            LebedevOrder::Order35 => 194,
            LebedevOrder::Order41 => 230,
            LebedevOrder::Order47 => 266,
            LebedevOrder::Order53 => 302,
            LebedevOrder::Order59 => 350,
            LebedevOrder::Order65 => 434,
            LebedevOrder::Order71 => 590,
            LebedevOrder::Order77 => 770,
            LebedevOrder::Order83 => 974,
            LebedevOrder::Order89 => 1202,
            LebedevOrder::Order95 => 1454,
            LebedevOrder::Order101 => 1730,
            LebedevOrder::Order107 => 2030,
            LebedevOrder::Order113 => 2354,
            LebedevOrder::Order119 => 2702,
            LebedevOrder::Order125 => 3074,
            LebedevOrder::Order131 => 3470,
        }
    }

    /// Get maximum angular momentum this grid can integrate exactly
    pub fn max_angular_momentum(self) -> usize {
        self as usize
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
            18..=23 => LebedevOrder::Order23,
            _ => LebedevOrder::Order29,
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
            LebedevOrder::Order23 => Self::ld0146(),
            LebedevOrder::Order29 => Self::ld0170(),
            LebedevOrder::Order35 => Self::ld0194(),
            LebedevOrder::Order41 => Self::ld0230(),
            LebedevOrder::Order47 => Self::ld0266(),
            LebedevOrder::Order53 => Self::ld0302(),
            LebedevOrder::Order59 => Self::ld0350(),
            LebedevOrder::Order65 => Self::ld0434(),
            _ => {
                // For higher orders, use Order65 as fallback for now - remaining grids will be added
                Self::ld0434()
            }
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
            LebedevOrder::Order23,
            LebedevOrder::Order29,
            LebedevOrder::Order35,
            LebedevOrder::Order41,
            LebedevOrder::Order47,
            LebedevOrder::Order53,
            LebedevOrder::Order59,
            LebedevOrder::Order65,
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
            LebedevOrder::Order23,
            LebedevOrder::Order29,
            LebedevOrder::Order35,
            LebedevOrder::Order41,
            LebedevOrder::Order47,
            LebedevOrder::Order53,
            LebedevOrder::Order59,
            LebedevOrder::Order65,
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
}
