use ndarray::{Array1, Array2, Array4};

/// SCF potential container
#[derive(Debug, Default)]
pub struct Potential {
    /// Shell potentials per spin [nspin, nsh]
    pub vsh: Vec<Array1<f64>>,
    /// Atomic potentials per spin [nspin, nat]
    pub vat: Vec<Array1<f64>>,
    /// Derivative of shell potentials w.r. to atomic positions [nspin, 3, nat, nsh]
    pub dvshdr: Vec<Array4<f64>>,
    /// Derivative of shell potentials w.r. to cell vectors [nspin, 3, nat, nsh]
    pub dvshdL: Vec<Array4<f64>>,
    /// Derivative of atomic potentials w.r. to atomic positions [nspin, 3, nat, nat]
    pub dvatdr: Vec<Array4<f64>>,
    /// Derivative of atomic potentials w.r. to cell vectors [nspin, 3, nat, nat]
    pub dvatdL: Vec<Array4<f64>>,
}

impl Potential {
    /// Create new empty potential
    pub fn new(nspin: usize, nsh: usize, nat: usize) -> Self {
        let vsh = vec![Array1::zeros(nsh); nspin];
        let vat = vec![Array1::zeros(nat); nspin];
        let dvshdr = vec![Array4::zeros((3, nat, nsh)); nspin];
        let dvshdL = vec![Array4::zeros((3, nat, nsh)); nspin];
        let dvatdr = vec![Array4::zeros((3, nat, nat)); nspin];
        let dvatdL = vec![Array4::zeros((3, nat, nat)); nspin];

        Self {
            vsh,
            vat,
            dvshdr,
            dvshdL,
            dvatdr,
            dvatdL,
        }
    }
}
