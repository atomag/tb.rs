use dispersion::d4::{charges::Eeq2019State, Element, Point3, Structure};
use std::time::Instant;
#[test]
fn projected_f64_cg_is_explicit_and_matches_lu_reference() {
    let species = [
        Element::Carbon,
        Element::Oxygen,
        Element::Nitrogen,
        Element::Hydrogen,
    ];
    for n in [3, 65, 256] {
        let mut s = Structure::new(
            (0..n).map(|i| species[i % 4]).collect(),
            (0..n)
                .map(|i| {
                    Point3::new(
                        3.1 * (i % 8) as f64,
                        3.3 * ((i / 8) % 8) as f64,
                        3.7 * (i / 64) as f64,
                    )
                })
                .collect(),
        )
        .unwrap();
        s.total_charge = 0.2;
        let start = Instant::now();
        let lu = Eeq2019State::new(&s, s.total_charge).unwrap();
        let lu_us = start.elapsed().as_secs_f64() * 1e6;
        let start = Instant::now();
        let cg = Eeq2019State::new_projected(&s, s.total_charge).unwrap();
        let cg_us = start.elapsed().as_secs_f64() * 1e6;
        let start=Instant::now();
        let ch=Eeq2019State::new_cholesky(&s,s.total_charge).unwrap();
        let ch_us=start.elapsed().as_secs_f64()*1e6;
        let ch_err=lu.charges().iter().zip(ch.charges()).map(|(a,b)|(a-b).abs()).fold(0.0_f64,f64::max);
        let diff = lu
            .charges()
            .iter()
            .zip(cg.charges())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let potential = (0..n)
            .map(|i| 0.004 * ((i % 7) as f64 - 3.0))
            .collect::<Vec<_>>();
        let ga = lu.contract_response(&potential).unwrap();
        let gb = cg.contract_response(&potential).unwrap();
        let gc = ch.contract_response(&potential).unwrap();
        let mut grad = 0.0_f64;
        for i in 0..n {
            for a in 0..3 {
                grad = grad.max((ga.gradient[i][a] - gb.gradient[i][a]).abs());
                grad=grad.max((ga.gradient[i][a]-gc.gradient[i][a]).abs());
            }
        }
        eprintln!("EEQ_PROJECTED n={n} LU_us={lu_us:.3} CG_us={cg_us:.3} CH_us={ch_us:.3} charge_error={diff:e} ch_error={ch_err:e} grad_error={grad:e}");
        assert!(diff < 1e-7 && ch_err<1e-9 && grad < 1e-8);
    }
}
