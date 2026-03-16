use crate::Real;

use super::dlaruv::dlaruv;

const ONE: Real = 1.0;
const TWO: Real = 2.0;
const LV: usize = 128;
const TWOPI: Real = 6.283_185_307_179_586_477;

pub(crate) fn dlarnv(idist: i32, iseed: &mut [i32; 4], n: usize, x: &mut [Real]) {
    let mut u = [0.0; LV];
    let mut iv = 0usize;
    while iv < n {
        let il = (LV / 2).min(n - iv);
        let il2 = if idist == 3 { 2 * il } else { il };
        dlaruv(iseed, il2, &mut u);

        if idist == 1 {
            for i in 0..il {
                x[iv + i] = u[i];
            }
        } else if idist == 2 {
            for i in 0..il {
                x[iv + i] = TWO * u[i] - ONE;
            }
        } else if idist == 3 {
            for i in 0..il {
                x[iv + i] = (-TWO * u[2 * i].ln()).sqrt() * (TWOPI * u[2 * i + 1]).cos();
            }
        }
        iv += LV / 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlarnv_distribution_modes_match_reference() {
        let mut seed_1 = [1, 2, 3, 5];
        let mut x_1 = [0.0; 6];
        dlarnv(1, &mut seed_1, x_1.len(), &mut x_1);
        let expected_1 = [
            6.866396027342354103e-01,
            9.104670537402519415e-01,
            7.793340567695885568e-01,
            8.214561095137078439e-01,
            8.438042372585847772e-01,
            5.822498294772238125e-01,
        ];
        for i in 0..x_1.len() {
            assert!((x_1[i] - expected_1[i]).abs() < 1e-15);
        }
        assert_eq!(seed_1, [2384, 3667, 635, 1229]);

        let mut seed_2 = [1, 2, 3, 5];
        let mut x_2 = [0.0; 6];
        dlarnv(2, &mut seed_2, x_2.len(), &mut x_2);
        let expected_2 = [
            3.732792054684708205e-01,
            8.209341074805038829e-01,
            5.586681135391771136e-01,
            6.429122190274156878e-01,
            6.876084745171695545e-01,
            1.644996589544476251e-01,
        ];
        for i in 0..x_2.len() {
            assert!((x_2[i] - expected_2[i]).abs() < 1e-15);
        }
        assert_eq!(seed_2, [2384, 3667, 635, 1229]);

        let mut seed_3 = [1, 2, 3, 5];
        let mut x_3 = [0.0; 6];
        dlarnv(3, &mut seed_3, x_3.len(), &mut x_3);
        let expected_3 = [
            7.334912034072288423e-01,
            3.064919091102645821e-01,
            -5.067019032374725507e-01,
            3.570638739337231304e-02,
            -5.218335724334765419e-02,
            -9.103291683148638791e-01,
        ];
        for i in 0..x_3.len() {
            assert!((x_3[i] - expected_3[i]).abs() < 1e-15);
        }
        assert_eq!(seed_3, [1616, 76, 1225, 2261]);
    }

    #[test]
    fn test_dlarnv_invalid_idist_keeps_output_and_updates_seed() {
        let mut iseed = [1, 2, 3, 5];
        let mut x = [7.0; 6];
        dlarnv(0, &mut iseed, x.len(), &mut x);
        assert_eq!(x, [7.0; 6]);
        assert_eq!(iseed, [2384, 3667, 635, 1229]);
    }
}
