// Geometry-only change of basis of the existing analytical SD/DD/SQ kernels.
// The 27 nonzero tensor products are evaluated on exact coordinate basis
// vectors. This is algebraic tensor assembly, not numerical differentiation,
// and never accepts live electronic moments. Explicit images are folded here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_multipole_response_coefficients<F>(
    structure: &Structure,
    reference_distances: &Array2<f64>,
    dipole_scale: &[f64],
    asymptote_sd: f64,
    asymptote_d2: f64,
    convention: GxtbPeriodicMultipoleDerivativeConvention,
    mut damping: F,
    mut emit: impl FnMut(usize, usize, usize, usize, [f64; 3], [f64; 2]) -> Result<()>,
) -> Result<()>
where F: FnMut(f64, f64) -> (f64, f64, f64, f64),
{
    let nat = structure.natoms;
    if reference_distances.dim() != (nat, nat) || dipole_scale.len() != nat
        || reference_distances.iter().chain(dipole_scale).any(|v| !v.is_finite())
    {
        return Err(Error::InvalidInput("invalid resident multipole response geometry".into()));
    }
    let geometry = Multipole::build_gxtb_periodic_geometry(structure, convention)?.ok_or_else(|| {
        Error::InvalidInput("resident multipole response requires periodic geometry".into())
    })?;
    let volume = structure.lattice.as_ref().ok_or_else(|| {
        Error::InvalidInput("resident multipole response requires a lattice".into())
    })?.vectors.determinant().abs();
    if !volume.is_finite() || volume <= EPS {
        return Err(Error::InvalidInput("resident multipole response has invalid volume".into()));
    }
    let basis = |index: usize, scale: f64| {
        let charge = f64::from(index == 0);
        let raw = std::array::from_fn::<_, 3, _>(|axis| f64::from(index == 1 + axis));
        let dipole = raw.map(|v| scale * v);
        let quadrupole = std::array::from_fn::<_, 6, _>(|component| f64::from(index == 4 + component));
        (charge, dipole, raw, quadrupole)
    };
    for iat in 0..nat {
        for jat in 0..=iat {
            let nimg = geometry.wsc.nimg[[iat, jat]];
            if nimg == 0 { continue; }
            for left in 0..10 {
                for right in 0..10 {
                    let coupled = (left == 0 && right != 0) || (right == 0 && left != 0)
                        || ((1..4).contains(&left) && (1..4).contains(&right));
                    if !coupled { continue; }
                    let (qi, mi, ri, ti) = basis(left, dipole_scale[iat]);
                    let (qj, mj, rj, tj) = basis(right, dipole_scale[jat]);
                    let mut gradient = [0.0; 3];
                    let mut scale = [0.0; 2];
                    for image in 0..nimg {
                        let tr = geometry.wsc.tridx[[image, iat, jat]];
                        let mut vec = std::array::from_fn::<_, 3, _>(|axis| geometry.wsc.trans[[axis, tr]]);
                        if iat != jat {
                            for axis in 0..3 {
                                vec[axis] += structure.positions[jat][axis] - structure.positions[iat][axis];
                            }
                        }
                        let (direct, _, endpoints) = get_damat_sdq_dir_gradient_3d_ranks_with_pair_damping(
                            vec, qi, qj, mi, mj, ri, rj, ti, tj, reference_distances[[iat, jat]],
                            geometry.alpha, &geometry.dtrans, asymptote_sd, asymptote_d2,
                            convention, &mut damping,
                        );
                        if iat != jat {
                            let (reciprocal, _) = get_damat_sdq_rec_gradient_3d_ranks(
                                vec, qi, qj, mi, mj, ti, tj, volume, geometry.alpha,
                                &geometry.rtrans, asymptote_sd, asymptote_d2, convention,
                            );
                            for rank in 0..3 {
                                for axis in 0..3 {
                                    gradient[axis] += (direct[rank][axis] + reciprocal[rank][axis]) / nimg as f64;
                                }
                            }
                        }
                        for rank in 0..3 {
                            scale[0] += endpoints[rank][0] / nimg as f64;
                            if iat != jat { scale[1] += endpoints[rank][1] / nimg as f64; }
                        }
                    }
                    emit(iat, jat, left, right, gradient, scale)?;
                }
            }
        }
        let self_scale = asymptote_d2 * (-4.0 / 3.0) * geometry.alpha.powi(3) / SQRT_PI * dipole_scale[iat];
        for axis in 0..3 {
            emit(iat, iat, 1 + axis, 1 + axis, [0.0; 3], [self_scale, 0.0])?;
        }
    }
    Ok(())
}
