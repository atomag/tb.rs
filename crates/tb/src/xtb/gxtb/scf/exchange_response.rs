use super::*;

pub(crate) fn add_exchange_response(
    contribution: &mut dyn DenseFockContribution,
    base: DenseFockInput<'_>,
    tangent: DenseFockInput<'_>,
    fock: &mut [Array2<Real>],
) -> Result<()> {
    if tangent.nspin != base.nspin
        || base.density.len() < base.nspin
        || tangent.density.len() < base.nspin
        || fock.len() != base.nspin
    {
        return Err(Error::InvalidInput(
            "g-xTB exchange tangent requires matching spin channels".into(),
        ));
    }
    let owner = contribution.as_any_mut();
    if owner.is::<MullikenFock>() || owner.is::<gxtb::exchange::onsite::OnsiteFock>() {
        return contribution.add_fock(tangent, fock);
    }
    if let Some(kfock) = owner.downcast_ref::<GxtbKfockDenseFock>() {
        if kfock.onecenter_source() != GxtbKfockOnecenterSource::DualDensityChargeWindow {
            return add_kfock_response(kfock, base, tangent, fock, false);
        }
    }
    if let Some(exchange) = owner.downcast_ref::<Fock>() {
        if exchange.term_weights.combined_exchange == 0.0 && exchange.local_response.is_none() {
            return exchange.clone().add_fock(tangent, fock);
        }
        if exchange.supports_quadratic_density_response() {
            let kfock = exchange.kfock().ok_or_else(|| {
                Error::InvalidInput("g-xTB dense response needs KFOCK state".into())
            })?;
            return add_kfock_response(kfock, base, tangent, fock, true);
        }
    }
    Err(Error::UnsupportedProperty(
        "g-xTB TRAH requires analytical response for the selected exchange model".into(),
    ))
}

fn add_kfock_response(
    owner: &GxtbKfockDenseFock,
    base: DenseFockInput<'_>,
    tangent: DenseFockInput<'_>,
    fock: &mut [Array2<Real>],
    lower_shell_response: bool,
) -> Result<()> {
    let mut exchange = owner.clone();
    exchange.refresh_live_shell_charge_source_from_input(base, true)?;
    exchange.validate_input(base, Some(fock.len()))?;
    let basis = base.basis;
    let overlap = base.overlap.view();
    let charge_exchange = if exchange.onecenter_source() == GxtbKfockOnecenterSource::LiveShellCharges {
        let dq = tangent.charge_shell_charges.ok_or_else(|| {
            Error::InvalidInput("g-xTB dense response needs a shell-charge change".into())
        })?;
        if dq.iter().any(|&v| v != 0.0) {
            Some(kfock_charge_tangent(&exchange, basis, dq)?)
        } else {
            None
        }
    } else {
        None
    };
    let spin_scale = gxtb_get_kfock_spin_scale(base.nspin)?;
    let mut shell_tangent = Array1::zeros(basis.nsh);
    for ((density, change), out) in base.density.iter().zip(tangent.density).zip(fock.iter_mut()) {
        let p = density.view();
        let dp = change.view();
        exchange.exact_blocks_for_density(p, overlap)?;
        let blocks = exchange.exact_blocks_for_density(dp, overlap)?;
        // At fixed shell charges the released AO cache is linear in density.
        let (action, _) = exchange.production_cache_and_scalar_response_with_nspin_and_exact_blocks(
            base.structure, basis, overlap, dp, base.nspin, Some(&blocks),
        )?;
        *out += &action;
        if let Some(charge_exchange) = &charge_exchange {
            let (action, _) = charge_exchange
                .production_cache_and_scalar_response_with_nspin_and_exact_blocks(
                    base.structure, basis, overlap, p, base.nspin, Some(&blocks),
                )?;
            *out += &action;
        }
        if lower_shell_response {
            let fields = exchange.live_cache_fields.as_ref().ok_or_else(|| {
                Error::InvalidInput("g-xTB scalar response needs live KFOCK fields".into())
            })?;
            add_kfock_shell_tangent(
                basis, overlap, p, dp, fields, spin_scale, &blocks, &mut shell_tangent,
            )?;
        }
    }
    if lower_shell_response {
        for out in fock {
            for ((mu, nu), value) in out.indexed_iter_mut() {
                *value -= 0.5 * overlap[[mu, nu]]
                    * (shell_tangent[basis.ao2sh[mu]] + shell_tangent[basis.ao2sh[nu]]);
            }
        }
    }
    Ok(())
}

fn kfock_charge_tangent(
    base: &GxtbKfockDenseFock,
    basis: &BasisSet,
    dq: ArrayView1<'_, Real>,
) -> Result<GxtbKfockDenseFock> {
    let mut tangent = base.clone();
    let fields = tangent.live_cache_fields.as_mut().ok_or_else(|| {
        Error::InvalidInput("g-xTB charge tangent needs live KFOCK fields".into())
    })?;
    let cache = prepare_gxtb_kfock_live_cache_directional_derivatives(basis, fields, dq)?;
    // The AO cache is linear in these fields and in the fixed shell-pair coefficients.
    // Supply their tangents to the same contraction with the base density.
    fields.charge_scaled_lambda = cache.lambda_cache;
    tangent.onecenter_shell_tensor.assign(&fields.charge_scaled_lambda);
    tangent.live_rotational_shell_scales = Some(cache.rotational_shell_scales);
    let table = tangent.parameter_table.as_mut().ok_or_else(|| {
        Error::InvalidInput("g-xTB charge tangent needs the prepared KFOCK parameter table".into())
    })?;
    table.density_overlap_product.fill(0.0);
    table.half_overlap_density_overlap_product.fill(0.0);
    table.density.fill(0.0);
    let local = tangent.local_correction_scales.as_mut().ok_or_else(|| {
        Error::InvalidInput("g-xTB charge tangent needs the prepared KFOCK geometry scales".into())
    })?;
    local.atom_bond_order_damping_matrix.fill(0.0);
    local.onsite_fock_exchange_tensor.fill(0.0);
    local.onsite_rotational_invariance_tensor.fill(0.0);
    Ok(tangent)
}

/// Differentiate the quadratic scalar handoff from SI Eqs. 155–159.
/// The coefficient tables are independent of the shell charges.
#[allow(clippy::too_many_arguments)]
fn add_kfock_shell_tangent(
    basis: &BasisSet,
    s: ArrayView2<'_, Real>,
    p: ArrayView2<'_, Real>,
    dp: ArrayView2<'_, Real>,
    fields: &GxtbOnsiteExchangeCache,
    spin_scale: Real,
    blocks: &GxtbExactAoBlocks,
    response: &mut Array1<Real>,
) -> Result<()> {
    let a = blocks.product(s, p)?;
    let da = blocks.product(s, dp)?;
    let b = blocks.product(a.view(), s)?;
    let db = blocks.product(da.view(), s)?;
    let aos = |sh| basis.iao_sh[sh]..basis.iao_sh[sh] + basis.nao_sh[sh];
    let trace = |matrix: ArrayView2<'_, Real>, sh| aos(sh).map(|mu| matrix[[mu, mu]]).sum::<Real>();
    let trace_product_change = |m: ArrayView2<'_, Real>, dm: ArrayView2<'_, Real>, sh1,
                                n: ArrayView2<'_, Real>, dn: ArrayView2<'_, Real>, sh2| {
        trace(dm, sh1) * trace(n, sh2) + trace(m, sh1) * trace(dn, sh2)
    };
    for (atom, &start) in basis.ish_at.iter().enumerate() {
        let shells = start..start + basis.nsh_at[atom];
        for t in shells.clone() {
            for u in shells.clone() {
                let mut square_change = 0.0;
                let mut density_change = 0.0;
                for mu in aos(t) {
                    for nu in aos(u) {
                        square_change += 2.0 * a[[mu, nu]] * da[[mu, nu]];
                        density_change += dp[[mu, nu]] * b[[mu, nu]] + p[[mu, nu]] * db[[mu, nu]];
                    }
                }
                let trace_change = trace_product_change(p, dp, t, b.view(), db.view(), u)
                    + trace_product_change(b.view(), db.view(), t, p, dp, u);
                let aa_change = trace_product_change(a.view(), da.view(), t, a.view(), da.view(), u);
                let coefficient = -spin_scale
                    * (0.125 * (square_change + aa_change + density_change) + 0.0625 * trace_change);
                for sh in shells.clone() {
                    response[sh] += coefficient * fields.lambda_charge_derivative[[t - start, u - start, sh]];
                }
            }
            let mut rotational = 0.0;
            for mu in aos(t) {
                for nu in aos(t) {
                    rotational += a[[mu, nu]] * da[[nu, mu]]
                        + 0.5 * (dp[[mu, nu]] * b[[mu, nu]] + p[[mu, nu]] * db[[mu, nu]]);
                }
            }
            for sh in shells.clone() {
                response[sh] += spin_scale * rotational * fields.rotational_same_shell_charge_derivative[[t - start, sh]];
            }
        }
    }
    Ok(())
}
