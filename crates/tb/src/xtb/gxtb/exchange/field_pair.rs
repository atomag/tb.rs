use super::super::super::kernel::handoff::kfock_shell_potential_tangent;
use super::*;

/// P, SP and SPS/2 enter the same local exchange contractions for any density direction.
type Products<'a> = [ArrayView2<'a, Real>; 3];

impl NuclearExchange {
    /// Differentiate A:J[B] at fixed field densities A and B. Return its density,
    /// overlap and explicit Cartesian derivatives for the six symmetric pairs.
    pub(crate) fn field_pair_weights<const N: usize>(
        &self,
        owner: &Fock,
        input: DenseFockInput<'_>,
        directions: [&[Array2<Real>; N]; 3],
        charges: [ArrayView1<'_, Real>; 3],
    ) -> Result<[([Array2<Real>; N], Array2<Real>, Array1<Real>); 6]> {
        let basis = input.basis;
        let kfock = owner.kfock().expect("prepared combined exchange");
        let fields = kfock
            .live_cache_fields
            .as_ref()
            .expect("prepared exchange fields");
        let spin_scale = gxtb_get_kfock_spin_scale(N)?;
        let scale = -4.0 * self.adjoint_scale / spin_scale;
        let mut induced = Vec::with_capacity(3);
        for charge in charges {
            induced.push(prepare_gxtb_kfock_live_cache_directional_derivatives(
                basis,
                fields,
                charge.view(),
            )?);
        }
        let zero = Array2::zeros(input.overlap.dim());
        let mut output = std::array::from_fn(|_| {
            (
                std::array::from_fn(|_| zero.clone()),
                zero.clone(),
                Array1::zeros(3 * input.structure.natoms),
            )
        });
        // At fixed geometry E is bilinear in the density products and affine in
        // the shell charge. Each mixed term differentiates one of these three factors.
        for s in 0..N {
            let ground = &self.density[s];
            let reference = [
                input.density[s].view(),
                ground.overlap_density(),
                ground.half_sps.view(),
            ];
            let mut products = Vec::with_capacity(3);
            let mut blocks = Vec::with_capacity(3);
            let mut onsite = Vec::with_capacity(3);
            for dir in directions {
                let p = dir[s].view();
                let block = kfock.exact_response_blocks(p, input.overlap.view())?;
                if !block.can_reuse_symmetric_reverse_product(p, input.overlap.view())? {
                    return Err(Error::InvalidInput("exchange tangent requires symmetric density and overlap".into()));
                }
                let sp = block.product(input.overlap.view(), p)?;
                let half = block.symmetric_product(sp.view(), input.overlap.view())? * 0.5;
                onsite.push(gxtb_kfock_onsite_fx_input_vectors(
                    p,
                    1,
                    sp.t(),
                    (&sp.t() * input.overlap).view(),
                )?);
                products.push((sp, half));
                blocks.push(block);
            }
            let direction = |i: usize| {
                [
                    directions[i][s].view(),
                    products[i].0.view(),
                    products[i].1.view(),
                ]
            };
            let handoff = |left: Products<'_>, right: Products<'_>| {
                kfock_shell_potential_tangent(
                    basis,
                    left,
                    Some(right[0]),
                    right[1],
                    right[2],
                    fields,
                    scale * spin_scale,
                )
            };
            let mut first_handoffs = Vec::with_capacity(3);
            for a in 0..3 {
                first_handoffs.push(handoff(reference, direction(a))?);
            }
            for ((a, b), (fock, metric, cartesian)) in
                [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
                    .into_iter()
                    .zip(&mut output)
            {
                let ab = handoff(direction(a), direction(b))?;
                for spin_fock in fock.iter_mut() {
                    for ((i, j), v) in spin_fock.indexed_iter_mut() {
                        *v -=
                            0.5 * input.overlap[[i, j]] * (ab[basis.ao2sh[i]] + ab[basis.ao2sh[j]]);
                    }
                }
                // Shell charges are shared by both spins. Differentiating their
                // overlap map therefore uses the total density in every channel.
                for ((i, j), v) in metric.indexed_iter_mut() {
                    let sh = basis.ao2sh[j];
                    for t in 0..N {
                        *v -= input.density[t][[j, i]] * ab[sh]
                            + directions[a][t][[j, i]] * first_handoffs[b][sh]
                            + directions[b][t][[j, i]] * first_handoffs[a][sh];
                    }
                }
                self.add_radial_gradient(basis, direction(a), direction(b), cartesian);
                for (left, right) in [(a, b), (b, a)] {
                    let density = direction(left);
                    let dg = &induced[right];
                    let response = KfockResponseSources {
                        reference: density,
                        onsite: &onsite[left],
                        lambda: dg.lambda_cache.view(),
                        rotational: dg
                            .rotational_shell_scales
                            .as_slice()
                            .expect("owned shell scales"),
                        overlap_support: self.reference_overlap_support.as_ref(),
                        tangent_products: Some((zero.clone(), zero.clone())),
                        weights: &self.response_weights,
                    };
                    let sources = kfock.prepare_cache_sources(
                        input.structure,
                        basis,
                        input.overlap.view(),
                        zero.view(),
                        N,
                        &blocks[left],
                        Some(response),
                    )?;
                    let charged = kfock
                        .lower_cache_sources(
                            basis,
                            input.overlap.view(),
                            zero.view(),
                            N,
                            &blocks[left],
                            self.reference_overlap_support.as_ref(),
                            sources,
                            None,
                        )?
                        .0;
                    fock[s].scaled_add(scale, &charged);
                    self.add_exchange_metric_product(
                        basis,
                        input.overlap,
                        direction(left),
                        direction(right),
                        fields.charge_scaled_lambda.view(),
                        None,
                        metric,
                    )?;
                    self.add_exchange_metric_product(
                        basis,
                        input.overlap,
                        reference,
                        density,
                        dg.lambda_cache.view(),
                        Some(dg),
                        metric,
                    )?;
                    self.add_exchange_metric_product(
                        basis,
                        input.overlap,
                        density,
                        reference,
                        dg.lambda_cache.view(),
                        Some(dg),
                        metric,
                    )?;
                }
            }
        }
        Ok(output)
    }

    fn add_exchange_metric_product(
        &self,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        left: Products<'_>,
        right: Products<'_>,
        lambda: ndarray::ArrayView3<'_, Real>,
        induced: Option<&GxtbKfockLiveCacheDirectionalDerivatives>,
        metric: &mut Array2<Real>,
    ) -> Result<()> {
        let [p, sp, _] = right;
        let (mut source, invariant) = if let Some(dg) = induced {
            let mut first = Array2::zeros(p.dim());
            let mut invariant = Array2::zeros(p.dim());
            for (target, lambda_source, rotational_source) in
                [(&mut first, sp.t(), sp), (&mut invariant, p, p)]
            {
                gxtb_onsite_fx_onecenter_tensor_hadamard_add(
                    target,
                    lambda_source,
                    basis,
                    lambda,
                    0.5,
                )?;
                gxtb_onsite_ri_hadamard_add(
                    target,
                    rotational_source,
                    basis,
                    dg.rotational_shell_scales
                        .as_slice()
                        .expect("owned shell scales"),
                    -2.0,
                )?;
            }
            (first, invariant)
        } else {
            (
                self.response_weights.overlap_source(sp, sp.t()),
                self.response_weights.invariant_source(p),
            )
        };
        algebra::blas::gemm_view(
            1.0,
            overlap.view(),
            invariant.view(),
            1.0,
            source.view_mut(),
        )
        .map_err(|e| Error::Linalg(e.to_string()))?;
        let col = kfock_onsite_overlap_column(basis, p, lambda)?;
        let ps_col = kfock_onsite_overlap_column(basis, sp.t(), lambda)?;
        *metric += &metric_overlap_handoff(
            &self.overlap_support,
            left[0],
            left[1].t(),
            source.view(),
            col.view(),
            ps_col.view(),
            self.adjoint_scale,
        )?;
        Ok(())
    }
}
