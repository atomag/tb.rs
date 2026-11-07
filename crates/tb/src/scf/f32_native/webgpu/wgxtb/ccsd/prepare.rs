//! Resident CC active-space selection and packed AO-to-MO transformation.
use super::*;

/// Fixed fragment membership; state-dependent external ranking is performed in WGSL.
#[derive(Clone)]
pub(crate) struct CcFragment {
    pub(crate) occupied: Vec<usize>,
    pub(crate) native_virtual: Vec<usize>,
    pub(crate) external: Vec<usize>,
}

pub(in super::super) struct ResidentCcPreparation {
    shape: wgpu::Buffer,
    topology: wgpu::Buffer,
    selected: wgpu::Buffer,
    pub(in super::super) mo: wgpu::Buffer,
    transform: super::transform::CcTransform,
    periodic: bool,
}
impl ResidentCcPreparation {
    pub(in super::super) fn new(
        gpu: &WgxtbGpu,
        cc: &ResidentRccsd,
        nocc: usize,
        native: usize,
        nq: usize,
        fragment: &CcFragment,
        periodic: bool,
    ) -> Result<Self> {
        Self::with_scratch(gpu, cc, nocc, native, nq, fragment, periodic, None)
    }

    pub(in super::super) fn with_scratch(
        gpu: &WgxtbGpu, cc: &ResidentRccsd, nocc: usize, native: usize, nq: usize,
        fragment: &CcFragment, periodic: bool, shared: Option<&Self>,
    ) -> Result<Self> {
        let l = &cc.layout;
        let o = l.at(0);
        let v = l.at(1);
        let vp = l.at(30);
        let vq = v - vp;
        let m = o + v;
        if o != fragment.occupied.len().min(6)
            || vp != fragment.native_virtual.len().min(8)
            || vq != fragment.external.len().min(10)
            || nocc > native
            || native + nq > gpu.n
            || fragment.occupied.iter().any(|&i| i >= nocc)
            || fragment.native_virtual.iter().any(|&a| a >= native - nocc)
            || fragment.external.iter().any(|&a| a >= nq)
        {
            return Err(invalid("CC fragment topology mismatch"));
        }
        let mut topology = Vec::new();
        for &i in fragment
            .occupied
            .iter()
            .chain(fragment.native_virtual[..vp].iter())
            .chain(fragment.external.iter())
        {
            topology.push(to_u32(i, "CC orbital index")?);
        }
        let c = &gpu.context;
        let output = |label, len| -> Result<wgpu::Buffer> {
            WgxtbGpu::check_len(c, len, 1)?;
            c.create_output::<Ds>(label, len)
        };
        Ok(Self {
            shape: c.create_uniform(
                "wgxtb CC preparation shape",
                &[
                    to_u32(nocc, "full occupied")?,
                    to_u32(native, "native dimension")?,
                    to_u32(nq, "external dimension")?,
                    to_u32(fragment.occupied.len(), "fragment occupied")?,
                    to_u32(fragment.external.len(), "fragment external")?,
                    vq as u32,
                    u32::from(periodic),
                    0,
                ],
            ),
            topology: c.create_storage("wgxtb CC fragment topology", &topology)?,
            selected: c.create_output::<u32>("wgxtb selected external orbitals", vq.max(1))?,
            mo: output("wgxtb resident active orbitals", gpu.n * m)?,
            transform: super::transform::CcTransform::with_scratch(gpu, m, shared.map(|p| &p.transform))?,
            periodic,
        })
    }
    pub(in super::super) fn rebind(
        &mut self,
        gpu: &WgxtbGpu,
        cc: &ResidentRccsd,
        nocc: usize,
        native: usize,
        nq: usize,
        fragment: &CcFragment,
        periodic: bool,
    ) -> Result<(wgpu::Buffer, wgpu::Buffer)> {
        let l = &cc.layout;
        let o = l.at(0);
        let v = l.at(1);
        let vp = l.at(30);
        let vq = v - vp;
        if o != fragment.occupied.len().min(6)
            || vp != fragment.native_virtual.len().min(8)
            || vq != fragment.external.len().min(10)
            || nocc > native
            || native + nq > gpu.n
            || fragment.occupied.iter().any(|&i| i >= nocc)
            || fragment.native_virtual.iter().any(|&a| a >= native - nocc)
            || fragment.external.iter().any(|&a| a >= nq)
        {
            return Err(invalid("CC fragment topology mismatch"));
        }
        let mut topology = Vec::new();
        for &i in fragment
            .occupied
            .iter()
            .chain(fragment.native_virtual[..vp].iter())
            .chain(fragment.external.iter())
        {
            topology.push(to_u32(i, "CC orbital index")?);
        }
        let c = &gpu.context;
        let new_shape = c.create_uniform(
            "wgxtb CC preparation shape",
            &[
                to_u32(nocc, "full occupied")?,
                to_u32(native, "native dimension")?,
                to_u32(nq, "external dimension")?,
                to_u32(fragment.occupied.len(), "fragment occupied")?,
                to_u32(fragment.external.len(), "fragment external")?,
                vq as u32,
                u32::from(periodic),
                0,
            ],
        );
        let new_topology = c.create_storage("wgxtb CC fragment topology", &topology)?;
        self.periodic = periodic;
        Ok((
            std::mem::replace(&mut self.shape, new_shape),
            std::mem::replace(&mut self.topology, new_topology),
        ))
    }
    fn dispatch(
        &self,
        cc: &ResidentRccsd,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        entry: &str,
        bindings: &[(u32, &wgpu::Buffer)],
        len: usize,
    ) -> Result<()> {
        let mut all = Vec::with_capacity(bindings.len() + 1);
        all.extend_from_slice(bindings);
        all.push((13, &self.shape));
        // Only stages reading shape use binding 13 in their entry-point layout.
        if entry == "wgxtb_ccsd_normalize_main" {
            all.pop();
        }
        cc.dispatch(gpu, encoder, entry, &cc.parameters, &all, len)
    }
    pub(in super::super) fn encode(
        &self,
        cc: &ResidentRccsd,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        ao_eri: Option<&wgpu::Buffer>,
        frame: &wgpu::Buffer,
        reference_occ: &wgpu::Buffer,
        full_occ: &wgpu::Buffer,
        rotation: &wgpu::Buffer,
        spectra: &wgpu::Buffer,
    ) -> Result<()> {
        self.encode_orbitals(cc, gpu, encoder, frame, reference_occ, full_occ, rotation, spectra)?;
        if gpu.ri.is_some() {
            self.transform.encode_ri(gpu, encoder, &self.mo)?;
        } else if let Some(ao_eri) = ao_eri {
            self.transform.encode(gpu, encoder, ao_eri, &self.mo)?;
        } else {
            self.transform.encode_streamed(gpu, encoder, &self.mo)?;
        }
        self.encode_blocks(cc, gpu, encoder, spectra)
    }

    pub(in super::super) fn encode_orbitals(
        &self, cc: &ResidentRccsd, gpu: &WgxtbGpu, encoder: &mut impl CommandSink,
        frame: &wgpu::Buffer, reference_occ: &wgpu::Buffer, full_occ: &wgpu::Buffer,
        rotation: &wgpu::Buffer, spectra: &wgpu::Buffer,
    ) -> Result<()> {
        let l = &cc.layout;
        let o = l.at(0);
        let v = l.at(1);
        let m = o + v;
        self.dispatch(
            cc,
            gpu,
            encoder,
            "wgxtb_ccsd_select_main",
            &[
                (4, rotation),
                (5, spectra),
                (6, &self.topology),
                (7, &self.selected),
            ],
            1,
        )?;
        self.dispatch(
            cc,
            gpu,
            encoder,
            "wgxtb_ccsd_orbitals_main",
            &[
                (1, frame),
                (2, reference_occ),
                (3, full_occ),
                (4, rotation),
                (6, &self.topology),
                (7, &self.selected),
                (8, &self.mo),
            ],
            gpu.n * m,
        )?;
        if self.periodic {
            // One 64-lane group per MO column, so use m*64 as the dispatch extent.
            self.dispatch(
                cc,
                gpu,
                encoder,
                "wgxtb_ccsd_normalize_main",
                &[(8, &self.mo)],
                m * 64,
            )?;
        }
        Ok(())
    }

    pub(in super::super) fn encode_unnormalized_orbitals_if_periodic(
        &self, cc: &ResidentRccsd, gpu: &WgxtbGpu, encoder: &mut impl CommandSink,
        frame: &wgpu::Buffer, reference_occ: &wgpu::Buffer, full_occ: &wgpu::Buffer,
        rotation: &wgpu::Buffer,
    ) -> Result<()> {
        if !self.periodic {
            return Ok(());
        }
        let m = cc.layout.at(0) + cc.layout.at(1);
        self.dispatch(
            cc,
            gpu,
            encoder,
            "wgxtb_ccsd_orbitals_main",
            &[
                (1, frame),
                (2, reference_occ),
                (3, full_occ),
                (4, rotation),
                (6, &self.topology),
                (7, &self.selected),
                (8, &self.mo),
            ],
            gpu.n * m,
        )
    }

    pub(in super::super) fn encode_streamed_many(
        gpu: &WgxtbGpu, encoder: &mut impl CommandSink, preparations: &[Option<Self>],
    ) -> Result<()> {
        let transforms: Vec<_> = preparations.iter().flatten().map(|p| (&p.transform, &p.mo)).collect();
        super::transform::CcTransform::encode_streamed_many(gpu, encoder, &transforms)
    }

    pub(in super::super) fn encode_blocks(
        &self, cc: &ResidentRccsd, gpu: &WgxtbGpu, encoder: &mut impl CommandSink,
        spectra: &wgpu::Buffer,
    ) -> Result<()> {
        let m = cc.layout.at(0) + cc.layout.at(1);
        self.dispatch(
            cc,
            gpu,
            encoder,
            "wgxtb_ccsd_blocks_main",
            &[
                (5, spectra),
                (6, &self.topology),
                (7, &self.selected),
                (10, &self.transform.result),
                (11, &cc.eris),
            ],
            m.pow(4),
        )
    }
}

impl Drop for ResidentCcPreparation {
    fn drop(&mut self) {
        self.topology.destroy();
        self.selected.destroy();
        self.mo.destroy();
    }
}

/// Fixed inputs for the explicit terminal CC evaluation API.
pub(crate) struct ResidentCcInput<'a> {
    pub(crate) nocc: usize,
    pub(crate) native: usize,
    pub(crate) nq: usize,
    pub(crate) fragment: &'a CcFragment,
    pub(crate) periodic: bool,
    pub(crate) ao_eri: &'a [f64],
    pub(crate) frame: &'a [f64],
    pub(crate) reference_occ: &'a [f64],
    pub(crate) full_occ: &'a [f64],
    pub(crate) rotation: &'a [f64],
    pub(crate) spectra: &'a [f64],
}
pub(crate) struct ResidentCcOutput {
    pub(crate) eris: Vec<f64>,
    pub(crate) state: Vec<f64>,
    pub(crate) density: Vec<f64>,
    pub(crate) selected: Vec<u32>,
    pub(crate) amplitudes: Vec<f64>,
}
impl WgxtbGpu {
    pub(crate) fn evaluate_resident_cc(
        &self,
        input: &ResidentCcInput<'_>,
        options: &RccsdOptions,
    ) -> Result<ResidentCcOutput> {
        if input.nocc == 0
            || input.nocc > input.native
            || input.native + input.nq > self.n
            || (self.ao_eri.is_none() && self.eri_source.is_none() && self.ri.is_none() && input.ao_eri.len() != self.quartets)
            || (self.ao_eri.is_some()
                && !input.ao_eri.is_empty()
                && input.ao_eri.len() != self.quartets)
            || input.frame.len() != self.n * (input.native + input.nq)
            || input.reference_occ.len() != self.n * input.nocc
            || input.full_occ.len() != self.n * input.nocc
            || input.rotation.len() != input.nocc * input.nq
            || input.spectra.len() != input.native + input.nocc + input.nq
        {
            return Err(invalid("resident CC input shape mismatch"));
        }
        let o = input.fragment.occupied.len().min(6);
        let vp = input.fragment.native_virtual.len().min(8);
        let vq = input.fragment.external.len().min(10);
        let cc = ResidentRccsd::new(self, o, vp + vq, vp, options)?;
        let prep = ResidentCcPreparation::new(
            self,
            &cc,
            input.nocc,
            input.native,
            input.nq,
            input.fragment,
            input.periodic,
        )?;
        let upload = |label, data: &[f64]| -> Result<wgpu::Buffer> {
            Self::check_len(&self.context, data.len(), 1)?;
            upload_ds(&self.context, label, data)
        };
        let uploaded_ao = if self.ao_eri.is_none() && self.eri_source.is_none() && self.ri.is_none() {
            Some(upload("CC test AO integrals", input.ao_eri)?)
        } else {
            None
        };
        let ao = self
            .ao_eri
            .as_ref()
            .or(uploaded_ao.as_ref());
        let frame = upload("CC test frame", input.frame)?;
        let reference = upload("CC test reference occupied", input.reference_occ)?;
        let full = upload("CC test full occupied", input.full_occ)?;
        let rotation = upload("CC test rotation", input.rotation)?;
        let spectra = upload("CC test spectra", input.spectra)?;
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        let mut commands = RecordedCommands::default();
        prep.encode(
            &cc,
            self,
            &mut commands,
            ao,
            &frame,
            &reference,
            &full,
            &rotation,
            &spectra,
        )?;
        cc.encode_solve(self, &mut commands)?;
        cc.encode_post(self, &mut commands)?;
        prep.encode_unnormalized_orbitals_if_periodic(
            &cc,
            self,
            &mut commands,
            &frame,
            &reference,
            &full,
            &rotation,
        )?;
        cc.encode_density_ao(self, &mut commands, &prep.mo)?;
        commands.encode(&self.context, &mut encoder);
        let eri_len = cc.layout.eri_len;
        let amp_len = cc.layout.at(4);
        let ticket = self.context.begin_readback_many(
            encoder,
            &[
                (&cc.eris, eri_len * 8),
                (&cc.state, 128),
                (cc.density_ao(), self.n * self.n * 8),
                (&prep.selected, vq.max(1) * 4),
                (&cc.amplitudes, amp_len * 8),
            ],
            "resident CC terminal output",
        )?;
        let out = ticket.finish(|s| {
            Ok(ResidentCcOutput {
                eris: unpack(s[0], eri_len)?,
                state: unpack(s[1], 16)?,
                density: unpack(s[2], self.n * self.n)?,
                selected: pod_vec_from_bytes::<u32>(s[3], vq.max(1), "selected orbitals")?[..vq]
                    .to_vec(),
                amplitudes: unpack(s[4], amp_len)?,
            })
        });
        if let Some(ao) = &uploaded_ao {
            ao.destroy();
        }
        frame.destroy();
        reference.destroy();
        full.destroy();
        rotation.destroy();
        spectra.destroy();
        drop((cc, prep));
        self.context.reclaim_resources();
        out
    }
}
