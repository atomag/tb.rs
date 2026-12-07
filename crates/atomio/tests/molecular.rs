use atomio::{
    formats::{pdb, pdbx, sdf, MolecularFrame},
    topology::{Bond, BondKind, Residue, Topology},
};

fn pair() -> MolecularFrame {
    let mut topology = Topology::empty_atoms(2);
    topology.residues = vec![
        Residue {
            name: "CYS".into(),
            chain: "A".into(),
            sequence: "1".into(),
            ..Default::default()
        },
        Residue {
            name: "CYS".into(),
            chain: "A".into(),
            sequence: "2".into(),
            ..Default::default()
        },
    ];
    for (i, atom) in topology.atoms.iter_mut().enumerate() {
        atom.name = "SG".into();
        atom.residue = Some(i);
        atom.formal_charge = Some(0);
    }
    topology.bonds.push(Bond::new(0, 1, 1.0, "file"));
    MolecularFrame {
        symbols: vec!["S".into(), "S".into()],
        positions: vec![[0.0; 3], [2.05, 0.0, 0.0]],
        cell: None,
        topology,
    }
}

#[test]
fn pdb_sdf_and_mmcif_round_trip_links_and_reject_inconsistent_cells() {
    // pdb disulfides round trip and symmetry links fail
    {
        let mut frame = pair();
        frame.topology.bonds[0].kind = BondKind::Disulfide;
        let text = pdb::write(&frame).unwrap();
        let restored = pdb::read(&text).unwrap();
        assert_eq!(restored[0].topology.bonds[0].kind, BondKind::Disulfide);
        let link = text.lines().find(|line| line.starts_with("LINK")).unwrap();
        let mut image = link.as_bytes().to_vec();
        image[59..65].copy_from_slice(b"  2555");
        let image_text = text.replace(link, std::str::from_utf8(&image).unwrap());
        assert!(pdb::read(&image_text)
            .unwrap_err()
            .to_string()
            .contains("symmetry"));
    }
    // stereo direction survives sdf and mmcif and reordering
    {
        let mut frame = pair();
        frame.topology.bonds[0].stereo = Some("1:reverse".into());
        let text = sdf::write(&frame).unwrap();
        let restored = sdf::read(&text).unwrap();
        assert_eq!(
            restored[0].topology.bonds[0].stereo,
            Some("1:reverse".into())
        );
        let restored = pdbx::read(&pdbx::write(&frame).unwrap()).unwrap();
        assert_eq!(
            restored[0].topology.bonds[0].stereo,
            Some("1:reverse".into())
        );
        let reversed = frame.topology.select(&[1, 0]).unwrap();
        assert_eq!(reversed.bonds[0].stereo, Some("1".into()));
    }
    // pdb model local links do not reach other models
    {
        let mut first = pair();
        first.topology.bonds[0].kind = BondKind::Disulfide;
        let mut second = first.clone();
        second.topology.bonds.clear();
        let text = format!(
            "MODEL        1\n{}ENDMDL\nMODEL        2\n{}ENDMDL\nEND\n",
            pdb::write(&first).unwrap().trim_end_matches("END\n"),
            pdb::write(&second).unwrap().trim_end_matches("END\n")
        );
        let models = pdb::read(&text).unwrap();
        assert_eq!(
            models
                .iter()
                .map(|f| f.topology.bonds.len())
                .collect::<Vec<_>>(),
            vec![1, 0]
        );
    }
    // pdb rejects changing cells
    {
        let mut frame = pair();
        frame.cell = Some([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
        let text = pdb::write(&frame).unwrap();
        let changed = text.replacen("   10.000", "   11.000", 1);
        assert!(pdb::read(&(text + &changed)).is_err());
    }
    // degenerate crystallographic cells fail before export
    {
        let mut frame = pair();
        frame.cell = Some([[0.0; 3]; 3]);
        assert!(pdb::write(&frame).is_err());
        assert!(pdbx::write(&frame).is_err());
    }
}

#[test]
fn topology_selection_copies_connectivity_and_rejects_unsupported_parity() {
    // duplicate selection copies connectivity and replicas remain separate
    {
        let topology = pair().topology;
        let selected = topology.select(&[0, 1, 0]).unwrap();
        assert_eq!(selected.bonds.len(), 2);
        selected.validate(3).unwrap();
        let repeated = topology.repeated(3, true).unwrap();
        assert_eq!(repeated.residues.len(), 6);
        assert_eq!(repeated.bonds.len(), 3);
        assert!(repeated.bonds.iter().all(|bond| bond.i % 3 == bond.j % 3));
    }
    // mdl atom parity rejects unsupported neighbor reordering
    {
        let mut topology = Topology::empty_atoms(5);
        topology.atoms[0].stereo = Some("MDL:1".into());
        topology.bonds = (1..5).map(|j| Bond::new(0, j, 1.0, "file")).collect();
        assert!(topology.select(&[0, 2, 1, 3, 4]).is_err());
        assert!(topology.select(&[0, 1, 2, 3]).is_err());
        assert!(topology.select(&[0, 1, 2, 3, 4]).is_ok());
    }
}
