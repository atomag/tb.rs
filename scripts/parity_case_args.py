from __future__ import annotations


DEFAULT_PARITY_ACCURACY = 1.0e-3

DEFAULT_CASE_CONFIG = {
    "charge": 0,
    "unpaired": 0,
    "spin_polarized": False,
    "max_iterations": None,
    "accuracy": DEFAULT_PARITY_ACCURACY,
}

CASE_CONFIG = {
    "CeCl3.xyz": {
        "charge": 0,
        "unpaired": 0,
        "spin_polarized": True,
        "max_iterations": 1000,
        "accuracy": 0.001,
    },
    "CeCl3_crystal.poscar": {
        "charge": 0,
        "unpaired": 0,
        "spin_polarized": True,
        "max_iterations": 1000,
        "accuracy": 0.001,
    },
    "Fe3O4_magnetite_primitive.poscar": {
        "charge": 0,
        "unpaired": 4,
        "spin_polarized": True,
    },
    "H.xyz": {
        "charge": 0,
        "unpaired": 1,
        "spin_polarized": True,
    },
    "H2O_plus.xyz": {
        "charge": 1,
        "unpaired": 1,
        "spin_polarized": True,
    },
    "NH4_plus.xyz": {
        "charge": 1,
        "unpaired": 0,
        "spin_polarized": False,
    },
    "I9_minus.xyz": {
        "charge": -1,
        "unpaired": 0,
        "spin_polarized": False,
    },
    "NO3_minus.xyz": {
        "charge": -1,
        "unpaired": 0,
        "spin_polarized": False,
    },
}


def case_config_for(case_name: str) -> dict[str, object]:
    cfg = {
        **DEFAULT_CASE_CONFIG,
        **CASE_CONFIG.get(case_name, {}),
    }
    return {
        "charge": int(cfg["charge"]),
        "unpaired": int(cfg["unpaired"]),
        "spin_polarized": bool(cfg["spin_polarized"]),
        "max_iterations": (
            None if cfg.get("max_iterations") is None else int(cfg["max_iterations"])
        ),
        "accuracy": None if cfg.get("accuracy") is None else float(cfg["accuracy"]),
    }


def parity_properties_rust_args_for(case_name: str) -> list[str]:
    cfg = case_config_for(case_name)
    args: list[str] = []
    charge = int(cfg["charge"])
    unpaired = int(cfg["unpaired"])
    spin_polarized = bool(cfg["spin_polarized"])

    if charge != 0:
        args.append(f"--charge={charge}")
    if unpaired != 0:
        args.extend(["--unpaired", str(unpaired)])
    if spin_polarized:
        args.append("--spin-polarized")
    if cfg["max_iterations"] is not None:
        args.extend(["--iterations", str(cfg["max_iterations"])])
    if cfg["accuracy"] is not None:
        args.extend(["--accuracy", f"{cfg['accuracy']:g}"])
    return args


def ctb_run_rust_args_for(case_name: str) -> list[str]:
    cfg = case_config_for(case_name)
    args: list[str] = []
    charge = int(cfg["charge"])
    unpaired = int(cfg["unpaired"])
    spin_polarized = bool(cfg["spin_polarized"])

    if charge != 0:
        args.append(f"--charge={charge}")
    if unpaired != 0:
        args.extend(["--spin", str(unpaired)])
    if spin_polarized:
        args.append("--spin-polarized")
    if cfg["max_iterations"] is not None:
        args.extend(["--iterations", str(cfg["max_iterations"])])
    if cfg["accuracy"] is not None:
        args.extend(["--accuracy", f"{cfg['accuracy']:g}"])
    return args


def fortran_args_for(case_name: str) -> list[str]:
    cfg = case_config_for(case_name)
    args: list[str] = []
    charge = int(cfg["charge"])
    unpaired = int(cfg["unpaired"])
    spin_polarized = bool(cfg["spin_polarized"])

    if charge != 0:
        args.extend(["--charge", str(charge)])
    if unpaired != 0:
        args.extend(["--spin", str(unpaired)])
    if spin_polarized:
        args.append("--spin-polarized")
    if cfg["max_iterations"] is not None:
        args.extend(["--iterations", str(cfg["max_iterations"])])
    if cfg["accuracy"] is not None:
        args.extend(["--acc", f"{cfg['accuracy']:g}"])
    return args
