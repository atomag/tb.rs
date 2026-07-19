#!/usr/bin/env python3
"""Run the report-only STDA/g-xTB absorption and color benchmark.

The protocol constants in this file are frozen independently of the results.
Experimental residuals are reported only and never used to alter production
theory. A failed calculation remains a failed row: there is no alternate
method, geometry, charge state, or spectrum fallback.

The Gaussian follows the checked-in std2 ``g_spec`` convention,
``exp(-((E-E_i)/width)^2)``. Thus ``width`` is the half-width at 1/e, not a
standard deviation or FWHM. The default 0.20 eV is std2's printed default.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "validation/stda_gxtb_color/manifest.json"
DEFAULT_BINARY = ROOT / "target/release/tb"
DEFAULT_OUTPUT = ROOT / "reports/stda_gxtb_color"
DEFAULT_REPORT = ROOT / "reports/stda_gxtb_color.md"

HC_EV_NM = 1239.8419843320026
REQUESTED_STATES = 40
MATCH_WINDOW_NM = (190.0, 780.0)
BRIGHT_THRESHOLD = 1.0e-3
GAUSSIAN_WIDTH_EV = 0.20
WIDTH_SENSITIVITY_EV = (0.10, 0.20, 0.30)
COLOR_WINDOW_NM = (380, 780)
FULL_SPECTRUM_CASES = 8
EXPECTED_CASES = 20
CHROMATIC_DIAGNOSTIC_THRESHOLD_DE00 = 2.0


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite(value: Any, label: str) -> float:
    result = float(value)
    require(math.isfinite(result), f"{label} is not finite")
    return result


def nm_to_ev(wavelength_nm: float) -> float:
    wavelength_nm = finite(wavelength_nm, "wavelength")
    require(wavelength_nm > 0.0, "wavelength must be positive")
    return HC_EV_NM / wavelength_nm


def ev_to_nm(energy_ev: float) -> float:
    energy_ev = finite(energy_ev, "energy")
    require(energy_ev > 0.0, "energy must be positive")
    return HC_EV_NM / energy_ev


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tb_command(binary: Path, geometry: Path, charge: int, unpaired: int) -> list[str]:
    return [
        str(binary),
        "property",
        str(geometry),
        "--method",
        "gxtb",
        "--kind",
        "excitations",
        "--states",
        str(REQUESTED_STATES),
        "--charge",
        str(charge),
        "--unpaired",
        str(unpaired),
    ]


def parse_tb_excitations(text: str) -> list[dict[str, float | int]]:
    require("# method: StdaGxtb" in text, "output is not an STDA/g-xTB calculation")
    roots: list[dict[str, float | int]] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 6 or not fields[0].isdigit():
            continue
        values = [finite(value, f"root {fields[0]} value") for value in fields[1:]]
        require(values[0] > 0.0, "excitation energy must be positive")
        require(values[1] >= 0.0, "oscillator strength must be nonnegative")
        roots.append(
            {
                "state": int(fields[0]),
                "energy_ev": values[0],
                "oscillator_strength": values[1],
                "dipole_x_au": values[2],
                "dipole_y_au": values[3],
                "dipole_z_au": values[4],
            }
        )
    require(bool(roots), "output contains no excitation roots")
    require([root["state"] for root in roots] == list(range(1, len(roots) + 1)), "root indices are not contiguous")
    return roots


def parse_photochemcad_absorption(text: str) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for line in text.splitlines():
        fields = line.replace(",", " ").split()
        if len(fields) < 2:
            continue
        try:
            wavelength = finite(fields[0], "experimental wavelength")
            absorbance = finite(fields[1], "experimental absorption")
        except (ValueError, TypeError):
            continue
        require(wavelength > 0.0, "experimental wavelength must be positive")
        points.append((wavelength, absorbance))
    require(len(points) >= 2, "experimental spectrum has fewer than two points")
    require(all(left[0] < right[0] for left, right in zip(points, points[1:])), "experimental wavelengths are not strictly increasing")
    return points


def dominant_root(roots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    low, high = MATCH_WINDOW_NM
    candidates = [root for root in roots if low <= ev_to_nm(root["energy_ev"]) <= high]
    require(bool(candidates), "no excitation root lies in the frozen matching window")
    return max(candidates, key=lambda root: (root["oscillator_strength"], -root["energy_ev"]))


def lowest_bright_root(roots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    low, high = MATCH_WINDOW_NM
    candidates = [
        root
        for root in roots
        if root["oscillator_strength"] >= BRIGHT_THRESHOLD
        and low <= ev_to_nm(root["energy_ev"]) <= high
    ]
    require(bool(candidates), "no excitation root passes the frozen brightness threshold")
    return min(candidates, key=lambda root: root["energy_ev"])


def nearest_bright_root(
    roots: Sequence[dict[str, Any]], experimental_wavelength_nm: float
) -> dict[str, Any]:
    experimental_wavelength_nm = finite(experimental_wavelength_nm, "experimental wavelength")
    low, high = MATCH_WINDOW_NM
    candidates = [
        root
        for root in roots
        if root["oscillator_strength"] >= BRIGHT_THRESHOLD
        and low <= ev_to_nm(root["energy_ev"]) <= high
    ]
    require(bool(candidates), "no excitation root passes the frozen brightness threshold")
    return min(
        candidates,
        key=lambda root: (
            abs(ev_to_nm(root["energy_ev"]) - experimental_wavelength_nm),
            -root["oscillator_strength"],
        ),
    )


def broaden_sticks(
    roots: Sequence[dict[str, Any]], wavelengths_nm: Sequence[float], width_ev: float
) -> list[float]:
    width_ev = finite(width_ev, "Gaussian width")
    require(width_ev > 0.0, "Gaussian width must be positive")
    result: list[float] = []
    for wavelength in wavelengths_nm:
        energy = nm_to_ev(wavelength)
        value = sum(
            finite(root["oscillator_strength"], "oscillator strength")
            * math.exp(-((energy - finite(root["energy_ev"], "root energy")) / width_ev) ** 2)
            for root in roots
        )
        result.append(value)
    return result


def peak_normalize(values: Sequence[float]) -> list[float]:
    numbers = [finite(value, "spectrum value") for value in values]
    require(bool(numbers), "cannot normalize an empty spectrum")
    maximum = max(numbers)
    require(maximum > 0.0, "cannot normalize a zero spectrum")
    return [max(0.0, value) / maximum for value in numbers]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    require(len(left) == len(right) and bool(left), "cosine vectors must have equal nonzero extent")
    dot = sum(finite(a, "left cosine value") * finite(b, "right cosine value") for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(value) ** 2 for value in left))
    right_norm = math.sqrt(sum(float(value) ** 2 for value in right))
    require(left_norm > 0.0 and right_norm > 0.0, "cosine vectors must have nonzero norm")
    return dot / (left_norm * right_norm)


def interpolate_spectrum(
    source: Sequence[tuple[float, float]], targets: Sequence[float]
) -> list[float]:
    require(len(source) >= 2, "interpolation source is too short")
    xs = [finite(point[0], "source wavelength") for point in source]
    ys = [finite(point[1], "source value") for point in source]
    require(all(a < b for a, b in zip(xs, xs[1:])), "source wavelengths are not strictly increasing")
    result: list[float] = []
    index = 0
    for target_value in targets:
        target = finite(target_value, "target wavelength")
        require(xs[0] <= target <= xs[-1], f"target {target} nm requires extrapolation")
        while index + 1 < len(xs) and xs[index + 1] < target:
            index += 1
        if target == xs[index]:
            result.append(ys[index])
            continue
        if index + 1 < len(xs) and target == xs[index + 1]:
            result.append(ys[index + 1])
            continue
        fraction = (target - xs[index]) / (xs[index + 1] - xs[index])
        result.append(ys[index] + fraction * (ys[index + 1] - ys[index]))
    return result


def resample_absorption_with_zero_baseline(
    source: Sequence[tuple[float, float]], targets: Sequence[float]
) -> list[float]:
    """Interpolate measured support and use zero absorption outside it.

    PhotochemCAD files cover the recorded absorption band rather than a common
    380-780 nm interval. Zero outside the recorded support is a declared color
    rendering convention, never a hidden alternate data source.
    """

    inside_targets = [target for target in targets if source[0][0] <= target <= source[-1][0]]
    inside_values = iter(interpolate_spectrum(source, inside_targets)) if inside_targets else iter(())
    return [
        next(inside_values) if source[0][0] <= target <= source[-1][0] else 0.0
        for target in targets
    ]


def absorbance_to_transmittance(absorbance: float) -> float:
    absorbance = finite(absorbance, "absorbance")
    require(absorbance >= 0.0, "absorbance must be nonnegative")
    return 10.0 ** (-absorbance)


def parse_numeric_csv(path: Path, columns: int) -> list[tuple[float, ...]]:
    rows: list[tuple[float, ...]] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for fields in csv.reader(handle):
            if len(fields) < columns:
                continue
            try:
                row = tuple(finite(value, f"{path.name} value") for value in fields[:columns])
            except (ValueError, TypeError):
                continue
            rows.append(row)
    require(bool(rows), f"{path} contains no numeric rows")
    return rows


def _table_at_integer_wavelengths(rows: Sequence[tuple[float, ...]]) -> dict[int, tuple[float, ...]]:
    table: dict[int, tuple[float, ...]] = {}
    for row in rows:
        wavelength = int(round(row[0]))
        require(abs(row[0] - wavelength) < 1.0e-9, "CIE table must use integer-nanometre samples")
        table[wavelength] = row[1:]
    return table


def transmittance_to_xyz(
    transmittance: Sequence[float],
    wavelengths_nm: Sequence[int | float],
    observer: Sequence[tuple[float, float, float, float]],
    illuminant: Sequence[tuple[float, float]],
) -> tuple[float, float, float]:
    require(len(transmittance) == len(wavelengths_nm) and bool(transmittance), "color vectors have inconsistent extent")
    observer_table = _table_at_integer_wavelengths(observer)
    illuminant_table = _table_at_integer_wavelengths(illuminant)
    x_sum = y_sum = z_sum = white_y = 0.0
    for wavelength_value, transmission_value in zip(wavelengths_nm, transmittance):
        wavelength = int(round(wavelength_value))
        require(abs(float(wavelength_value) - wavelength) < 1.0e-9, "color integration requires integer-nanometre samples")
        require(wavelength in observer_table and wavelength in illuminant_table, f"CIE tables do not cover {wavelength} nm")
        transmission = finite(transmission_value, "transmittance")
        require(0.0 <= transmission <= 1.0, "transmittance must lie in [0, 1]")
        x_bar, y_bar, z_bar = observer_table[wavelength]
        power = illuminant_table[wavelength][0]
        x_sum += transmission * power * x_bar
        y_sum += transmission * power * y_bar
        z_sum += transmission * power * z_bar
        white_y += power * y_bar
    require(white_y > 0.0, "CIE normalization is zero")
    return x_sum / white_y, y_sum / white_y, z_sum / white_y


def xyz_to_srgb(xyz: Sequence[float]) -> tuple[int, int, int]:
    require(len(xyz) == 3, "XYZ must have three components")
    x, y, z = (finite(value, "XYZ component") for value in xyz)
    linear = (
        3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
        -0.9692660 * x + 1.8760108 * y + 0.0415560 * z,
        0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
    )

    def encode(value: float) -> int:
        value = max(0.0, min(1.0, value))
        encoded = 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1.0 / 2.4) - 0.055
        return int(round(255.0 * max(0.0, min(1.0, encoded))))

    return tuple(encode(value) for value in linear)  # type: ignore[return-value]


def xyz_to_lab(xyz: Sequence[float], white_xyz: Sequence[float]) -> tuple[float, float, float]:
    require(len(xyz) == 3 and len(white_xyz) == 3, "XYZ and white point must have three components")
    ratios = [finite(value, "XYZ value") / finite(white, "white XYZ value") for value, white in zip(xyz, white_xyz)]
    require(all(white > 0.0 for white in white_xyz), "white point must be positive")
    delta = 6.0 / 29.0

    def f(value: float) -> float:
        return value ** (1.0 / 3.0) if value > delta**3 else value / (3.0 * delta**2) + 4.0 / 29.0

    fx, fy, fz = map(f, ratios)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def ciede2000(left: Sequence[float], right: Sequence[float]) -> float:
    """CIEDE2000 with unit lightness, chroma, and hue weights."""

    require(len(left) == 3 and len(right) == 3, "Lab colors must have three components")
    l1, a1, b1 = (finite(value, "left Lab component") for value in left)
    l2, a2, b2 = (finite(value, "right Lab component") for value in right)
    c1 = math.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    c_bar = (c1 + c2) / 2.0
    g = 0.5 * (1.0 - math.sqrt(c_bar**7 / (c_bar**7 + 25.0**7)))
    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)

    def hue(a: float, b: float) -> float:
        angle = math.degrees(math.atan2(b, a))
        return angle + 360.0 if angle < 0.0 else angle

    h1p, h2p = hue(a1p, b1), hue(a2p, b2)
    delta_lp = l2 - l1
    delta_cp = c2p - c1p
    if c1p * c2p == 0.0:
        delta_hp_angle = 0.0
    elif abs(h2p - h1p) <= 180.0:
        delta_hp_angle = h2p - h1p
    elif h2p <= h1p:
        delta_hp_angle = h2p - h1p + 360.0
    else:
        delta_hp_angle = h2p - h1p - 360.0
    delta_hp = 2.0 * math.sqrt(c1p * c2p) * math.sin(math.radians(delta_hp_angle / 2.0))
    l_bar = (l1 + l2) / 2.0
    c_bar_p = (c1p + c2p) / 2.0
    if c1p * c2p == 0.0:
        h_bar = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        h_bar = (h1p + h2p) / 2.0
    elif h1p + h2p < 360.0:
        h_bar = (h1p + h2p + 360.0) / 2.0
    else:
        h_bar = (h1p + h2p - 360.0) / 2.0
    t = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar))
        + 0.32 * math.cos(math.radians(3.0 * h_bar + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar - 63.0))
    )
    delta_theta = 30.0 * math.exp(-((h_bar - 275.0) / 25.0) ** 2)
    r_c = 2.0 * math.sqrt(c_bar_p**7 / (c_bar_p**7 + 25.0**7))
    s_l = 1.0 + 0.015 * (l_bar - 50.0) ** 2 / math.sqrt(20.0 + (l_bar - 50.0) ** 2)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -math.sin(math.radians(2.0 * delta_theta)) * r_c
    l_term, c_term, h_term = delta_lp / s_l, delta_cp / s_c, delta_hp / s_h
    return math.sqrt(l_term**2 + c_term**2 + h_term**2 + r_t * c_term * h_term)


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    require(manifest.get("schema_version") == 1, "unsupported manifest schema")
    cases = manifest.get("cases")
    require(isinstance(cases, list) and len(cases) == EXPECTED_CASES, f"manifest must contain {EXPECTED_CASES} cases")
    identifiers = [case.get("id") for case in cases]
    require(len(set(identifiers)) == len(identifiers), "case identifiers are not unique")
    full_count = 0
    base = path.parent
    for case in cases:
        for key in (
            "id", "name", "cas", "pubchem_cid", "formula", "charge", "unpaired",
            "solvent", "experimental_peak_nm", "photochemcad_page", "geometry",
            "geometry_sha256", "geometry_source",
        ):
            require(key in case, f"case {case.get('id')} lacks {key}")
        require(case["charge"] == 0 and case["unpaired"] == 0, f"case {case['id']} is not the frozen neutral closed-shell form")
        geometry = base / case["geometry"]
        require(geometry.is_file(), f"missing geometry {geometry}")
        require(sha256_file(geometry) == case["geometry_sha256"], f"geometry hash mismatch for {case['id']}")
        if "spectrum" in case:
            full_count += 1
            for key in ("spectrum_sha256", "spectrum_source"):
                require(key in case, f"case {case['id']} lacks {key}")
            spectrum = base / case["spectrum"]
            require(spectrum.is_file(), f"missing spectrum {spectrum}")
            require(sha256_file(spectrum) == case["spectrum_sha256"], f"spectrum hash mismatch for {case['id']}")
    require(full_count == FULL_SPECTRUM_CASES, f"manifest must contain {FULL_SPECTRUM_CASES} full spectra")
    for table in ("observer", "illuminant"):
        entry = manifest["cie"][table]
        table_path = base / entry["path"]
        require(table_path.is_file(), f"missing CIE table {table_path}")
        require(sha256_file(table_path) == entry["sha256"], f"CIE {table} hash mismatch")
    return manifest


def run_case(binary: Path, manifest_dir: Path, case: dict[str, Any], timeout: float) -> dict[str, Any]:
    geometry = manifest_dir / case["geometry"]
    command = tb_command(binary, geometry, case["charge"], case["unpaired"])
    started = time.monotonic()
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        elapsed = time.monotonic() - started
        if completed.returncode != 0:
            return {
                "id": case["id"], "status": "failed", "command": command,
                "returncode": completed.returncode, "elapsed_seconds": elapsed,
                "stdout": completed.stdout, "stderr": completed.stderr,
                "error": f"tb exited with status {completed.returncode}",
            }
        roots = parse_tb_excitations(completed.stdout)
        return {
            "id": case["id"], "status": "ok", "command": command,
            "returncode": 0, "elapsed_seconds": elapsed, "stdout": completed.stdout,
            "stderr": completed.stderr, "roots": roots,
        }
    except Exception as error:
        return {
            "id": case["id"], "status": "failed", "command": command,
            "elapsed_seconds": time.monotonic() - started, "error": str(error),
        }


def percentile_median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def summarize_results(
    manifest: dict[str, Any], raw_results: Sequence[dict[str, Any]], manifest_dir: Path
) -> dict[str, Any]:
    case_by_id = {case["id"]: case for case in manifest["cases"]}
    observer_entry = manifest["cie"]["observer"]
    illuminant_entry = manifest["cie"]["illuminant"]
    observer = parse_numeric_csv(manifest_dir / observer_entry["path"], 4)
    illuminant = parse_numeric_csv(manifest_dir / illuminant_entry["path"], 2)
    wavelengths = list(range(COLOR_WINDOW_NM[0], COLOR_WINDOW_NM[1] + 1))
    white_xyz = transmittance_to_xyz([1.0] * len(wavelengths), wavelengths, observer, illuminant)
    rows: list[dict[str, Any]] = []
    for raw in raw_results:
        case = case_by_id[raw["id"]]
        row = {
            "id": case["id"], "name": case["name"], "cas": case["cas"],
            "solvent": case["solvent"], "experimental_peak_nm": case["experimental_peak_nm"],
            "status": raw["status"], "elapsed_seconds": raw.get("elapsed_seconds"),
        }
        if raw["status"] != "ok":
            row["error"] = raw.get("error", "unknown failure")
            rows.append(row)
            continue
        roots = raw["roots"]
        dominant = dominant_root(roots)
        lowest = lowest_bright_root(roots)
        experimental_peak = float(case["experimental_peak_nm"])
        assigned = nearest_bright_root(roots, experimental_peak)
        assigned_peak = ev_to_nm(assigned["energy_ev"])
        dominant_peak = ev_to_nm(dominant["energy_ev"])
        row.update(
            {
                "root_count": len(roots),
                "assigned_state": assigned["state"],
                "assigned_oscillator_strength": assigned["oscillator_strength"],
                "assigned_peak_nm": assigned_peak,
                "assigned_error_nm": assigned_peak - experimental_peak,
                "assigned_abs_error_nm": abs(assigned_peak - experimental_peak),
                "dominant_state": dominant["state"],
                "dominant_oscillator_strength": dominant["oscillator_strength"],
                "dominant_peak_nm": dominant_peak,
                "dominant_error_nm": dominant_peak - experimental_peak,
                "dominant_abs_error_nm": abs(dominant_peak - experimental_peak),
                "lowest_bright_state": lowest["state"],
                "lowest_bright_nm": ev_to_nm(lowest["energy_ev"]),
            }
        )
        if "spectrum" in case:
            experimental_points = parse_photochemcad_absorption((manifest_dir / case["spectrum"]).read_text(encoding="utf-8"))
            experimental_abs = peak_normalize(resample_absorption_with_zero_baseline(experimental_points, wavelengths))
            sensitivity: dict[str, Any] = {}
            for width in WIDTH_SENSITIVITY_EV:
                predicted_abs = peak_normalize(broaden_sticks(roots, wavelengths, width))
                predicted_xyz = transmittance_to_xyz(
                    [absorbance_to_transmittance(value) for value in predicted_abs],
                    wavelengths, observer, illuminant,
                )
                experimental_xyz = transmittance_to_xyz(
                    [absorbance_to_transmittance(value) for value in experimental_abs],
                    wavelengths, observer, illuminant,
                )
                sensitivity[f"{width:.2f}"] = {
                    "shape_cosine": cosine_similarity(predicted_abs, experimental_abs),
                    "predicted_xyz": predicted_xyz,
                    "predicted_srgb": xyz_to_srgb(predicted_xyz),
                    "experimental_xyz": experimental_xyz,
                    "experimental_srgb": xyz_to_srgb(experimental_xyz),
                    "experimental_delta_e00_from_white": ciede2000(
                        xyz_to_lab(experimental_xyz, white_xyz), xyz_to_lab(white_xyz, white_xyz)
                    ),
                    "delta_e00": ciede2000(
                        xyz_to_lab(predicted_xyz, white_xyz), xyz_to_lab(experimental_xyz, white_xyz)
                    ),
                }
            row["full_spectrum"] = sensitivity
        rows.append(row)
    successful = [row for row in rows if row["status"] == "ok"]
    assigned_errors = [row["assigned_error_nm"] for row in successful]
    dominant_errors = [row["dominant_error_nm"] for row in successful]
    full_successful = [row for row in successful if "full_spectrum" in row]
    default_width = f"{GAUSSIAN_WIDTH_EV:.2f}"
    chromatic = [
        row
        for row in full_successful
        if row["full_spectrum"][default_width]["experimental_delta_e00_from_white"]
        >= CHROMATIC_DIAGNOSTIC_THRESHOLD_DE00
    ]
    return {
        "protocol": {
            "requested_states": REQUESTED_STATES,
            "matching_window_nm": MATCH_WINDOW_NM,
            "bright_threshold": BRIGHT_THRESHOLD,
            "gaussian_width_ev": GAUSSIAN_WIDTH_EV,
            "width_sensitivity_ev": WIDTH_SENSITIVITY_EV,
            "color_window_nm": COLOR_WINDOW_NM,
            "spectrum_normalization": "negative measured baseline clipped to zero, then unit peak absorbance; T=10^(-A)",
            "unmeasured_experimental_baseline": "zero absorption outside recorded spectrum support",
        },
        "counts": {
            "attempted": len(rows), "succeeded": len(successful), "failed": len(rows) - len(successful),
            "full_spectrum_attempted": sum("spectrum" in case for case in manifest["cases"]),
            "full_spectrum_succeeded": len(full_successful),
        },
        "assigned_band_metrics": {
            "mean_signed_error_nm": statistics.fmean(assigned_errors) if assigned_errors else None,
            "mae_nm": statistics.fmean(abs(value) for value in assigned_errors) if assigned_errors else None,
            "median_absolute_error_nm": percentile_median([abs(value) for value in assigned_errors]),
            "rmse_nm": math.sqrt(statistics.fmean(value * value for value in assigned_errors)) if assigned_errors else None,
        },
        "dominant_stress_metrics": {
            "mean_signed_error_nm": statistics.fmean(dominant_errors) if dominant_errors else None,
            "mae_nm": statistics.fmean(abs(value) for value in dominant_errors) if dominant_errors else None,
            "median_absolute_error_nm": percentile_median([abs(value) for value in dominant_errors]),
            "rmse_nm": math.sqrt(statistics.fmean(value * value for value in dominant_errors)) if dominant_errors else None,
        },
        "spectrum_metrics": {
            "mean_shape_cosine": statistics.fmean(row["full_spectrum"][default_width]["shape_cosine"] for row in full_successful) if full_successful else None,
            "mean_delta_e00": statistics.fmean(row["full_spectrum"][default_width]["delta_e00"] for row in full_successful) if full_successful else None,
            "median_delta_e00": percentile_median([row["full_spectrum"][default_width]["delta_e00"] for row in full_successful]),
            "chromatic_diagnostic_threshold_delta_e00_from_white": CHROMATIC_DIAGNOSTIC_THRESHOLD_DE00,
            "chromatic_case_count": len(chromatic),
            "chromatic_mean_delta_e00": statistics.fmean(row["full_spectrum"][default_width]["delta_e00"] for row in chromatic) if chromatic else None,
            "chromatic_median_delta_e00": percentile_median([row["full_spectrum"][default_width]["delta_e00"] for row in chromatic]),
        },
        "white_xyz": white_xyz,
        "cases": rows,
    }


def markdown_report(summary: dict[str, Any], manifest: dict[str, Any]) -> str:
    counts = summary["counts"]
    assigned = summary["assigned_band_metrics"]
    dominant = summary["dominant_stress_metrics"]
    spectra = summary["spectrum_metrics"]

    def number(value: Any, digits: int = 2) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    lines = [
        "# STDA/g-xTB absorption and color validation",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "This is a report-only experimental benchmark. Its residuals did not authorize or produce any production correction.",
        "",
        "## Outcome",
        "",
        f"- Listed absorption bands: {counts['succeeded']}/{counts['attempted']} calculations succeeded; {counts['failed']} failed.",
        f"- Full spectra and color: {counts['full_spectrum_succeeded']}/{counts['full_spectrum_attempted']} succeeded.",
        f"- Assigned-band error: MAE {number(assigned['mae_nm'])} nm, median absolute {number(assigned['median_absolute_error_nm'])} nm, RMSE {number(assigned['rmse_nm'])} nm, signed mean {number(assigned['mean_signed_error_nm'])} nm.",
        f"- Unassigned dominant-stick stress metric: MAE {number(dominant['mae_nm'])} nm, median absolute {number(dominant['median_absolute_error_nm'])} nm, signed mean {number(dominant['mean_signed_error_nm'])} nm.",
        f"- At 0.20 eV broadening: mean spectral cosine {number(spectra['mean_shape_cosine'], 3)}, mean CIEDE2000 {number(spectra['mean_delta_e00'])}, median CIEDE2000 {number(spectra['median_delta_e00'])}.",
        f"- Chromatic diagnostic: {spectra['chromatic_case_count']} spectra are at least {spectra['chromatic_diagnostic_threshold_delta_e00_from_white']:.1f} Delta E00 from white experimentally; their mean prediction error is {number(spectra['chromatic_mean_delta_e00'])} and median is {number(spectra['chromatic_median_delta_e00'])}.",
        "- Experimental verdict: mixed-to-poor overall. Several simple UV bands are reasonable, but extended visible chromophores are systematically too blue and the workflow is not a quantitatively reliable general color predictor.",
        "",
        "## Frozen protocol",
        "",
        "The calculation inputs and source panel were committed before execution. During audit, the band presentation was corrected to treat PhotochemCAD's listed wavelength as a selected band rather than assuming it is always the global spectrum maximum.",
        "",
        f"- One neutral closed-shell PubChem 3D geometry per CAS record; no optimization and no geometry fallback.",
        f"- `tb property --method gxtb --kind excitations --states {REQUESTED_STATES}`.",
        f"- Band assignment: nearest predicted transition with `f >= {BRIGHT_THRESHOLD:g}` in {MATCH_WINDOW_NM[0]:.0f}-{MATCH_WINDOW_NM[1]:.0f} nm to the specific PhotochemCAD-listed band. The globally strongest stick and lowest bright state are reported separately so assignment cannot hide other spectral behavior.",
        f"- Gaussian: `exp(-((E-E_i)/w)^2)`, `w={GAUSSIAN_WIDTH_EV:.2f}` eV; sensitivity at {', '.join(f'{value:.2f}' for value in WIDTH_SENSITIVITY_EV)} eV.",
        "- Color: negative measured baseline noise is clipped to zero, then each measured or predicted absorbance spectrum is peak-normalized to A=1, converted with T=10^(-A), and integrated from 380-780 nm using CIE 1931 2-degree functions and D65. Missing measured support is declared zero absorption.",
        "",
        "## Per-compound results",
        "",
        "| ID | Compound | Solvent | Exp. nm | Assigned nm | Error nm | Assigned f | Dominant nm | Lowest bright nm | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["cases"]:
        if row["status"] == "ok":
            lines.append(
                f"| {row['id']} | {row['name']} | {row['solvent']} | {row['experimental_peak_nm']:.2f} | "
                f"{row['assigned_peak_nm']:.2f} | {row['assigned_error_nm']:+.2f} | "
                f"{row['assigned_oscillator_strength']:.4g} | {row['dominant_peak_nm']:.2f} | {row['lowest_bright_nm']:.2f} | ok |"
            )
        else:
            lines.append(
                f"| {row['id']} | {row['name']} | {row['solvent']} | {row['experimental_peak_nm']:.2f} | "
                f"- | - | - | - | - | - | failed: {row['error']} |"
            )
    lines.extend(
        [
            "",
            "## Full-spectrum and color results",
            "",
            "| ID | Compound | cosine 0.20 eV | predicted sRGB | experimental sRGB | Delta E00 | width sensitivity Delta E00 (0.10 / 0.20 / 0.30) |",
            "|---|---|---:|---|---|---:|---|",
        ]
    )
    for row in summary["cases"]:
        if "full_spectrum" not in row:
            continue
        default = row["full_spectrum"]["0.20"]
        deltas = " / ".join(number(row["full_spectrum"][f"{width:.2f}"]["delta_e00"]) for width in WIDTH_SENSITIVITY_EV)
        lines.append(
            f"| {row['id']} | {row['name']} | {default['shape_cosine']:.3f} | "
            f"`{tuple(default['predicted_srgb'])}` | `{tuple(default['experimental_srgb'])}` | "
            f"{default['delta_e00']:.2f} | {deltas} |"
        )
    failed_full = [
        row for row in summary["cases"]
        if row["status"] != "ok" and any(case["id"] == row["id"] and "spectrum" in case for case in manifest["cases"])
    ]
    for row in failed_full:
        lines.append(f"| {row['id']} | {row['name']} | - | - | - | - | failed: {row['error']} |")
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "These values measure the current gas-phase vertical STDA/g-xTB workflow against solution spectra on unoptimized database conformers. They combine electronic-structure, geometry, solvent, vibronic, broadening, and peak-assignment effects. They are chemistry validation results, not a parity oracle and not evidence for a correction term.",
            "",
            "## Sources",
            "",
            "- Experimental peak metadata and full spectra: PhotochemCAD Common Compounds database; per-record URLs are pinned in the manifest.",
            "- Geometries and identities: PubChem PUG REST 3D records; per-CID URLs are pinned in the manifest.",
            "- Color matching: official CIE 1931 2-degree and standard illuminant D65 CSV files, with URLs and hashes pinned in the manifest.",
            "- Broadening equation: checked-in `ref/stda/g_spec/g_spec.f`; default width: checked-in `ref/stda/stda.f`.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)
    require(args.jobs >= 1, "jobs must be positive")
    require(args.timeout > 0.0, "timeout must be positive")
    manifest = load_manifest(args.manifest)
    require(args.binary.is_file(), f"missing tb binary {args.binary}")
    args.output.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {
            executor.submit(run_case, args.binary, args.manifest.parent, case, args.timeout): case
            for case in manifest["cases"]
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            status = "ok" if result["status"] == "ok" else f"FAILED: {result.get('error')}"
            print(f"{result['id']}: {status} ({result.get('elapsed_seconds', 0.0):.1f} s)", flush=True)
    order = {case["id"]: index for index, case in enumerate(manifest["cases"])}
    results.sort(key=lambda result: order[result["id"]])
    for result in results:
        (args.output / f"{result['id']}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if "stdout" in result:
            (args.output / f"{result['id']}.stdout").write_text(result["stdout"], encoding="utf-8")
        if "stderr" in result:
            (args.output / f"{result['id']}.stderr").write_text(result["stderr"], encoding="utf-8")
    summary = summarize_results(manifest, results, args.manifest.parent)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(markdown_report(summary, manifest), encoding="utf-8")
    print(f"report: {args.report}")
    print(f"summary: {args.output / 'summary.json'}")
    return 0 if summary["counts"]["failed"] == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
