"""VASP single-point labels for pFPS-QBC (protocol agreed with the user on 2026-12-04/05).

PBE, PREC Accurate, ENCUT 450 eV, not spin-polarized, Gaussian smearing 0.05 eV,
EDIFF 1E-5, Gamma-only vasp_gam 6.6.1 (GPU), dipole correction in all directions about
the geometric centre, and the pool frame's own cubic cell and coordinates. POTCARs
(Ru 06Sep2000, N 08Apr2002, H 15Jun2001) are read from the config's vasp.potcar_dir,
one <species>/POTCAR each, and concatenated per frame for the species present, in the
order Ru, N, H. The label energy is VASP's
force-consistent free energy TOTEN; forces are mapped back to the pool atom order.
read_label applies the checks of pCNF's validate_output (workflow/utils/cnf_qbc_vasp.py).
"""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

RUNNER = Path(__file__).resolve().parent / "pfps_vasp_run.sh"
SPECIES = ("Ru", "N", "H")
INPUTS = ("POSCAR", "INCAR", "KPOINTS", "POTCAR")
INCAR = {
    "PREC": "Accurate", "ENCUT": "450", "GGA": "PE", "LASPH": ".TRUE.", "LREAL": "Auto",
    "LMAXMIX": "4", "ALGO": "Normal", "EDIFF": "1E-5", "NELM": "200", "NELMIN": "6",
    "ISMEAR": "0", "SIGMA": "0.05", "ISPIN": "1", "ISYM": "0", "ISTART": "0", "ICHARG": "2",
    "IBRION": "-1", "NSW": "0", "ISIF": "2", "IVDW": "0", "LDIPOL": ".TRUE.", "IDIPOL": "4",
    "NCORE": "1", "KPAR": "1", "LWAVE": ".FALSE.", "LCHARG": ".FALSE.",
}
# Numerical fallbacks, used only after a clean run that exhausted NELM: pCNF's ladder
# without the AMIX_MAG/BMIX_MAG terms, which do nothing at ISPIN = 1.
SCF_RETRY = (
    {},
    {"ALGO": "Normal", "NELM": "400", "AMIX": "0.2", "BMIX": "0.0001"},
    {"ALGO": "Normal", "NELM": "600", "AMIX": "0.1", "BMIX": "0.0001"},
)
KPOINTS = "Gamma only\n0\nGamma\n1 1 1\n0 0 0\n"
# Isolated atoms in a 20 A box, spin-polarized ground states, otherwise the same settings
# (pilot 2026-12-05; Ru from the MAGMOM 2 start, which ended at 4 muB).
E0 = {"H": -1.11669043, "N": -3.12203739, "Ru": -2.34084715}
GPUS_PER_LABEL = {55: 2, 135: 4}  # 16 GB V100 cards, keyed by the number of Ru atoms
# INCAR tags whose effective value in vasprun.xml must equal the INCAR (as pCNF checks).
CHECKED = ("ISPIN", "NSW", "IBRION", "ISIF", "NELM", "ENCUT", "EDIFF", "ISMEAR", "SIGMA", "AMIX", "BMIX")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def geometry_center(atoms):
    """Scaled geometric centre after unwrapping each axis at its largest empty gap."""
    scaled = atoms.get_scaled_positions(wrap=True)
    center = np.empty(3)
    for k in range(3):
        x = np.sort(scaled[:, k])
        gaps = np.diff(np.append(x, x[0] + 1.0))
        cut = x[(int(np.argmax(gaps)) + 1) % len(x)]
        center[k] = (cut + (scaled[:, k] - cut) % 1.0).mean() % 1.0
    return center


def potcar(present, directory, source):
    """Concatenated POTCAR for the species present, from SOURCE/<species>/POTCAR, cached in DIRECTORY."""
    target = Path(directory) / "_".join(present) / "POTCAR"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        partial.write_bytes(b"".join((Path(source) / s / "POTCAR").read_bytes() for s in present))
        partial.rename(target)
    titles = re.findall(r"^\s*TITEL\s*=\s*PAW_PBE\s+(\S+)", target.read_text(), re.M)
    if titles != list(present):
        raise ValueError(f"POTCAR order {titles} != {present}")
    return target


def incar_values(atoms, title, retry_level=0):
    return {"SYSTEM": title, **INCAR, **SCF_RETRY[retry_level],
            "DIPOL": " ".join(f"{v:.12f}" for v in geometry_center(atoms))}


def incar_text(values):
    return "".join(f"{key} = {value}\n" for key, value in values.items())


def write_inputs(calc, atoms, title, potcar_dir, retry_level=0, meta=None, gpus=None, *, potcar_source):
    """POSCAR (species grouped Ru, N, H), INCAR, KPOINTS, POTCAR and request.json for one single point.

    POTCAR_SOURCE holds <species>/POTCAR; the concatenations are cached in POTCAR_DIR. GPUS defaults to
    GPUS_PER_LABEL for the frame's Ru count; request.json records it for the worker."""
    from ase.io import read, write

    symbols = atoms.get_chemical_symbols()
    present = [s for s in SPECIES if s in symbols]
    if len(present) != len(set(symbols)):
        raise ValueError(f"unexpected species {sorted(set(symbols))}")
    order = np.asarray([i for s in present for i, x in enumerate(symbols) if x == s], dtype=int)
    calc = Path(calc)
    calc.mkdir(parents=True, exist_ok=False)
    ordered = atoms[order]
    write(calc / "POSCAR", ordered, format="vasp", direct=False, sort=False, vasp5=True)
    saved = read(calc / "POSCAR", format="vasp")
    if (saved.get_chemical_symbols() != ordered.get_chemical_symbols()
            or not np.allclose(saved.positions, ordered.positions, rtol=0, atol=1e-12)
            or not np.allclose(saved.cell.array, ordered.cell.array, rtol=0, atol=1e-12)):
        raise ValueError("POSCAR round trip changed the geometry")
    (calc / "INCAR").write_text(incar_text(incar_values(atoms, title, retry_level)))
    (calc / "KPOINTS").write_text(KPOINTS)
    (calc / "POTCAR").symlink_to(potcar(present, potcar_dir, potcar_source))
    n_ru = symbols.count("Ru")
    request = {**(meta or {}), "title": title, "vasp_atom_order": order.tolist(),
               "retry_level": retry_level, "n_ru": n_ru, "gpus": int(gpus or GPUS_PER_LABEL[n_ru]),
               "input_sha256": {name: sha256(calc / name) for name in INPUTS}}
    (calc / "request.json").write_text(json.dumps(request) + "\n")
    return request


def incar_settings(text):
    settings = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            settings[key.strip()] = value.strip()
    return settings


def read_label(calc, atoms):
    """Validated label of a finished single point: TOTEN, sigma->0 and entropy-free energies, forces
    in the pool atom order, stress (ASE convention, eV/A^3) and SCF steps. Raises ValueError on any
    inconsistency; the messages 'SCF did not converge' and 'non-Hermitian Davidson subspace' mark
    numerical failures that the SCF_RETRY ladder may cure."""
    from ase.io import read

    calc = Path(calc)
    request = json.loads((calc / "request.json").read_text())
    order = np.asarray(request["vasp_atom_order"], dtype=int)
    for name, digest in request["input_sha256"].items():
        if sha256(calc / name) != digest:
            raise ValueError(f"input changed after preparation: {name}")
    if (calc / "vasp.exitcode").read_text().strip() != "0":
        raise ValueError("VASP exit status is not 0")
    out = (calc / "OUTCAR").read_text(errors="replace")
    if "gamma-only" not in out.splitlines()[0]:
        raise ValueError("not the gamma-only binary")
    if "General timing and accounting informations for this job" not in out:
        raise ValueError("incomplete OUTCAR")
    if out.count("aborting loop because EDIFF is reached") != 1:
        raise ValueError("SCF did not converge")
    if "WARNING: Sub-Space-Matrix is not hermitian in DAV" in out:
        raise ValueError("non-Hermitian Davidson subspace")
    xml = ET.parse(calc / "vasprun.xml").getroot()
    calculations = xml.findall("calculation")
    if len(calculations) != 1:
        raise ValueError("expected exactly one fixed-geometry calculation")
    settings = incar_settings((calc / "INCAR").read_text())
    for key in CHECKED:
        if key in settings:
            actual = xml.find(f"parameters//i[@name='{key}']")
            if actual is None:
                actual = xml.find(f"incar/i[@name='{key}']")
            if actual is None or not np.isclose(float(actual.text), float(settings[key]), rtol=1e-7, atol=1e-12):
                raise ValueError(f"effective {key} differs from INCAR")
    cutoff = re.search(r"ENCUT\s*=\s*([\d.]+)\s+eV", out)
    if cutoff is None or not np.isclose(float(cutoff[1]), float(settings["ENCUT"]), rtol=0, atol=0.051):
        raise ValueError("OUTCAR ENCUT differs from INCAR")
    steps = len(calculations[0].findall("scstep"))
    if not 1 <= steps <= int(settings["NELM"]):
        raise ValueError("invalid number of electronic steps")
    result = read(calc / "vasprun.xml", format="vasp-xml")
    shift = result.get_scaled_positions(wrap=False) - atoms.get_scaled_positions(wrap=False)[order]
    shift = (shift - np.round(shift)) @ atoms.cell.array
    if (not np.array_equal(result.numbers, atoms.numbers[order]) or np.abs(shift).max() > 2e-6
            or not np.allclose(result.cell.array, atoms.cell.array, rtol=0, atol=1e-10)):
        raise ValueError("VASP geometry differs from the pool frame")
    forces = np.empty_like(result.get_forces())
    forces[order] = result.get_forces()
    energy = float(result.calc.results["free_energy"])
    sigma0 = float(result.calc.results["energy"])
    blocks = re.split(r"POSITION\s+TOTAL-FORCE", out)
    toten = re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-+\d.Ee]+)", blocks[-1])
    other = re.findall(r"energy\s+without entropy=\s*([-+\d.Ee]+)\s+energy\(sigma->0\)\s*=\s*([-+\d.Ee]+)", blocks[-1])
    if (len(blocks) != 2 or len(toten) != 1 or len(other) != 1 or abs(float(toten[0]) - energy) > 2e-7
            or abs(float(other[0][1]) - sigma0) > 2e-7):
        raise ValueError("OUTCAR and vasprun.xml energies differ")
    without_entropy = float(other[0][0])
    stress = result.get_stress(voigt=False)
    if not (np.isfinite(forces).all() and np.isfinite(stress).all()
            and np.isfinite([energy, sigma0, without_entropy]).all()):
        raise ValueError("non-finite label")
    return {"energy": energy, "energy_sigma0": sigma0, "energy_without_entropy": without_entropy,
            "forces": forces, "stress": stress, "scf_steps": steps,
            "max_force": float(np.linalg.norm(forces, axis=1).max()),
            "vasp_version": out.splitlines()[0].strip()}
