"""Extract neutron-reflection and unit-cell references for the 30 published labels."""

import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np


KEYS = """Al Al2O3_sapphire Ba Be BeO C_diamond C_graphite Cr Cs Cu Cu2MnAl
Fe Ga Ge He4_hcp I2 K Mo Na2Ca3Al2F14 Nb Ni Pb Pt Rb Si Ti Tl UO2 Zn Y2O3""".split()


def fields(lines, name):
    pattern = re.compile(r"^#\s*" + re.escape(name) + r"\s+(.*)$", re.I)
    for line in lines:
        m = pattern.match(line)
        if m:
            return m.group(1).strip()
    return ""


def get_number(lines, name):
    value = fields(lines, name)
    return float(value.split()[0]) if value else None


def make_reference(path, key, version):
    raw = path.read_bytes()
    lines = raw.decode("latin-1").splitlines()
    cols = {k: int(get_number(lines, "column_" + k)) - 1
            for k in ["h", "k", "l", "d", "j", "F", "F2"]
            if get_number(lines, "column_" + k) is not None}
    allowed = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        values = stripped.split()
        d = float(values[cols["d"]])
        f2 = float(values[cols["F2"]]) if "F2" in cols else float(values[cols["F"]]) ** 2
        j = int(float(values[cols["j"]]))
        if f2 > 0 and j > 0 and d > 0:
            hkl = [int(float(values[cols[k]])) for k in ("h", "k", "l")]
            allowed.append((d, hkl, f2 * j))
    allowed.sort(key=lambda row: row[0], reverse=True)
    if not allowed:
        raise ValueError(f"No allowed reflections in {path}")

    a, b, c, alpha, beta, gamma = map(float, fields(lines, "CELL").split()[:6])
    ca, cb, cg = np.cos(np.deg2rad([alpha, beta, gamma]))
    metric = np.array([[a*a, a*b*cg, a*c*cb],
                       [a*b*cg, b*b, b*c*ca],
                       [a*c*cb, b*c*ca, c*c]])
    reciprocal = np.linalg.inv(metric)
    d_reported = np.array([d for d, _, _ in allowed])
    hkl = np.array([h for _, h, _ in allowed])
    d_calc = 1 / np.sqrt(np.einsum("ni,ij,nj->n", hkl, reciprocal, hkl))
    median_error = np.median(abs(d_reported / d_calc - 1))
    max_error = np.max(abs(d_reported / d_calc - 1))
    cell_volume = np.sqrt(np.linalg.det(metric))
    volume_source = get_number(lines, "Vc")
    if key in ("UO2", "Cu2MnAl"):
        z = 4  # TITLE U4 O8 / Al4 Cu8 Mn4
    elif key == "I2":
        z = int(get_number(lines, "multiplicity") / 2)  # in atoms per cell
    elif key == "He4_hcp":
        z = int(get_number(lines, "nb_atoms"))
    else:
        z = int(get_number(lines, "multiplicity"))
    formula = {"He4_hcp": "4He", "C_diamond": "C", "C_graphite": "C",
               "Al2O3_sapphire": "Al2O3"}.get(key, key)
    # Define a single reproducible cell: use the six CELL fields also used for d_hkl.
    dmax, edge_hkl, edge_strength = allowed[0]
    source = f"McStas {version}/data/{path.name}"
    source_ref = fields(lines, "Reference:") or fields(lines, "COMMAND") or fields(lines, "TITLE")
    reference = {
        "class_key": key, "formula": formula, "phase": fields(lines, "SPCGRP"),
        "parameter": "d_max", "value": f"{dmax:.8g}", "unit": "angstrom",
        "hkl_edge": " ".join(map(str, edge_hkl)),
        "jF2_relative_edge": f"{edge_strength / max(s for _, _, s in allowed):.6g}",
        "Z": z, "volume_CELL_A3": f"{cell_volume:.7f}", "volume_Vc_header_A3": volume_source,
        "V_over_Z_from_CELL_A3": f"{cell_volume/z:.7f}",
        "median_abs_relative_d_error": f"{median_error:.7g}",
        "max_abs_relative_d_error": f"{max_error:.7g}",
        "cell_matches_hkl_1pct": int(max_error < 0.01), "source": source,
        "source_reference": source_ref, "sha256_reflection_file": hashlib.sha256(raw).hexdigest(),
        "reflection_positions_sha256": hashlib.sha256(d_reported.astype("<f8").tobytes()).hexdigest(),
    }
    return reference, [dict(class_key=key, d_A=d, h=h[0], k=h[1], l=h[2], jF2=s)
                       for d, h, s in allowed]


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcstas-data", type=Path, required=True)
    parser.add_argument("--version", default="3.3")
    parser.add_argument("--compare-data", type=Path,
                        help="Optional second installation to compare line-by-line")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    references, reflections = [], []
    for key in KEYS:
        path = args.mcstas_data / f"{key}.laz"
        row, pattern = make_reference(path, key, args.version)
        if args.compare_data:
            other = (args.compare_data / path.name).read_bytes()
            row["sha256_comparison_file"] = hashlib.sha256(other).hexdigest()
            row["same_content_except_line_endings"] = int(path.read_bytes().splitlines() == other.splitlines())
        references.append(row)
        for reflection in pattern:
            reflection["source"] = row["source"]
        reflections.extend(pattern)
    write_rows(args.out_dir / "reference_cells.csv", references)
    write_rows(args.out_dir / "reflections.csv", reflections)


if __name__ == "__main__":
    main()
