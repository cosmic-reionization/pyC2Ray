"""E: turn the output of a pkdgrav3 run (D) into pyC2Ray input, and time it.

    python benchmark_scripts/to_pyc2ray.py RUN_DIR --box 100 [--grid 256] [--out RUN_DIR/pyc2ray_input]

pyC2Ray's pkdgrav3 path (c2ray_thesan.py / c2ray_fstar.py) reads
  - density: raw pkdgrav3 grids (float32, nGrid^3, mass in units of the box mass) through
    tools21cm.Pkdgrav3data.load_density_field, named <name>.<step>.den.<nGrid>.0, with the
    redshifts in redshift_density.txt;
  - sources: one text file per output, columns M [Msun/h], x, y, z [Mpc/h, box-centred,
    pyC2Ray adds L/2], with the redshifts in redshift_sources.txt.
The density grids written in situ (grids/<name>.<step>.<N>.grid) are already in that format,
so they are linked, not copied. Halo files are made from the FoF statistics
(<name>.<step>.fofstats[.i], one 136-byte record per group, the pkdgrav3 develop layout):
M = fMass * rho_c * L^3 (as tools21cm), position = rPot * L.
Note: tools21cm's default FoF record (112 bytes) lacks the trailing nBH, nStar, nGas, nDM,
iGlobalGid fields of develop, so reading .fofstats with it gives garbage; FOF below matches.

Writes timing.json in the output directory: seconds per density link + check, per halo file.
"""
import argparse
import glob
import json
import os
import re
import time
from pathlib import Path

import numpy as np

FOF = np.dtype([("rPot", "<f4", 3), ("minPot", "<f4"), ("rcen", "<f4", 3), ("rcom", "<f4", 3),
                ("vcom", "<f4", 3), ("angular", "<f4", 3), ("inertia", "<f4", 6), ("sigma", "<f4"),
                ("rMax", "<f4"), ("fMass", "<f4"), ("fEnvironDensity0", "<f4"), ("fEnvironDensity1", "<f4"),
                ("rHalf", "<f4"), ("nBH", "<i4"), ("nStar", "<i4"), ("nGas", "<i4"), ("nDM", "<i4"),
                ("iGlobalGid", "<u8")])
RHO_C = 2.77536627e11  # h^2 Msun / Mpc^3, as tools21cm


def step_redshifts(run_dir, name):
    """Redshift of each step from the .log (one row per step, column 1 = z)."""
    rows = [l.split() for l in (run_dir / f"{name}.log").read_text().splitlines() if l.strip() and not l.startswith("#")]
    return {i: float(r[1]) for i, r in enumerate(rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--box", type=float, required=True, help="box size [Mpc/h]")
    ap.add_argument("--grid", type=int, default=256, help="density grid size to use")
    ap.add_argument("--name", default="bench")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", action="store_true", help="load every density file with tools21cm")
    args = ap.parse_args()
    out = args.out or args.run_dir / "pyc2ray_input"
    (out / "density").mkdir(parents=True, exist_ok=True)
    (out / "sources").mkdir(parents=True, exist_ok=True)
    z = step_redshifts(args.run_dir, args.name)
    timing = {"density": [], "sources": []}

    # density: link the in-situ grids under pkdgrav3's own naming
    zd = []
    for f in sorted(glob.glob(str(args.run_dir / "grids" / f"{args.name}.*.{args.grid}.grid"))):
        step = int(re.search(rf"{args.name}\.(\d+)\.{args.grid}\.grid$", f)[1])
        t0 = time.perf_counter()
        dst = out / "density" / f"{args.name}.{step:05d}.den.{args.grid}.0"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(os.path.abspath(f))
        if args.check:
            import tools21cm as t2c
            delta = t2c.Pkdgrav3data(args.box, args.grid, verbose=False).load_density_field(str(dst))
            assert delta.shape == (args.grid,) * 3 and abs(delta.mean()) < 1e-4, (f, delta.shape, delta.mean())
        timing["density"].append(time.perf_counter() - t0)
        zd.append((step, z[step]))
    np.savetxt(out / "density" / "redshift_density.txt", [zz for _, zz in zd], fmt="%.6f")

    # sources: FoF statistics -> mass and position table
    zs, nhalo = [], []
    stats = {}
    for f in glob.glob(str(args.run_dir / f"{args.name}.*.fofstats*")) + glob.glob(str(args.run_dir / "fof" / f"{args.name}.*.fofstats*")):
        step = int(re.search(rf"{args.name}\.(\d+)\.fofstats", f)[1])
        stats.setdefault(step, []).append(f)
    for step in sorted(stats):
        t0 = time.perf_counter()
        g = np.concatenate([np.fromfile(f, dtype=FOF) for f in sorted(stats[step])])
        mass = g["fMass"].astype(np.float64) * RHO_C * args.box**3
        pos = g["rPot"].astype(np.float64) * args.box
        np.savetxt(out / "sources" / f"{args.name}.{step:05d}.fof.txt", np.column_stack([mass, pos]), fmt="%.6e")
        timing["sources"].append(time.perf_counter() - t0)
        zs.append(z[step]); nhalo.append(len(g))
    np.savetxt(out / "sources" / "redshift_sources.txt", zs, fmt="%.6f")

    summary = {
        "run_dir": str(args.run_dir), "grid": args.grid, "box_Mpc_h": args.box,
        "n_density": len(zd), "n_sources": len(zs), "haloes_per_output": nhalo,
        "z_density": [zz for _, zz in zd], "z_sources": zs,
        "s_per_density": float(np.mean(timing["density"])) if zd else None,
        "s_per_source_file": float(np.mean(timing["sources"])) if zs else None,
        "checked_with_tools21cm": args.check,
    }
    (out / "timing.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=1))
    print(f"haloes per output: {nhalo}")


if __name__ == "__main__":
    main()
