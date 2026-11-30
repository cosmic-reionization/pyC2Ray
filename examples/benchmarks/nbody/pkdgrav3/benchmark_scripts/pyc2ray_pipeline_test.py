"""E: run pyC2Ray (C2Ray_fstar, parameters from examples/fstar_simulation) on pkdgrav3 output
converted by to_pyc2ray.py, over the redshift slices listed in
<inputs_basename>/redshift_checkpoints.txt (index = pkdgrav3 step). Same loop as
examples/pasc_arts4ska/run_test.py (whose C2Ray_PASC class no longer matches pyc2ray's
source model), with the pkdgrav3 file names of to_pyc2ray.py.

    python benchmark_scripts/pyc2ray_pipeline_test.py PARAMS.yml [NAME] [STEPS_PER_SLICE]
"""
import sys
import time

import numpy as np

import pyc2ray as pc2r  # noqa: E402

paramfile = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "bench"
nsub = int(sys.argv[3]) if len(sys.argv) > 3 else 2

t_init = time.perf_counter()
sim = pc2r.C2Ray_fstar(paramfile=paramfile)
t_init = time.perf_counter() - t_init
# pyc2ray/source_model.py calls cosmo.H(z=z), but in newer astropy H() takes z only
# positionally (TypeError). Work around it here until it is fixed in pyC2Ray.
_cosmo_cls = type(sim.cosmology)
_H = _cosmo_cls.H
_cosmo_cls.H = lambda self, z: _H(self, z)
idx, zred = np.loadtxt(sim.inputs_basename + "redshift_checkpoints.txt", unpack=True, ndmin=2)
timer = pc2r.Timer()
timer.start()
t_read = t_evolve = 0.0
t_loop = time.perf_counter()
for k in range(len(zred) - 1):
    zi, zf = zred[k], zred[k + 1]
    dt = sim.set_timestep(zi, zf, nsub)
    t0 = time.perf_counter()
    sim.read_density(fbase=f"{name}.{int(idx[k]):05d}.den.{sim.N}.0", z=zi)
    srcpos, normflux = sim.ionizing_flux(file=f"{name}.{int(idx[k]):05d}.fof.txt", z=zi, dt=dt)
    t_read += time.perf_counter() - t0
    sim.zred = zi
    for t in range(nsub):
        z = sim.time2zred(sim.cosmology.age(zi).cgs.value + t * dt)
        sim.cosmo_evolve(dt)
        t0 = time.perf_counter()
        sim.evolve3D(dt, normflux, srcpos)  # signature of examples/fstar_simulation/run_test.py
        t_evolve += time.perf_counter() - t0
        if sim.rank == 0:
            sim.write_output(z=z, ext=".npy")
    sim.cosmo_evolve_to_now()
    if sim.rank == 0:
        print(f"SLICE {k}: step {int(idx[k])}, z {zi:.3f} -> {zf:.3f}, {len(normflux)} sources, "
              f"<x_HII> = {float(np.mean(sim.xh)):.4e}, elapsed {time.perf_counter() - t_loop:.0f} s", flush=True)
timer.stop()
if sim.rank == 0:
    xmean = float(np.mean(sim.xh))
    print(f"PIPELINE OK: {len(zred) - 1} slice(s) x {nsub} steps, {len(normflux)} sources, "
          f"<x_HII> = {xmean:.4e}, init {t_init:.1f} s, read {t_read:.1f} s, evolve3D {t_evolve:.1f} s")
