"""Check for issue #49 (NaN photoionization rates from the uninitialized cdh_dev).

Runs asora.do_all_sources 8 times on the problem that failed on Dardel
(N_mesh=100 by default, sources 5000:6250 of 10000 random sources, R=15,
batch 8; same setup as tests/test_asora.py) and prints the number of
non-finite cells of each call. With --save, the rates of the last call are
saved; --compare a.npy b.npy prints how much two saved results differ.

  python asora_cdh_test/cdh_nan_test.py [--mesh-size 100] [--save phi.npy]
  python asora_cdh_test/cdh_nan_test.py --compare phi_fixed.npy phi_main.npy

On the test-asora-cdh-init build, ASORA_CDH_FILL=nan fills cdh_dev with NaN
when it is allocated (simulating stale device memory); without it, cdh_dev is
zeroed (the fix).
"""

import argparse
import os

import astropy.constants as cst
import astropy.units as u
import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--mesh-size", type=int, default=100)
p.add_argument("--save", help="save phi of the last call to this .npy file")
p.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two saved results and exit")
args = p.parse_args()

if args.compare:
    a, b = (np.load(f) for f in args.compare)
    print(f"finite cells: {args.compare[0]} {np.isfinite(a).sum()}, {args.compare[1]} {np.isfinite(b).sum()}, of {a.size}")
    m = np.isfinite(a) & np.isfinite(b) & (b != 0)
    print(f"max relative difference where both are finite and nonzero: {np.max(np.abs(a[m] - b[m]) / np.abs(b[m])):.3e}")
    raise SystemExit

import pyc2ray
from pyc2ray.load_extensions import load_asora
from pyc2ray.radiation.blackbody import BlackBodySource
from pyc2ray.radiation.common import make_tau_table

asora = load_asora()
N, num_sources, i0, i1, R, batch = args.mesh_size, 10000, 5000, 6250, 15.0, 8

asora.device_init(N, batch, 0, 1)
try:
    minlogtau, maxlogtau, num_tau = -20.0, 4.0, 20000
    tau, dlogtau = make_tau_table(minlogtau, maxlogtau, num_tau)
    sig = np.float64(6.30e-18)
    freq_min, freq_max = (13.598 * u.eV / cst.h).to("Hz").value, (54.416 * u.eV / cst.h).to("Hz").value
    thin, thick = BlackBodySource(1e5, False, freq_min, sig).make_photo_table(tau, freq_min, freq_max, 1e48)
    asora.photo_table_to_device(thin, thick, num_tau)

    size = N**3
    coldensh_out = np.zeros(size)
    phi = np.zeros(size)
    ndens = np.full(size, 1e-3)
    xHII = np.full(size, 1e-4)
    asora.density_to_device(ndens, N)

    rng = np.random.default_rng(918)
    src_pos = rng.integers(0, N, size=3 * num_sources, dtype=np.int32)
    flux = rng.uniform(1e10, 1e14, size=num_sources) * 100.0 / 1e48
    src_pos, flux = np.ascontiguousarray(src_pos[3 * i0 : 3 * i1]), np.ascontiguousarray(flux[i0:i1])
    asora.source_data_to_device(src_pos, flux, i1 - i0)
    dr = (50.0 * u.pc / N).cgs.value

    bad = []
    for _ in range(8):
        phi[:] = 0.0
        asora.do_all_sources(R, coldensh_out, sig, dr, ndens, xHII, phi, i1 - i0, N, minlogtau, dlogtau, num_tau)
        bad.append(int(np.sum(~np.isfinite(phi))))
    if args.save:
        np.save(args.save, phi)
finally:
    asora.device_close()

print(f"pyc2ray from {os.path.dirname(pyc2ray.__file__)}, ASORA_CDH_FILL={os.environ.get('ASORA_CDH_FILL', '-')}, "
      f"N_mesh={N}: non-finite cells per call {bad} of {size}", flush=True)
