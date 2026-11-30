# Appended to the .par file by pkdbench.py --append (D, production-style run).
# In-situ outputs at every step from PKD_INSITU_FROM_STEP on:
#  - FoF groups (linking length PKD_FOF_TAU in box units, at least PKD_FOF_MIN particles),
#    statistics written to fof/<name>.<step>.fofstats (pkdgrav3 TinyGroupTable rows)
#  - PCS density grids at the sizes in PKD_GRID_SIZES, written to
#    grids/<name>.<step>.<N>.grid (pkdgrav3 OutputGrid, real-space float32)
#  - P(k) on a PKD_PK_GRID^3 grid (PCS, interlaced; 0 = off) at the steps in PKD_PK_STEPS
#    (default: every step), written to pk/<name>.<step>.pk: k [h/Mpc], P(k) [(Mpc/h)^3], N(k)
# Order: P(k) first (measure_pk after FoF corrupts the heap, as pkdgrav3's own P(k)
# output always runs before its FoF), then FoF, then the grids (the group table and the
# grids share the ephemeral memory, so the statistics are written out before the grids).
# Every operation is timed in insitu_timing.txt (step, time, what, seconds).
import os as _os
import time as _time
from PKDGRAV import add_analysis


class InSitu:
    def __init__(self, from_step, grid_sizes, fof_tau, fof_min, pk_grid=0, pk_steps=None, box=1.0, name="bench"):
        self.from_step, self.grid_sizes, self.name = from_step, grid_sizes, name
        self.fof_tau, self.fof_min = fof_tau, fof_min
        self.pk_grid, self.pk_steps, self.box = pk_grid, pk_steps, box
        for d in ("grids", "fof", "pk"):
            _os.makedirs(d, exist_ok=True)

    def ephemeral(self, msr, **kwargs):
        # one grid at a time for the grid output; P(k) interlaces, which needs two
        return msr.grid_ephemeral(max(self.grid_sizes + [self.pk_grid, 8]), count=2 if self.pk_grid else 1)

    def _log(self, step, time, what, t0):
        with open("insitu_timing.txt", "a") as f:
            f.write(f"{step} {time} {what} {_time.perf_counter() - t0:.3f}\n")

    def __call__(self, msr, step, time, **kwargs):
        if step < self.from_step:
            return
        if self.pk_grid and (self.pk_steps is None or step in self.pk_steps):
            t0 = _time.perf_counter()
            k, pk, nk, _ = msr.measure_pk(self.pk_grid, L=self.box)
            with open(f"pk/{self.name}.{step:05d}.pk", "w") as f:
                f.writelines(f"{a:.6e} {b:.6e} {int(c)}\n" for a, b, c in zip(k, pk, nk) if c > 0)
            self._log(step, time, "pk", t0)
        if self.fof_tau > 0:
            t0 = _time.perf_counter()
            msr.fof(self.fof_tau, minmembers=self.fof_min)
            msr.write_group_stats(f"fof/{self.name}.{step:05d}.fofstats")
            self._log(step, time, "fof", t0)
        for n in self.grid_sizes:
            t0 = _time.perf_counter()
            msr.grid_create(n)
            msr.assign_mass(order=3, grid_index=0)  # PCS
            msr.grid_write(f"grids/{self.name}.{step:05d}.{n}.grid", grid_index=0)
            msr.grid_delete()
            self._log(step, time, f"grid{n}", t0)


_e = _os.environ.get
_ins = InSitu(from_step=int(_e("PKD_INSITU_FROM_STEP", "0")),
              grid_sizes=[int(s) for s in _e("PKD_GRID_SIZES", "256 512").split()],
              fof_tau=float(_e("PKD_FOF_TAU", "0")), fof_min=int(_e("PKD_FOF_MIN", "10")),
              pk_grid=int(_e("PKD_PK_GRID", "0")),
              pk_steps=[int(s) for s in _e("PKD_PK_STEPS").split()] if _e("PKD_PK_STEPS") else None,
              box=dBoxSize)
add_analysis(_ins)
