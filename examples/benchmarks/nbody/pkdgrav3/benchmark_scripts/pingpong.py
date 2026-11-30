"""MPI ping-pong between rank 0 and the last rank (put them on different nodes):
latency for small messages, bandwidth for large ones. Prints one line per size and a
JSON summary line (prefix PINGPONG) that the job log keeps."""
import json
import os
import sys
import time

import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
peer = size - 1 if rank == 0 else 0
label = sys.argv[1] if len(sys.argv) > 1 else "default"
out = {"label": label, "hosts": comm.gather(MPI.Get_processor_name()), "library": MPI.Get_library_version().splitlines()[0]}
for nbytes in (8, 1024, 65536, 1 << 20, 16 << 20, 128 << 20):
    buf = np.zeros(nbytes, np.uint8)
    reps = 200 if nbytes <= 65536 else 20
    comm.Barrier()
    t0 = time.perf_counter()
    for _ in range(reps):
        if rank == 0:
            comm.Send(buf, dest=peer); comm.Recv(buf, source=peer)
        elif rank == size - 1:
            comm.Recv(buf, source=peer); comm.Send(buf, dest=peer)
    dt = (time.perf_counter() - t0) / reps / 2  # one-way
    if rank == 0:
        out[str(nbytes)] = {"one_way_us": dt * 1e6, "GB_s": nbytes / dt / 1e9}
        print(f"{label:12s} {nbytes:>10d} B  {dt*1e6:10.1f} us  {nbytes/dt/1e9:7.2f} GB/s", flush=True)
if rank == 0:
    out["env"] = {k: os.environ.get(k, "") for k in ("FI_PROVIDER", "LD_PRELOAD", "MPIR_CVAR_CH4_NETMOD")}
    print("PINGPONG " + json.dumps(out), flush=True)
