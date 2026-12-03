import sys
from pathlib import Path

import numpy as np

src, out, ds = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
cd = out / ds / "Z0_M0_nomis"
cd.mkdir(parents=True, exist_ok=True)
for f in sorted((src / ds / "G0_M0_N0").glob("seed*.npz")):
    z = np.load(f)
    n, v = z["perm"].shape
    np.savez(cd / f.name, mask=z["mask"], perm=np.tile(np.arange(n)[:, None], (1, v)),
             mismatched=np.zeros_like(z["mismatched"]), anchor=z["anchor"])
    m = z["mask"]
    print(f.name, "complete", int((m.sum(1) == v).sum()), "of", n)
