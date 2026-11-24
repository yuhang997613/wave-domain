import sys; sys.path.insert(0, ".")
import numpy as np
import pcu_virtual_env as v1
import pcu_env_v2 as v2

for prof in ("compute_burst", "quantum_io", "mixed"):
    a = v1.make_env(prof, horizon=90, seed=3).run(None)
    b = v2.PCUVirtualEnvV2(prof, horizon=90, seed=3, deps=0, preempt=False).run(None)
    print("%-14s v1: arr=%3d comp=%3d miss=%3d R=%+6.1f | v2(deps0): arr=%3d comp=%3d miss=%3d R=%+6.1f" % (
          prof, a["arrived"], a["completed"], a["missed"], a["reward"],
          b["arrived"], b["completed"], b["missed"], b["reward"]))