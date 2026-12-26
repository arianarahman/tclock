"""Recovery and power as reference timepoints are deleted and re-spaced.

Author: Ariana Rahman
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/mnt/project-files/bio440/paper/scripts')
os.environ.setdefault('TCLOCK_RAW','/tmp')
import benchmark as B
B.N_SIM = 50; B.N_BOOT = 2000
mean_t, noise_sd = B.load_reference()
sets = {'0,72,240 (widest)': [0.,72.,240.], '0,24,72 (early)': [0.,24.,72.],
        '0,72,168': [0.,72.,168.], '24,72,168': [24.,72.,168.],
        '0,24,72,168 (four)': [0.,24.,72.,168.]}
for name, times in sets.items():
    times = np.array(times); rng = np.random.default_rng(B.SEED)
    est, sig = [], 0
    for _ in range(50):
        L, meta = B.simulate(mean_t, noise_sd, rng, 3, times, -12.0, 1.0, 0.0, shift_sd=5.0)
        r = B.one_run(L, meta, times)
        est.append(r.shift); sig += int(r.p_value <= 0.05)
    est = np.asarray(est)
    print(f"{name:<22s} n={len(times)}  est {est.mean():+6.2f} (sd {est.std():.2f})  "
          f"recovered {100*est.mean()/-12.0:.0f}%  power {sig/50:.2f}", flush=True)
