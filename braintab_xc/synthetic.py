"""Simulated two-cohort FreeSurfer data for pipeline testing ONLY (never for results).

Each participant has a latent neurodegeneration score that is higher in CI; it thins
AD-signature cortex (entorhinal, parahippocampal, temporal, precuneus) and shrinks the
hippocampus/amygdala while enlarging ventricles. Ageing adds diffuse atrophy. Cohort B
differs in age range, CI prevalence, eTIV scaling and scanner offsets (additive and
multiplicative per feature), and lacks a few features, mimicking ADNI <-> OASIS-3 shift.
"""
import numpy as np
import pandas as pd
from .mapper import DK

SIG = {"entorhinal": 1.0, "parahippocampal": .8, "inferiortemporal": .7, "middletemporal": .6,
       "fusiform": .5, "temporalpole": .5, "precuneus": .4, "isthmuscingulate": .4,
       "inferiorparietal": .4, "superiortemporal": .3}
SUB = {"hippocampus": -1.0, "amygdala": -.8, "latvent": +.9, "inflatvent": +1.0,
       "thalamus": -.2, "caudate": -.1, "putamen": -.1}


def make_cohort(name, n=600, prev=0.4, age=(72, 7), shift=0.0, seed=0, drop=(), dem_frac=0.4):
    rng = np.random.default_rng(seed)
    dx = (rng.random(n) < prev).astype(int)
    dem = ((rng.random(n) < dem_frac) & (dx == 1)).astype(int)          # dementia within CI
    dx3 = dx + dem
    a = rng.normal(*age, n); sex = (rng.random(n) < 0.55).astype(int)
    etiv = rng.normal(1.45e6 - 0.12e6 * (1 - sex), 0.12e6, n) * (1 + 0.04 * shift)
    z = rng.normal(0, 1, n) + 0.9 * dx + 1.0 * dem                     # latent neurodegeneration
    age_eff = (a - 72) / 10
    d = {"subject": [f"{name}_{i:04d}" for i in range(n)], "cohort": name, "age": a, "sex": sex,
         "dx": dx, "dx3": dx3, "etiv": etiv, "mmse": np.clip(29 - 2.5 * z * dx - rng.normal(0, 1, n), 10, 30).round()}
    srng = np.random.default_rng(1000 + seed)                # scanner offsets of this cohort
    for h in ("lh", "rh"):
        for r in DK:
            w = SIG.get(r, 0.05)
            thk = 2.5 - 0.08 * age_eff - 0.12 * w * z + rng.normal(0, 0.12, n)
            d[f"thk_{h}_{r}"] = thk * (1 + shift * srng.normal(0, .05)) + shift * srng.normal(0, .08)
        for s, w in SUB.items():
            v = 3500 * (1 + 0.1 * w * z - 0.04 * age_eff * np.sign(-w if w else 1)) * etiv / 1.45e6
            v = v + rng.normal(0, 250, n)
            d[f"vol_{h}_{s}"] = v * (1 + shift * srng.normal(0, .06)) + shift * srng.normal(0, 120)
    df = pd.DataFrame(d)
    return df.drop(columns=[c for c in drop if c in df])
