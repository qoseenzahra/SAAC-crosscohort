"""REVISION: TabICL-v1 inference on NACC without changing the frozen model.
Same checkpoint, n_estimators = 32, random_state = seed 0 and inputs as braintab_xc.models.TabICLWrap;
only the inference is chunked (test rows in blocks, one ensemble member per forward pass) to fit in memory.
In TabICL a test row attends only to the training rows, so chunking does not change any prediction;
this is verified on the locked Aarhus and OASIS-1 caches before NACC is run.
python scripts/25c_tabicl_nacc.py check|nacc"""
import os, sys, time, importlib.util
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("prof", os.path.join("scripts", "18_prof_experiments.py"))
pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)
import numpy as np, pandas as pd, torch
from braintab_xc.evaluate import Prep, source_oof
from braintab_xc.calibrate import logit
from braintab_xc.models import TabICLWrap
torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
res, feats, (lo, hi), mm, raw, F = pf.setup(); raw["NACC"] = pd.read_csv("data/nacc.csv")
CH = int(os.environ.get("CHUNK", "128"))


def predict_chunked(Xs, ys, Xt, seed=0):
    from tabicl import TabICLClassifier
    m = TabICLClassifier(checkpoint_version=TabICLWrap.CKPT["v1"], device="cpu", n_estimators=32, random_state=seed, batch_size=1, kv_cache=os.environ.get("KV", "1") == "1")
    m.fit(np.asarray(Xs, np.float32), np.asarray(ys)); cls = list(m.classes_); out = []
    for i in range(0, len(Xt), CH):
        out.append(m.predict_proba(np.asarray(Xt[i:i + CH], np.float32))[:, cls.index(1)])
        print(f"  rows {min(i + CH, len(Xt))}/{len(Xt)}", flush=True)
    return np.concatenate(out)


mode = sys.argv[1] if len(sys.argv) > 1 else "check"
if mode == "check":
    for task, s, t in (("cn_vs_mci", "ADNI", "Aarhus"), ("cn_vs_ci", "ADNI", "MiND")):
        S, T = pf.task_df(raw[s], task, lo, hi, feats), pf.task_df(raw[t], task, lo, hi, feats)
        pr = Prep(feats, transform="w").fit(S); t0 = time.time()
        p = predict_chunked(pr.transform(S), S.dx.to_numpy(), pr.transform(T))
        z = np.load(f"results/prof/cache/{task}_{s}_{t}_TabICL-v1.npz")
        d = np.abs(logit(p) - z["lam"])
        print(f"CHECK {task} {s}->{t}: n {len(T)}, max |d logit| {d.max():.2e}, r {np.corrcoef(logit(p), z['lam'])[0, 1]:.6f}, {time.time() - t0:.0f}s", flush=True)
else:
    os.makedirs("results/revision/cache", exist_ok=True)
    jobs = [(task, s) for task in ("cn_vs_mci", "cn_vs_ci") for s in ("ADNI", "OASIS1")]
    if len(sys.argv) > 2:
        jobs = [jobs[int(sys.argv[2])]]
    for task, s in jobs:
        cf = f"results/revision/cache/{task}_{s}_NACC_TabICL-v1.npz"
        if os.path.exists(cf):
            continue
        S, T = pf.task_df(raw[s], task, lo, hi, feats), pf.task_df(raw["NACC"], task, lo, hi, feats)
        pr = Prep(feats, transform="w").fit(S); t0 = time.time()
        lam = logit(predict_chunked(pr.transform(S), S.dx.to_numpy(), pr.transform(T)))
        z = np.load(f"results/prof/cache/{task}_{s}_OASIS1_TabICL-v1.npz" if s == "ADNI" else f"results/prof/cache/{task}_{s}_ADNI_TabICL-v1.npz")
        np.savez(cf, lam=lam, lam_s=z["lam_s"], yT=T.dx.to_numpy())     # source OOF predictions are the locked ones
        print(f"NACC {task} {s}: done in {(time.time() - t0) / 60:.1f} min", flush=True)
