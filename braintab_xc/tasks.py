"""Classification tasks (fixed in the protocol before any external result is seen).

cn_vs_ci   PRIMARY.   CN (0) vs cognitively impaired = MCI + dementia (1). Uses dx.
cn_vs_dem  SECONDARY (sensitivity analysis). CN (0) vs dementia (1); MCI participants
           are removed from BOTH cohorts. Needs dx3.
"""
TASKS = {"cn_vs_ci": "CN vs CI (MCI + dementia)", "cn_vs_dem": "CN vs dementia (MCI excluded)"}


def make_task(df, task):
    d = df.copy()
    if task == "cn_vs_ci":
        if "dx3" in d and d["dx3"].notna().all():
            d["dx"] = (d["dx3"] > 0).astype(int)
        return d.reset_index(drop=True)
    if task == "cn_vs_dem":
        if "dx3" not in d or d["dx3"].isna().any():
            raise ValueError("cn_vs_dem needs the dx3 column (0 CN, 1 MCI, 2 dementia)")
        d = d[d["dx3"].isin([0, 2])].copy(); d["dx"] = (d["dx3"] == 2).astype(int)
        return d.reset_index(drop=True)
    raise ValueError(f"unknown task {task}; choose from {list(TASKS)}")
