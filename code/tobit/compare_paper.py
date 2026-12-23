"""Side-by-side: Trapero et al. (2024) Tables 4-7 & 5 vs our replication (rep_*.csv)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import pandas as pd, numpy as np
R = _ROOT + "/results/tobit/"
paper = {  # (dgp, csl): {method: (achCSL%, inv, lost, pinball)}
 "iid": {"SES": [(65.0,1.11,6.41,6.78),(75.9,1.18,3.85,5.39),(85.3,1.25,2.01,3.96),(93.7,1.35,0.79,2.32),(98.5,1.52,0.14,0.62)],
         "CES": [(74.3,1.18,4.33,6.24),(79.9,1.21,3.17,5.28),(84.7,1.25,2.25,4.20),(90.4,1.32,1.31,2.60),(94.4,1.45,0.71,0.95)],
         "TKF": [(82.3,1.22,2.49,5.68),(86.5,1.25,1.76,4.72),(90.4,1.29,1.1,3.53),(95.0,1.35,0.51,2.07),(99.0,1.48,0.09,0.53)]},
 "ima1": {"SES": [(63.8,1.10,6.71,6.72),(74.9,1.17,4.09,5.37),(84.6,1.24,2.20,3.95),(92.8,1.33,0.88,2.31),(98.4,1.5,0.16,0.59)],
          "CES": [(75.8,1.19,4.33,6.27),(80.6,1.23,3.27,5.25),(85.5,1.27,2.29,3.98),(90.4,1.34,1.41,2.35),(96.0,1.49,0.44,0.58)],
          "TKF": [(82.6,1.22,2.48,5.77),(86.7,1.25,1.77,4.79),(90.8,1.29,1.12,3.59),(95.1,1.35,0.53,2.10),(98.9,1.48,0.10,0.53)]},
 "ima2": {"Holt": [(66.9,2.18,2.03,6.79),(75.7,2.21,1.34,5.54),(84.0,2.25,0.80,4.14),(91.8,2.31,0.36,2.41),(98.1,2.4,0.07,0.59)],
          "TKF": [(77.9,2.21,1.11,5.74),(83.2,2.24,0.79,4.77),(88.5,2.26,0.50,3.58),(93.9,2.3,0.24,2.09),(98.6,2.38,0.05,0.52)]}}
CSL = [0.8, 0.85, 0.9, 0.95, 0.99]; out = []
for dgp, meths in paper.items():
    try:
        d = pd.read_csv(R + f"rep_{dgp}.csv")
    except FileNotFoundError:
        continue
    a = d.groupby(["csl", "method"])[["ach_csl", "inv", "lost", "pinball"]].mean()
    nrep = d.rep.nunique()
    for m, vals in meths.items():
        for c, v in zip(CSL, vals):
            o = a.loc[(c, m)]
            out.append(dict(dgp=dgp, reps=nrep, method=m, target=c, paper_ach=v[0], ours_ach=round(100 * o.ach_csl, 1),
                            paper_pin=v[3], ours_pin=round(o.pinball, 2), pin_diff_pct=round(100 * (o.pinball / v[3] - 1), 1),
                            paper_lost=v[2], ours_lost=round(o.lost, 2), paper_inv=v[1], ours_inv=round(o.inv, 2)))
o = pd.DataFrame(out); o.to_csv(R + "replication_vs_paper.csv", index=False); print(o.to_string(index=False))
