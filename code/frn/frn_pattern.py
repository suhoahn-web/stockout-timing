import sys, numpy as np, pandas as pd
from frn_load import load
d = load(sys.argv[1], ['hours_stock_status','hours_sale','stock_hour6_22_cnt'])
st = d['hours_stock_status'][:, 6:22]; hs = d['hours_sale'][:, 6:22]
c = st.sum(1); m = c > 0
s = st[m]
full = (c[m] == 16)
# suffix: once out, stays out until 22h
first = s.argmax(1)
suffix = np.array([s[i, first[i]:].all() for i in range(len(s))]) if len(s) < 0 else None
idx = np.arange(16)[None, :]
after_first = idx >= first[:, None]
suffix = ((s == 1) == after_first).all(1)
# prefix: out at opening, then restocked and stays in stock
last = 15 - s[:, ::-1].argmax(1)
prefix = ((s == 1) == (idx <= last[:, None])).all(1) & (s[:, 0] == 1)
transitions = np.abs(np.diff(s, axis=1)).sum(1)
print("censored days:", m.sum())
print("full-day stockout share: %.3f" % full.mean())
print("suffix (sells out & stays out) share: %.3f" % (suffix & ~full).mean())
print("prefix only (out at open, restocked) share: %.3f" % (prefix & ~full).mean())
print("other/intermittent share: %.3f" % (~suffix & ~prefix & ~full).mean())
print("transitions per censored day:", pd.Series(transitions).describe())
print("stockout hour-of-day share (6..21):", np.round(st.mean(0), 3))
# sales during flagged hours
print("share of daily sales occurring in flagged hours:", (hs*st).sum()/hs.sum())
