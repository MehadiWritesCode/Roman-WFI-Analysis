import asdf
import numpy as np

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"

with asdf.open(cal) as af:
    r = af["roman"]
    print("roman এর keys:", list(r.keys()))
    print()

    for name in ["data", "err", "dq", "var_poisson"]:
        arr = r[name]
        print(f"{name}: shape={arr.shape}, dtype={arr.dtype}")

    d = np.asarray(r["data"])
    print()
    print("data min/max:", np.nanmin(d), np.nanmax(d))
    print("data median:", np.nanmedian(d))
    print("NaN সংখ্যা:", np.isnan(d).sum())

    m = r["meta"]
    print()
    print("meta keys:", list(m.keys()))
    for k in ["exposure", "instrument", "observation", "program"]:
        if k in m:
            print(k, "=>", dict(m[k]))
