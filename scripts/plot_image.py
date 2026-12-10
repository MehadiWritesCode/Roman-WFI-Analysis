import asdf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"
Path("outputs").mkdir(exist_ok=True)

with asdf.open(cal) as af:
    r = af["roman"]
    d = np.array(r["data"])
    m = r["meta"]

    print("photometry =>", dict(m["photometry"]))
    print()
    print("cal_step =>", dict(m["cal_step"]))
    print()
    print("meta.wcs type:", type(m["wcs"]))

vmin, vmax = np.nanpercentile(d, [1, 99])
print()
print(f"plot scale: vmin={vmin:.3f}, vmax={vmax:.3f}")

fig, ax = plt.subplots(figsize=(8, 8))
im = ax.imshow(d, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
ax.set_title("Roman WFI01 F062 (cal)")
ax.set_xlabel("x (pixel)")
ax.set_ylabel("y (pixel)")
fig.colorbar(im, ax=ax, shrink=0.8, label="data value")
fig.savefig("outputs/wfi01_f062_cal.png", dpi=150, bbox_inches="tight")
plt.show()
