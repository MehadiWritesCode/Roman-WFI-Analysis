import asdf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from roman_datamodels.dqflags import pixel

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"
Path("outputs").mkdir(exist_ok=True)

flags = {f.name: f.value for f in pixel}
DNU = flags["DO_NOT_USE"]
SAT = flags["SATURATED"]

with asdf.open(cal) as af:
    data = np.array(af["roman"]["data"])
    dq = np.array(af["roman"]["dq"])

nan = ~np.isfinite(data)
dnu = (dq & DNU) != 0
sat = (dq & SAT) != 0

print("NaN pixels:", int(nan.sum()))
print("DO_NOT_USE pixels:", int(dnu.sum()))
print("NaN pixels that are also DO_NOT_USE:", int((nan & dnu).sum()))
print("SATURATED and not DO_NOT_USE:", int((sat & ~dnu).sum()))

good = (~nan) & (~dnu)
strict = (~nan) & (dq == 0)
print("good fraction (finite and not DO_NOT_USE):", good.mean())
print("strict fraction (finite and dq == 0):", strict.mean())

np.save("outputs/good_mask.npy", good)
np.save("outputs/sat_mask.npy", sat)

fig, ax = plt.subplots(figsize=(7, 7))
ax.imshow(dnu, origin="lower", cmap="gray_r", interpolation="nearest")
ax.set_title("DO_NOT_USE pixels (black)")
ax.set_xlabel("x (pixel)")
ax.set_ylabel("y (pixel)")
fig.savefig("outputs/dnu_map.png", dpi=150, bbox_inches="tight")
plt.show()
