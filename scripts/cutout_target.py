import asdf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"
target_ra, target_dec = 159.49, -58.56
half = 200  # half-size of cutout in pixels

Path("outputs").mkdir(exist_ok=True)

with asdf.open(cal) as af:
    r = af["roman"]
    wcs = r["meta"]["wcs"]
    data = np.array(r["data"])
    dq = np.array(r["dq"])

tx, ty = wcs.invert(target_ra, target_dec)
cx, cy = int(round(tx)), int(round(ty))

x0, x1 = max(cx - half, 0), min(cx + half, data.shape[1])
y0, y1 = max(cy - half, 0), min(cy + half, data.shape[0])

cut = data[y0:y1, x0:x1]
cut_dq = dq[y0:y1, x0:x1]

print("cutout x range:", x0, x1, " y range:", y0, y1)
print("cutout shape:", cut.shape)
print("NaN pixels in cutout:", int(np.isnan(cut).sum()))
print("pixels with dq != 0:", int((cut_dq != 0).sum()))
print("cutout median (DN/s):", np.nanmedian(cut))

vmin, vmax = np.nanpercentile(cut, [1, 99.5])

fig, ax = plt.subplots(figsize=(7, 7))
im = ax.imshow(cut, origin="lower", cmap="gray", vmin=vmin, vmax=vmax,
               extent=(x0, x1, y0, y1))
ax.plot(tx, ty, marker="+", color="red", markersize=18, mew=1.5)
ax.set_title("Cutout around target (red +)")
ax.set_xlabel("x (pixel)")
ax.set_ylabel("y (pixel)")
fig.colorbar(im, ax=ax, shrink=0.8, label="data value (DN/s)")
fig.savefig("outputs/target_cutout.png", dpi=150, bbox_inches="tight")
plt.show()
