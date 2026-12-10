import asdf
import numpy as np
import matplotlib.pyplot as plt
from astropy.table import Table

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"
tab = Table.read("outputs/sources.csv")

with asdf.open(cal) as af:
    data = np.array(af["roman"]["data"])

clean = (tab["n_bad"] == 0) & (tab["n_sat"] == 0)
top = tab[clean]
top.sort("net_flux_DNs", reverse=True)
top = top[:10]

half = 20
fig, axes = plt.subplots(2, 5, figsize=(15, 6.5))
for ax, row in zip(axes.ravel(), top):
    x, y = int(round(row["x"])), int(round(row["y"]))
    sub = data[max(y - half, 0):y + half + 1, max(x - half, 0):x + half + 1]
    ax.imshow(sub, origin="lower", cmap="gray",
              vmin=np.nanpercentile(sub, 1), vmax=np.nanpercentile(sub, 99.5))
    ax.set_title(f"id={row['id']} ({x},{y})", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.savefig("outputs/top10_thumbs.png", dpi=150, bbox_inches="tight")
plt.show()
