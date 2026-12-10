import asdf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from astropy.stats import SigmaClip
from astropy.table import Table
from photutils.background import Background2D, MedianBackground
from photutils.detection import DAOStarFinder
from photutils.aperture import (CircularAperture, CircularAnnulus,
                                ApertureStats, aperture_photometry)
from roman_datamodels.dqflags import pixel

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"
Path("outputs").mkdir(exist_ok=True)

flags = {f.name: f.value for f in pixel}
DNU = flags["DO_NOT_USE"]
SAT = flags["SATURATED"]

with asdf.open(cal) as af:
    data = np.array(af["roman"]["data"])
    dq = np.array(af["roman"]["dq"])

bad = (~np.isfinite(data)) | ((dq & DNU) != 0)
sat = (dq & SAT) != 0

# Smooth 2D background (the nebula makes the sky non-uniform)
bkg = Background2D(data, box_size=(128, 128), filter_size=(3, 3),
                   mask=bad, bkg_estimator=MedianBackground())
data_sub = data - bkg.background
rms = float(np.median(bkg.background_rms))
print("median background rms (DN/s):", rms)

# Starting guesses, to be checked against the data later
FWHM = 2.0          # pixels
NSIGMA = 5.0
finder = DAOStarFinder(fwhm=FWHM, threshold=NSIGMA * rms)
src = finder(data_sub, mask=bad)
print("detected sources:", len(src))

pos = np.transpose((src["x_centroid"], src["y_centroid"]))
R_AP, R_IN, R_OUT = 3.0, 6.0, 9.0
aps = CircularAperture(pos, r=R_AP)
ann = CircularAnnulus(pos, r_in=R_IN, r_out=R_OUT)

# Local background from the annulus (sigma-clipped median)
astats = ApertureStats(data, ann, mask=bad,
                       sigma_clip=SigmaClip(sigma=3, maxiters=5))
phot = aperture_photometry(data, aps, mask=bad)
nbad = aperture_photometry(bad.astype(float), aps)["aperture_sum"]
nsat = aperture_photometry(sat.astype(float), aps)["aperture_sum"]

net = phot["aperture_sum"] - astats.median * aps.area

tab = Table()
tab["id"] = np.arange(len(src))
tab["x"] = src["x_centroid"]
tab["y"] = src["y_centroid"]
tab["peak"] = src["peak"]
tab["net_flux_DNs"] = net
tab["n_bad"] = nbad
tab["n_sat"] = nsat

clean = (tab["n_bad"] == 0) & (tab["n_sat"] == 0) & np.isfinite(tab["net_flux_DNs"])
print("sources with no bad or saturated pixels in aperture:", int(clean.sum()))
print("rejected (bad pixels):", int((tab["n_bad"] > 0).sum()))
print("rejected (saturated):", int((tab["n_sat"] > 0).sum()))

tab.write("outputs/sources.csv", format="ascii.csv", overwrite=True)

top = tab[clean]
top.sort("net_flux_DNs", reverse=True)
print()
print("10 brightest clean sources:")
for row in top[:10]:
    print(f"id={row['id']:5d} x={row['x']:7.1f} y={row['y']:7.1f} "
          f"flux={row['net_flux_DNs']:9.2f} DN/s")

# Overlay on the target cutout from before
x0, x1, y0, y1 = 604, 1004, 535, 935
cut = data[y0:y1, x0:x1]
vmin, vmax = np.nanpercentile(cut, [1, 99.5])
fig, ax = plt.subplots(figsize=(7, 7))
ax.imshow(cut, origin="lower", cmap="gray", vmin=vmin, vmax=vmax,
          extent=(x0, x1, y0, y1))
inbox = ((tab["x"] >= x0) & (tab["x"] < x1) &
         (tab["y"] >= y0) & (tab["y"] < y1))
ax.scatter(tab["x"][inbox & clean], tab["y"][inbox & clean],
           s=60, facecolors="none", edgecolors="lime", linewidths=0.8,
           label="clean")
ax.scatter(tab["x"][inbox & ~clean], tab["y"][inbox & ~clean],
           s=60, facecolors="none", edgecolors="red", linewidths=0.8,
           label="rejected")
ax.set_xlim(x0, x1)
ax.set_ylim(y0, y1)
ax.legend(loc="upper right")
ax.set_title("Detected sources in target cutout")
ax.set_xlabel("x (pixel)")
ax.set_ylabel("y (pixel)")
fig.savefig("outputs/sources_overlay.png", dpi=150, bbox_inches="tight")
plt.show()
