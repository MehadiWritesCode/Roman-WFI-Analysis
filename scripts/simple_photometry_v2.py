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
from scipy.spatial import cKDTree
from roman_datamodels.dqflags import pixel

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"
Path("outputs").mkdir(exist_ok=True)

# Settings. FWHM comes from measure_psf_v2.py (median Gaussian FWHM, 128 stars).
# Aperture radii and the near-saturated distance are starting choices, not calibrated values.
FWHM = 1.4                       # pixels
NSIGMA = 5.0
R_AP, R_IN, R_OUT = 4.0, 8.0, 12.0
NEAR_SAT = 30.0                  # pixels; sources closer than this to a saturated source are flagged

flags = {f.name: f.value for f in pixel}
DNU = flags["DO_NOT_USE"]
SAT = flags["SATURATED"]
HOTWARM = flags["HOT"] | flags["WARM"]

with asdf.open(cal) as af:
    data = np.array(af["roman"]["data"])
    dq = np.array(af["roman"]["dq"])

bad = (~np.isfinite(data)) | ((dq & DNU) != 0)
sat = (dq & SAT) != 0
hotwarm = (dq & HOTWARM) != 0

# Smooth 2D background (the nebula makes the sky non-uniform)
bkg = Background2D(data, box_size=(128, 128), filter_size=(3, 3),
                   mask=bad, bkg_estimator=MedianBackground())
data_sub = data - bkg.background
rms = float(np.median(bkg.background_rms))
print("median background rms (DN/s):", rms)

finder = DAOStarFinder(fwhm=FWHM, threshold=NSIGMA * rms)
src = finder(data_sub, mask=bad)
print("detected sources:", len(src))

pos = np.transpose((src["x_centroid"], src["y_centroid"]))
aps = CircularAperture(pos, r=R_AP)
ann = CircularAnnulus(pos, r_in=R_IN, r_out=R_OUT)

# Local background from the annulus (sigma-clipped median)
astats = ApertureStats(data, ann, mask=bad,
                       sigma_clip=SigmaClip(sigma=3, maxiters=5))
phot = aperture_photometry(data, aps, mask=bad)
nbad = aperture_photometry(bad.astype(float), aps)["aperture_sum"]
nsat = aperture_photometry(sat.astype(float), aps)["aperture_sum"]
nhw = aperture_photometry(hotwarm.astype(float), aps)["aperture_sum"]

net = phot["aperture_sum"] - astats.median * aps.area

tab = Table()
tab["id"] = np.arange(len(src))
tab["x"] = src["x_centroid"]
tab["y"] = src["y_centroid"]
tab["peak"] = src["peak"]
tab["sharpness"] = src["sharpness"]
tab["roundness1"] = src["roundness1"]
tab["roundness2"] = src["roundness2"]
tab["net_flux_DNs"] = net
tab["n_bad"] = nbad
tab["n_sat"] = nsat
tab["n_hotwarm"] = nhw

# Distance to the nearest source whose aperture contains saturated pixels
sat_src = np.column_stack([tab["x"][tab["n_sat"] > 0], tab["y"][tab["n_sat"] > 0]])
if len(sat_src) > 0:
    d_sat, _ = cKDTree(sat_src).query(np.column_stack([tab["x"], tab["y"]]), k=1)
else:
    d_sat = np.full(len(tab), np.inf)
tab["d_sat"] = d_sat

clean = (tab["n_bad"] == 0) & (tab["n_sat"] == 0) & np.isfinite(tab["net_flux_DNs"])
near = (tab["n_sat"] == 0) & (tab["d_sat"] < NEAR_SAT)   # sources near a saturated source
good = clean & ~near & (tab["n_hotwarm"] == 0)

print("sources with no bad or saturated pixels in aperture:", int(clean.sum()))
print("rejected (bad pixels):", int((tab["n_bad"] > 0).sum()))
print("rejected (saturated):", int((tab["n_sat"] > 0).sum()))
print(f"clean sources closer than {NEAR_SAT:.0f} px to a saturated source:", int((clean & near).sum()))
print("clean sources with HOT or WARM pixels in aperture:", int((clean & (tab["n_hotwarm"] > 0)).sum()))
print("good sources (clean, not near saturated, no HOT/WARM):", int(good.sum()))

tab.write("outputs/sources_v2.csv", format="ascii.csv", overwrite=True)

top = tab[good]
top.sort("net_flux_DNs", reverse=True)
print()
print("10 brightest good sources:")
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
groups = [
    (good, "lime", "good"),
    (clean & ~good, "orange", "clean but near saturated / HOT / WARM"),
    (~clean, "red", "rejected"),
]
for mask, color, label in groups:
    m = inbox & mask
    ax.scatter(tab["x"][m], tab["y"][m], s=60, facecolors="none",
               edgecolors=color, linewidths=0.8, label=label)
ax.set_xlim(x0, x1)
ax.set_ylim(y0, y1)
ax.legend(loc="upper right", fontsize=8)
ax.set_title("Detected sources in target cutout (v2)")
ax.set_xlabel("x (pixel)")
ax.set_ylabel("y (pixel)")
fig.savefig("outputs/sources_overlay_v2.png", dpi=150, bbox_inches="tight")
plt.show()
