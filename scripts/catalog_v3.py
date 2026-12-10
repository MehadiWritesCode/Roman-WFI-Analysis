import asdf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from astropy.stats import SigmaClip
from astropy.table import Table
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from photutils.background import Background2D, MedianBackground
from photutils.detection import DAOStarFinder
from photutils.aperture import (CircularAperture, CircularAnnulus,
                                ApertureStats, aperture_photometry)
from roman_datamodels.dqflags import pixel

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"
Path("outputs").mkdir(exist_ok=True)

# Settings
FWHM = 1.4                       # pixels, median Gaussian FWHM from measure_psf_v2.py
NSIG_LOW, NSIG_HIGH = 5.0, 7.0   # nominal DAOStarFinder thresholds in units of the local rms
R_AP, R_IN, R_OUT = 4.0, 8.0, 12.0
NEAR_SAT = 30.0                  # pixels; negative-image detections were in excess out to about this distance

flags = {f.name: f.value for f in pixel}
DNU = flags["DO_NOT_USE"]
SAT = flags["SATURATED"]
HOTWARM = flags["HOT"] | flags["WARM"]

with asdf.open(cal) as af:
    r = af["roman"]
    data = np.array(r["data"])
    dq = np.array(r["dq"])
    err = np.array(r["err"], dtype=float)   # stored as float16, so limited precision

ny, nx = data.shape
bad = (~np.isfinite(data)) | ((dq & DNU) != 0)
sat = (dq & SAT) != 0
hotwarm = (dq & HOTWARM) != 0

bkg = Background2D(data, box_size=(128, 128), filter_size=(3, 3),
                   mask=bad, bkg_estimator=MedianBackground())
data_sub = data - bkg.background
rms_med = float(np.median(bkg.background_rms))
rms_map = np.array(bkg.background_rms, dtype=float)
rms_map[~np.isfinite(rms_map)] = rms_med


def run_finder(nsig):
    finder = DAOStarFinder(fwhm=FWHM, threshold=nsig * rms_map)
    return finder(data_sub, mask=bad)


src = run_finder(NSIG_LOW)
src_hi = run_finder(NSIG_HIGH)
print(f"detections at {NSIG_LOW:.0f} sigma (local): {len(src)}")
print(f"detections at {NSIG_HIGH:.0f} sigma (local): {len(src_hi)}")

xy = np.column_stack([src["x_centroid"], src["y_centroid"]])
xy_hi = np.column_stack([src_hi["x_centroid"], src_hi["y_centroid"]])
dist_hi, _ = cKDTree(xy_hi).query(xy, k=1)
det_hi = dist_hi < 1.0    # also found at the higher threshold

aps = CircularAperture(xy, r=R_AP)
ann = CircularAnnulus(xy, r_in=R_IN, r_out=R_OUT)

astats = ApertureStats(data, ann, mask=bad,
                       sigma_clip=SigmaClip(sigma=3, maxiters=5))
phot = aperture_photometry(data, aps, error=err, mask=bad)
nbad = aperture_photometry(bad.astype(float), aps)["aperture_sum"]
nsat = aperture_photometry(sat.astype(float), aps)["aperture_sum"]
nhw = aperture_photometry(hotwarm.astype(float), aps)["aperture_sum"]

net = phot["aperture_sum"] - astats.median * aps.area

d_sat_map = distance_transform_edt(~sat)
xi = np.clip(np.round(xy[:, 0]).astype(int), 0, nx - 1)
yi = np.clip(np.round(xy[:, 1]).astype(int), 0, ny - 1)
d_sat = d_sat_map[yi, xi]

# Sky coordinates from the GWCS stored in the file
with asdf.open(cal) as af:
    wcs = af["roman"]["meta"]["wcs"]
    ra, dec = wcs(xy[:, 0], xy[:, 1])

tab = Table()
tab["id"] = np.arange(len(src))
tab["x"] = xy[:, 0]
tab["y"] = xy[:, 1]
tab["ra_deg"] = ra
tab["dec_deg"] = dec
tab["net_flux_DNs"] = net
tab["flux_err_DNs"] = phot["aperture_sum_err"]   # from the err array only, ignores annulus background uncertainty
tab["peak"] = src["peak"]
tab["sharpness"] = src["sharpness"]
tab["roundness1"] = src["roundness1"]
tab["roundness2"] = src["roundness2"]
tab["n_bad"] = nbad
tab["n_sat"] = nsat
tab["n_hotwarm"] = nhw
tab["d_sat_px"] = d_sat
tab["det_7sigma"] = det_hi

rejected = (tab["n_bad"] > 0) | (tab["n_sat"] > 0) | ~np.isfinite(tab["net_flux_DNs"])
near = (~rejected) & (tab["d_sat_px"] < NEAR_SAT)
tierA = (~rejected) & (~near) & tab["det_7sigma"]
tierB = (~rejected) & (~near) & (~tab["det_7sigma"])

tier = np.full(len(tab), "rejected", dtype="U10")
tier[near] = "near_sat"
tier[tierB] = "B"
tier[tierA] = "A"
tab["tier"] = tier

print()
print("tier counts:")
for name in ["A", "B", "near_sat", "rejected"]:
    print(f"  {name:9s} {int((tier == name).sum())}")
print("  (A = no bad/saturated pixels, not near saturated, found at the higher threshold;")
print("   B = same but only found at the lower threshold)")

tab.write("outputs/catalog_v3.csv", format="ascii.csv", overwrite=True)

top = tab[tierA]
top.sort("net_flux_DNs", reverse=True)
print()
print("10 brightest tier A sources:")
for row in top[:10]:
    print(f"id={row['id']:5d} x={row['x']:7.1f} y={row['y']:7.1f} "
          f"RA={row['ra_deg']:.5f} Dec={row['dec_deg']:.5f} "
          f"flux={row['net_flux_DNs']:9.2f} +/- {row['flux_err_DNs']:.2f} DN/s")

# Overlay on the target cutout
x0, x1, y0, y1 = 604, 1004, 535, 935
cut = data[y0:y1, x0:x1]
vmin, vmax = np.nanpercentile(cut, [1, 99.5])
fig, ax = plt.subplots(figsize=(7, 7))
ax.imshow(cut, origin="lower", cmap="gray", vmin=vmin, vmax=vmax,
          extent=(x0, x1, y0, y1))
inbox = ((tab["x"] >= x0) & (tab["x"] < x1) & (tab["y"] >= y0) & (tab["y"] < y1))
for name, color in [("A", "lime"), ("B", "cyan"), ("near_sat", "orange"), ("rejected", "red")]:
    m = inbox & (tier == name)
    ax.scatter(tab["x"][m], tab["y"][m], s=60, facecolors="none",
               edgecolors=color, linewidths=0.8, label=f"{name} ({int(m.sum())})")
ax.set_xlim(x0, x1)
ax.set_ylim(y0, y1)
ax.legend(loc="upper right", fontsize=8)
ax.set_title("Catalog v3 tiers in target cutout")
ax.set_xlabel("x (pixel)")
ax.set_ylabel("y (pixel)")
fig.savefig("outputs/catalog_v3_overlay.png", dpi=150, bbox_inches="tight")
plt.show()
