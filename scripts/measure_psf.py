import asdf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from astropy.table import Table
from astropy.stats import sigma_clipped_stats
from astropy.modeling import models, fitting
from photutils.aperture import CircularAperture, aperture_photometry
from scipy.spatial import cKDTree
from roman_datamodels.dqflags import pixel

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"
Path("outputs").mkdir(exist_ok=True)

tab = Table.read("outputs/sources.csv")

flags = {f.name: f.value for f in pixel}
DNU = flags["DO_NOT_USE"]
SAT = flags["SATURATED"]

with asdf.open(cal) as af:
    data = np.array(af["roman"]["data"])
    dq = np.array(af["roman"]["dq"])

bad = (~np.isfinite(data)) | ((dq & DNU) != 0)
sat = (dq & SAT) != 0
ny, nx = data.shape

# Selection settings (starting guesses, adjust after looking at the output)
FMIN, FMAX = 100.0, 600.0   # net flux range in DN/s
ISO = 20.0                  # minimum distance to nearest other detection (pixels)
HB = 12                     # half-size of the stamp used for profiles (25x25)
HF = 7                      # half-size of the stamp used for the Gaussian fit (15x15)

# Distance to the nearest other detection
xy = np.column_stack([tab["x"], tab["y"]])
d, _ = cKDTree(xy).query(xy, k=2)
nearest = d[:, 1]

sel = ((tab["n_bad"] == 0) & (tab["n_sat"] == 0)
       & (tab["net_flux_DNs"] >= FMIN) & (tab["net_flux_DNs"] <= FMAX)
       & (nearest > ISO))
cand = tab[sel]
print("candidate isolated stars (flux and isolation cuts):", len(cand))

fitter = fitting.LevMarLSQFitter()
gy, gx = np.mgrid[-HB:HB + 1, -HB:HB + 1]
rgrid = np.hypot(gx, gy)
ring = (rgrid >= 9) & (rgrid <= 12)
fy, fx = np.mgrid[-HF:HF + 1, -HF:HF + 1]

radii = np.array([1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0])
fwhms, ellips, cogs = [], [], []
skipped = 0

for row in cand:
    x0, y0 = int(round(row["x"])), int(round(row["y"]))
    if x0 - HB < 0 or y0 - HB < 0 or x0 + HB >= nx or y0 + HB >= ny:
        skipped += 1
        continue
    sl = (slice(y0 - HB, y0 + HB + 1), slice(x0 - HB, x0 + HB + 1))
    if bad[sl].any() or sat[sl].any():
        skipped += 1
        continue

    big = data[sl]
    _, bg, _ = sigma_clipped_stats(big[ring], sigma=3)
    sub = big - bg

    stamp = sub[HB - HF:HB + HF + 1, HB - HF:HB + HF + 1]
    g0 = models.Gaussian2D(amplitude=stamp.max(), x_mean=0.0, y_mean=0.0,
                           x_stddev=1.2, y_stddev=1.2, theta=0.0)
    g = fitter(g0, fx, fy, stamp)

    sx, sy = abs(g.x_stddev.value), abs(g.y_stddev.value)
    if not (0.5 < sx < 3.0 and 0.5 < sy < 3.0):
        skipped += 1
        continue
    if abs(g.x_mean.value) > 2 or abs(g.y_mean.value) > 2:
        skipped += 1
        continue

    k = 2.0 * np.sqrt(2.0 * np.log(2.0))
    fwhms.append(0.5 * k * (sx + sy))
    ellips.append(1.0 - min(sx, sy) / max(sx, sy))

    cx, cy = HB + g.x_mean.value, HB + g.y_mean.value
    flux = []
    for r in radii:
        ap = CircularAperture((cx, cy), r=r)
        flux.append(aperture_photometry(sub, ap)["aperture_sum"][0])
    flux = np.array(flux)
    if flux[-1] > 0:
        cogs.append(flux / flux[-1])   # normalised to the r = 8 pixel flux

fwhms = np.array(fwhms)
ellips = np.array(ellips)
cogs = np.array(cogs)

print("stars used:", len(fwhms), " skipped:", skipped)
if len(fwhms) > 0:
    p16, p50, p84 = np.percentile(fwhms, [16, 50, 84])
    print(f"Gaussian FWHM (pixels): median={p50:.2f}  16%={p16:.2f}  84%={p84:.2f}")
    print(f"median ellipticity (1 - b/a): {np.median(ellips):.3f}")
    print()
    print("median enclosed flux fraction (relative to r = 8 px, not total flux):")
    med = np.median(cogs, axis=0)
    for r, f in zip(radii, med):
        print(f"  r = {r:3.1f} px : {f:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(fwhms, bins=30, color="gray")
    axes[0].axvline(np.median(fwhms), color="red")
    axes[0].set_xlabel("Gaussian FWHM (pixel)")
    axes[0].set_ylabel("number of stars")
    axes[0].set_title("FWHM of isolated clean stars")
    for c in cogs[:100]:
        axes[1].plot(radii, c, color="gray", alpha=0.15)
    axes[1].plot(radii, np.median(cogs, axis=0), color="red", lw=2)
    axes[1].set_xlabel("aperture radius (pixel)")
    axes[1].set_ylabel("flux / flux(r = 8 px)")
    axes[1].set_title("Curve of growth")
    fig.savefig("outputs/psf_check.png", dpi=150, bbox_inches="tight")
    plt.show()
