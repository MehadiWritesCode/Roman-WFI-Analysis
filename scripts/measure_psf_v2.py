import asdf
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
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

# Selection settings (starting guesses)
FMIN, FMAX = 100.0, 600.0   # net flux range in DN/s
ISO = 20.0                  # minimum distance to nearest other detection (pixels)
HB = 12                     # half-size of the profile stamp (25x25)
HC = 8                      # half-size of the core region that must be free of bad/saturated pixels (17x17)
HF = 7                      # half-size of the Gaussian fit stamp (15x15)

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
k = 2.0 * np.sqrt(2.0 * np.log(2.0))

radii = np.array([1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0])
fwhms, ellips, cogs, used_ids = [], [], [], []
reasons = Counter()

for row in cand:
    x0, y0 = int(round(row["x"])), int(round(row["y"]))
    if x0 - HB < 0 or y0 - HB < 0 or x0 + HB >= nx or y0 + HB >= ny:
        reasons["near_edge"] += 1
        continue
    sl = (slice(y0 - HB, y0 + HB + 1), slice(x0 - HB, x0 + HB + 1))
    big, bad_s, sat_s = data[sl], bad[sl], sat[sl]

    core = (slice(HB - HC, HB + HC + 1), slice(HB - HC, HB + HC + 1))
    if bad_s[core].any():
        reasons["bad_pixel_in_core"] += 1
        continue
    if sat_s[core].any():
        reasons["saturated_in_core"] += 1
        continue

    ring_ok = ring & ~bad_s
    if ring_ok.sum() < 20:
        reasons["too_few_background_pixels"] += 1
        continue
    _, bg, _ = sigma_clipped_stats(big[ring_ok], sigma=3)
    sub = big - bg

    stamp = sub[HB - HF:HB + HF + 1, HB - HF:HB + HF + 1]
    g0 = models.Gaussian2D(amplitude=stamp.max(), x_mean=0.0, y_mean=0.0,
                           x_stddev=1.2, y_stddev=1.2, theta=0.0)
    g = fitter(g0, fx, fy, stamp)

    sx, sy = abs(g.x_stddev.value), abs(g.y_stddev.value)
    if not (np.isfinite(sx) and np.isfinite(sy)):
        reasons["fit_not_finite"] += 1
        continue
    if not (0.5 < sx < 3.0 and 0.5 < sy < 3.0):
        reasons["fit_width_out_of_range"] += 1
        continue
    if abs(g.x_mean.value) > 2 or abs(g.y_mean.value) > 2:
        reasons["fit_center_offset"] += 1
        continue

    cx, cy = HB + g.x_mean.value, HB + g.y_mean.value
    flux = np.array([
        aperture_photometry(sub, CircularAperture((cx, cy), r=r),
                            mask=bad_s)["aperture_sum"][0]
        for r in radii
    ])
    if not flux[-1] > 0:
        reasons["nonpositive_flux"] += 1
        continue

    fwhms.append(0.5 * k * (sx + sy))
    ellips.append(1.0 - min(sx, sy) / max(sx, sy))
    cogs.append(flux / flux[-1])
    used_ids.append(int(row["id"]))
    reasons["used"] += 1

fwhms, ellips, cogs = np.array(fwhms), np.array(ellips), np.array(cogs)

print()
print("outcome counts:")
for name, n in reasons.most_common():
    print(f"  {name:28s} {n}")

if len(fwhms) > 0:
    p16, p50, p84 = np.percentile(fwhms, [16, 50, 84])
    print()
    print(f"stars used: {len(fwhms)}")
    print(f"Gaussian FWHM (pixels): median={p50:.2f}  16%={p16:.2f}  84%={p84:.2f}")
    print(f"min / max FWHM: {fwhms.min():.2f} / {fwhms.max():.2f}")
    print(f"median ellipticity (1 - b/a): {np.median(ellips):.3f}")
    print()
    print("median enclosed flux fraction (relative to r = 8 px, not total flux):")
    med = np.median(cogs, axis=0)
    for r, f in zip(radii, med):
        print(f"  r = {r:3.1f} px : {f:.3f}")

    np.savetxt("outputs/psf_stars_used.txt", np.array(used_ids), fmt="%d")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(fwhms, bins=30, color="gray")
    axes[0].axvline(np.median(fwhms), color="red")
    axes[0].set_xlabel("Gaussian FWHM (pixel)")
    axes[0].set_ylabel("number of stars")
    axes[0].set_title("FWHM of isolated clean stars")
    for c in cogs[:150]:
        axes[1].plot(radii, c, color="gray", alpha=0.15)
    axes[1].plot(radii, np.median(cogs, axis=0), color="red", lw=2)
    axes[1].set_xlabel("aperture radius (pixel)")
    axes[1].set_ylabel("flux / flux(r = 8 px)")
    axes[1].set_title("Curve of growth")
    fig.savefig("outputs/psf_check_v2.png", dpi=150, bbox_inches="tight")
    plt.show()
