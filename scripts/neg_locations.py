import asdf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import distance_transform_edt
from photutils.background import Background2D, MedianBackground
from photutils.detection import DAOStarFinder
from roman_datamodels.dqflags import pixel

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"
Path("outputs").mkdir(exist_ok=True)

FWHM = 1.4          # pixels, from measure_psf_v2.py
NEAR_SAT = 30.0     # pixels, same starting guess as before
NEAR_BAD = 3.0      # pixels

flags = {f.name: f.value for f in pixel}
DNU = flags["DO_NOT_USE"]
SAT = flags["SATURATED"]

with asdf.open(cal) as af:
    data = np.array(af["roman"]["data"])
    dq = np.array(af["roman"]["dq"])

ny, nx = data.shape
bad = (~np.isfinite(data)) | ((dq & DNU) != 0)
sat = (dq & SAT) != 0

bkg = Background2D(data, box_size=(128, 128), filter_size=(3, 3),
                   mask=bad, bkg_estimator=MedianBackground())
data_sub = data - bkg.background
rms_med = float(np.median(bkg.background_rms))
rms_map = np.array(bkg.background_rms, dtype=float)
rms_map[~np.isfinite(rms_map)] = rms_med

# Distance (pixels) from every pixel to the nearest saturated / bad pixel
d_sat = distance_transform_edt(~sat)
d_bad = distance_transform_edt(~bad)


def detect(img, nsig):
    finder = DAOStarFinder(fwhm=FWHM, threshold=nsig * rms_map)
    return finder(img, mask=bad)


def sample(dmap, s):
    xi = np.clip(np.round(s["x_centroid"]).astype(int), 0, nx - 1)
    yi = np.clip(np.round(s["y_centroid"]).astype(int), 0, ny - 1)
    return dmap[yi, xi]


sets = {}
for nsig in (5.0, 10.0):
    sets[f"pos_{int(nsig)}sigma"] = detect(data_sub, nsig)
    sets[f"neg_{int(nsig)}sigma"] = detect(-data_sub, nsig)

# Baseline: random good pixels
rng = np.random.default_rng(0)
good_idx = np.flatnonzero(~bad.ravel())
pick = rng.choice(good_idx, size=50000, replace=False)
base_sat = float((d_sat.ravel()[pick] < NEAR_SAT).mean())
base_bad = float((d_bad.ravel()[pick] < NEAR_BAD).mean())

print(f"{'set':14s} {'N':>6s} {'frac<%.0fpx of sat' % NEAR_SAT:>20s} "
      f"{'frac<%.0fpx of bad' % NEAR_BAD:>20s}")
print(f"{'random pixels':14s} {50000:6d} {base_sat:20.3f} {base_bad:20.3f}")
for name, s in sets.items():
    if s is None or len(s) == 0:
        print(f"{name:14s} {0:6d}")
        continue
    fs = float((sample(d_sat, s) < NEAR_SAT).mean())
    fb = float((sample(d_bad, s) < NEAR_BAD).mean())
    print(f"{name:14s} {len(s):6d} {fs:20.3f} {fb:20.3f}")

# Map of negative detections on the full image
vmin, vmax = np.nanpercentile(data, [1, 99])
fig, ax = plt.subplots(figsize=(9, 9))
ax.imshow(data, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
n5 = sets["neg_5sigma"]
n10 = sets["neg_10sigma"]
if n5 is not None:
    ax.scatter(n5["x_centroid"], n5["y_centroid"], s=6, c="orange",
               label=f"negative, 5 sigma ({len(n5)})")
if n10 is not None:
    ax.scatter(n10["x_centroid"], n10["y_centroid"], s=14, c="red",
               label=f"negative, 10 sigma ({len(n10)})")
ax.legend(loc="upper right", fontsize=8)
ax.set_title("Detections in the negated image (local threshold)")
ax.set_xlabel("x (pixel)")
ax.set_ylabel("y (pixel)")
fig.savefig("outputs/neg_detections.png", dpi=150, bbox_inches="tight")
plt.show()
