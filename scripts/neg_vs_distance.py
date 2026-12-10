import asdf
import numpy as np
from scipy.ndimage import distance_transform_edt
from photutils.background import Background2D, MedianBackground
from photutils.detection import DAOStarFinder
from roman_datamodels.dqflags import pixel

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"

FWHM = 1.4   # pixels, from measure_psf_v2.py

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

d_sat = distance_transform_edt(~sat)


def detect(img, nsig):
    finder = DAOStarFinder(fwhm=FWHM, threshold=nsig * rms_map)
    return finder(img, mask=bad)


def dist_at(s):
    xi = np.clip(np.round(s["x_centroid"]).astype(int), 0, nx - 1)
    yi = np.clip(np.round(s["y_centroid"]).astype(int), 0, ny - 1)
    return d_sat[yi, xi]


edges = np.array([0, 5, 10, 20, 30, 50, 100, 1e9])
labels = ["0-5", "5-10", "10-20", "20-30", "30-50", "50-100", ">=100"]

# Baseline: how the good pixels are distributed in distance to the nearest saturated pixel
rng = np.random.default_rng(0)
good_idx = np.flatnonzero(~bad.ravel())
pick = rng.choice(good_idx, size=200000, replace=False)
base_h, _ = np.histogram(d_sat.ravel()[pick], bins=edges)
base_f = base_h / base_h.sum()

sets = {
    "pos5": detect(data_sub, 5.0),
    "neg5": detect(-data_sub, 5.0),
    "neg10": detect(-data_sub, 10.0),
}
hists = {}
for name, s in sets.items():
    h, _ = np.histogram(dist_at(s), bins=edges)
    hists[name] = h

print("distance to nearest saturated pixel (px).")
print("Each cell: N detections (ratio = observed fraction / fraction of random good pixels)")
print()
header = f"{'bin (px)':>8s} {'random%':>8s}"
for name in sets:
    header += f" {name + ' N (ratio)':>18s}"
print(header)
for i, lab in enumerate(labels):
    line = f"{lab:>8s} {100 * base_f[i]:8.1f}"
    for name in sets:
        h = hists[name]
        frac = h[i] / h.sum()
        ratio = frac / base_f[i] if base_f[i] > 0 else np.nan
        line += f" {h[i]:9d} ({ratio:5.2f})"
    print(line)
