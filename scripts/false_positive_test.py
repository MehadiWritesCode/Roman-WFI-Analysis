import asdf
import numpy as np
from photutils.background import Background2D, MedianBackground
from photutils.detection import DAOStarFinder
from roman_datamodels.dqflags import pixel

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"

FWHM = 1.4   # pixels, from measure_psf_v2.py

flags = {f.name: f.value for f in pixel}
DNU = flags["DO_NOT_USE"]

with asdf.open(cal) as af:
    data = np.array(af["roman"]["data"])
    dq = np.array(af["roman"]["dq"])

bad = (~np.isfinite(data)) | ((dq & DNU) != 0)

bkg = Background2D(data, box_size=(128, 128), filter_size=(3, 3),
                   mask=bad, bkg_estimator=MedianBackground())
data_sub = data - bkg.background
rms = float(np.median(bkg.background_rms))
print("median background rms (DN/s):", rms)


def detect(img, nsigma):
    finder = DAOStarFinder(fwhm=FWHM, threshold=nsigma * rms)
    s = finder(img, mask=bad)
    if s is None:
        return 0, 0
    # Rough box around the bright nebula (lower right of the full image).
    # The limits are read off the first plot by eye, so treat them as approximate.
    in_box = (s["x_centroid"] > 2500) & (s["y_centroid"] < 1600)
    return len(s), int(in_box.sum())


print()
print(f"{'nsigma':>6s} {'pos_total':>10s} {'neg_total':>10s} {'pos_box':>8s} {'neg_box':>8s}")
for nsig in [3.0, 5.0, 7.0, 10.0]:
    p_tot, p_box = detect(data_sub, nsig)
    n_tot, n_box = detect(-data_sub, nsig)
    print(f"{nsig:6.1f} {p_tot:10d} {n_tot:10d} {p_box:8d} {n_box:8d}")

print()
print("neg_* columns count detections in the negated image, i.e. noise-like peaks.")
