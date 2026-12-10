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
rms_med = float(np.median(bkg.background_rms))

# Local noise map, with any non-finite values replaced by the median
rms_map = np.array(bkg.background_rms, dtype=float)
rms_map[~np.isfinite(rms_map)] = rms_med

print("median background rms (DN/s):", rms_med)
print("background rms map: min=%.3f  median=%.3f  max=%.3f"
      % (rms_map.min(), np.median(rms_map), rms_map.max()))


def detect(img, threshold):
    finder = DAOStarFinder(fwhm=FWHM, threshold=threshold)
    return finder(img, mask=bad)


def summarize(s):
    if s is None:
        return 0, 0, np.nan, np.nan
    # Rough box around the bright nebula (lower right of the full image),
    # limits read off the first plot by eye, so approximate.
    in_box = (s["x_centroid"] > 2500) & (s["y_centroid"] < 1600)
    return (len(s), int(in_box.sum()),
            float(np.median(s["sharpness"])), float(np.median(s["roundness1"])))


for label, make_thr in [("constant", lambda n: n * rms_med),
                        ("local   ", lambda n: n * rms_map)]:
    print()
    print(f"threshold mode: {label}")
    print(f"{'nsigma':>6s} {'pos':>7s} {'neg':>7s} {'neg/pos%':>9s} "
          f"{'pos_box':>8s} {'neg_box':>8s} {'sharp_pos':>10s} {'sharp_neg':>10s}")
    for nsig in [3.0, 5.0, 7.0, 10.0]:
        try:
            pos = detect(data_sub, make_thr(nsig))
            neg = detect(-data_sub, make_thr(nsig))
        except Exception as e:
            print(f"{nsig:6.1f}  failed: {type(e).__name__}: {e}")
            continue
        p_tot, p_box, p_sh, _ = summarize(pos)
        n_tot, n_box, n_sh, _ = summarize(neg)
        ratio = 100.0 * n_tot / p_tot if p_tot else np.nan
        print(f"{nsig:6.1f} {p_tot:7d} {n_tot:7d} {ratio:9.1f} "
              f"{p_box:8d} {n_box:8d} {p_sh:10.2f} {n_sh:10.2f}")

print()
print("neg = detections in the negated image (noise-like peaks, plus real dips such as dark dust lanes).")
print("sharp_* = median DAOStarFinder sharpness of the positive / negative detections.")
