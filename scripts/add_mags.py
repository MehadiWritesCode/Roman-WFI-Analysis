import asdf
import numpy as np
import matplotlib.pyplot as plt
from astropy.table import Table

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"

# Catalog positions to look up (x, y in pixels), e.g. sources seen in earlier runs
LOOKUP = [(1061.5, 3487.6)]

with asdf.open(cal) as af:
    ph = af["roman"]["meta"]["photometry"]
    conv = float(ph["conversion_megajanskys"])            # (MJy/sr) per (DN/s)
    conv_unc = float(ph["conversion_megajanskys_uncertainty"])
    pix_area = float(ph["pixel_area"])                   # steradian per pixel

print("conversion_megajanskys:", conv)
print("relative uncertainty of conversion: %.1f%%" % (100 * conv_unc / conv))
print("pixel_area (sr):", pix_area)

tab = Table.read("outputs/catalog_v3.csv")

# (DN/s) * (MJy/sr per DN/s) * (sr) = MJy summed over the aperture
f_mjy = np.array(tab["net_flux_DNs"], dtype=float) * conv * pix_area
f_jy = f_mjy * 1e6

with np.errstate(divide="ignore", invalid="ignore"):
    mag = np.where(f_jy > 0, -2.5 * np.log10(f_jy / 3631.0), np.nan)   # AB zero point: 3631 Jy
    mag_err = np.where(np.array(tab["net_flux_DNs"]) > 0,
                       1.0857 * np.array(tab["flux_err_DNs"]) / np.array(tab["net_flux_DNs"]),
                       np.nan)

tab["flux_Jy_r4"] = f_jy
tab["mag_AB_r4_uncorrected"] = mag
tab["mag_err_from_err_array"] = mag_err
tab.write("outputs/catalog_v3_mag.csv", format="ascii.csv", overwrite=True)

# Magnitude shift implied by the conversion uncertainty alone
print("magnitude shift from conversion uncertainty alone: %.3f mag" % (1.0857 * conv_unc / conv))

tier = np.array(tab["tier"]).astype(str)
for name in ["A", "B"]:
    m = mag[(tier == name) & np.isfinite(mag)]
    print(f"tier {name}: n={len(m)}  mag range {m.min():.2f} to {m.max():.2f}  median {np.median(m):.2f}")

# Brightest tier A sources
idxA = np.flatnonzero((tier == "A") & np.isfinite(mag))
order = idxA[np.argsort(mag[idxA])][:10]
print()
print("10 brightest tier A sources (provisional AB mag, r = 4 px aperture, no aperture correction):")
for i in order:
    print(f"id={int(tab['id'][i]):5d} x={tab['x'][i]:7.1f} y={tab['y'][i]:7.1f} "
          f"mag={mag[i]:6.2f}  flux={f_jy[i] * 1e6:9.2f} uJy")

# Where do the counts peak? A rough indicator only, not a measured completeness limit
sel = ((tier == "A") | (tier == "B")) & np.isfinite(mag)
bins = np.arange(np.floor(np.nanmin(mag[sel])), np.ceil(np.nanmax(mag[sel])) + 0.5, 0.5)
counts, _ = np.histogram(mag[sel], bins=bins)
peak = np.argmax(counts)
print()
print("histogram peak (tier A + B): %.2f to %.2f mag, %d sources"
      % (bins[peak], bins[peak + 1], counts[peak]))

# Look up specific positions
print()
for lx, ly in LOOKUP:
    d = np.hypot(np.array(tab["x"]) - lx, np.array(tab["y"]) - ly)
    i = int(np.argmin(d))
    if d[i] < 5:
        print(f"near ({lx}, {ly}): id={int(tab['id'][i])} tier={tier[i]} "
              f"n_bad={tab['n_bad'][i]:.0f} n_sat={tab['n_sat'][i]:.0f} "
              f"d_sat={tab['d_sat_px'][i]:.1f}")
    else:
        print(f"no catalog source within 5 px of ({lx}, {ly})")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist([mag[(tier == "A") & np.isfinite(mag)], mag[(tier == "B") & np.isfinite(mag)]],
             bins=bins, stacked=True, color=["gray", "tab:cyan"], label=["tier A", "tier B"])
axes[0].set_xlabel("provisional AB magnitude (r = 4 px, uncorrected)")
axes[0].set_ylabel("number of sources")
axes[0].set_title("Magnitude distribution")
axes[0].legend()

mA = (tier == "A")
axes[1].scatter(tab["ra_deg"][mA], tab["dec_deg"][mA], s=1, color="black")
axes[1].invert_xaxis()
axes[1].set_xlabel("RA (deg)")
axes[1].set_ylabel("Dec (deg)")
axes[1].set_title("Tier A sources on the sky")
fig.savefig("outputs/mag_hist.png", dpi=150, bbox_inches="tight")
plt.show()
