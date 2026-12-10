import asdf
import numpy as np

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"

with asdf.open(cal) as af:
    r = af["roman"]
    flux_status = r["meta"]["cal_step"]["flux"]
    scale = r["meta"]["photometry"]["conversion_megajanskys"]
    data = np.array(r["data"])

print("cal_step.flux:", flux_status)
print("conversion_megajanskys:", scale)

if flux_status == "COMPLETE":
    unit = "MJy/sr"
    data_mjysr = data
else:
    unit = "DN/s"
    data_mjysr = data * scale  # same operation the flux step would apply

print("data unit as stored:", unit)
print("median as stored:", np.nanmedian(data))
print("median in MJy/sr:", np.nanmedian(data_mjysr))
