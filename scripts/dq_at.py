import sys
import asdf
import numpy as np
from roman_datamodels.dqflags import pixel

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"
x, y = int(sys.argv[1]), int(sys.argv[2])

flags = {f.name: f.value for f in pixel}
with asdf.open(cal) as af:
    data = np.array(af["roman"]["data"])
    dq = np.array(af["roman"]["dq"])

print(f"data values around x={x}, y={y} (top row = higher y):")
for yy in range(y + 2, y - 3, -1):
    print(" ".join(f"{data[yy, xx]:8.2f}" for xx in range(x - 2, x + 3)))

print()
print("dq flags per pixel (non-zero only):")
for yy in range(y + 2, y - 3, -1):
    for xx in range(x - 2, x + 3):
        v = int(dq[yy, xx])
        if v:
            names = [n for n, b in flags.items() if v & b]
            print(f"({xx},{yy}) dq={v}: {', '.join(names)}")
