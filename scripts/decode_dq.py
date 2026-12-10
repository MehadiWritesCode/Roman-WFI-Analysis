import asdf
import numpy as np
from collections import Counter
from roman_datamodels.dqflags import pixel

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"

with asdf.open(cal) as af:
    dq = np.array(af["roman"]["dq"])

print("total pixels:", dq.size)
print("pixels with dq != 0:", int((dq != 0).sum()))
print()

# Count how many pixels carry each flag bit
rows = []
for flag in pixel:
    n = int(((dq & flag.value) != 0).sum())
    if n > 0:
        rows.append((flag.name, flag.value, n))

rows.sort(key=lambda t: -t[2])
print(f"{'flag':28s} {'value':>12s} {'pixels':>10s}")
for name, value, n in rows:
    print(f"{name:28s} {value:12d} {n:10d}")

# Most common unique dq values
print()
print("most common dq values:")
for v, n in Counter(dq[dq != 0].tolist()).most_common(8):
    print(v, n)
