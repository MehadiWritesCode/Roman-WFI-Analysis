import asdf
import numpy as np

cal = "data/asdf/r0105901001001001002_0002_wfi01_f062_cal.asdf"

target_ra, target_dec = 159.49, -58.56

with asdf.open(cal) as af:
    r = af["roman"]
    wcs = r["meta"]["wcs"]
    ny, nx = r["data"].shape

    # Print the schema description of the data array (to confirm units)
    try:
        print("data description:", af.schema_info("description", "roman.data"))
    except Exception as e:
        print("schema_info failed:", e)

    # Pixel to sky for center and corners (x, y order)
    pts = {
        "center": (nx / 2, ny / 2),
        "lower-left": (0, 0),
        "lower-right": (nx - 1, 0),
        "upper-left": (0, ny - 1),
        "upper-right": (nx - 1, ny - 1),
    }
    for name, (x, y) in pts.items():
        ra, dec = wcs(x, y)
        print(f"{name:12s} x={x:7.1f} y={y:7.1f} -> RA={ra:.5f} Dec={dec:.5f}")

    # Sky to pixel for the target position
    tx, ty = wcs.invert(target_ra, target_dec)
    print()
    print(f"target RA={target_ra}, Dec={target_dec} -> x={tx:.1f}, y={ty:.1f}")
    inside = (0 <= tx < nx) and (0 <= ty < ny)
    print("target inside this detector image:", inside)
