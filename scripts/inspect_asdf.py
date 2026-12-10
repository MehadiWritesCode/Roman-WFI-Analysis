import asdf
from pathlib import Path

for f in sorted(Path("data/asdf").glob("*.asdf")):
    print("=" * 60)
    print(f.name, f.stat().st_size // 1024, "KB")
    with asdf.open(f) as af:
        af.info(max_rows=40)
