"""Write N incompressible colour (rgb8 PNG) + depth (16-bit PNG) frames: worst case for zstd (#111)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out, n = Path(sys.argv[1]), int(sys.argv[2])
(out / "color").mkdir(parents=True, exist_ok=True)
(out / "depth").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(111)
for i in range(n):
    Image.fromarray(rng.integers(0, 256, (400, 640, 3), dtype=np.uint8)).save(out / "color" / f"{i:04d}.png", compress_level=0)
    Image.fromarray(rng.integers(300, 4000, (400, 640), dtype=np.uint16)).save(out / "depth" / f"{i:04d}.png", compress_level=0)
