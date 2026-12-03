"""Fake `tegrastats` for laptops and CI: prints JetPack-6 Orin Nano style lines (synthetic values).

  fake_tegrastats --interval 100 --profile load      # same CLI shape as tegrastats
  fake_tegrastats --replay saved_tegrastats.log      # replay a real log in a loop

Used as the tegrastats command of numbat_bench (--tegrastats-cmd) and of the metrics node (#69).
Profiles: idle (≈ 4.5 W), load (≈ 9.5 W, GPU ≈ 90 %), ramp (idle → load over 30 s, repeating).
"""
from __future__ import annotations

import argparse
import itertools
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

PROFILES = {
    #        cpu %, gpu %, ram MB, vdd_in mW, temp C
    "idle": (3.0, 0.0, 2860, 4500, 47.5),
    "load": (40.0, 90.0, 3420, 9500, 52.0),
}


def line(profile: str, t: float, rng: random.Random, total_ram_mb: int = 7620) -> str:
    if profile == "ramp":
        f = (math.sin(2 * math.pi * t / 30.0 - math.pi / 2) + 1) / 2
        a, b = PROFILES["idle"], PROFILES["load"]
        cpu, gpu, ram, power, temp = (x + f * (y - x) for x, y in zip(a, b))
    else:
        cpu, gpu, ram, power, temp = PROFILES[profile]

    def j(v: float, spread: float) -> float:
        return max(0.0, v + rng.uniform(-spread, spread))

    cores = ",".join(f"{int(j(cpu, 5))}%@1510" for _ in range(4)) + ",off,off"
    p_in = int(j(power, 300))
    p_cpu_gpu = int(max(300, (p_in - 4000) * 0.75 + 450))
    stamp = datetime.now().strftime("%m-%d-%Y %H:%M:%S")
    return (f"{stamp} RAM {int(j(ram, 20))}/{total_ram_mb}MB (lfb 4x4MB) SWAP 0/3810MB (cached 0MB) "
            f"CPU [{cores}] EMC_FREQ {int(j(gpu / 2.5, 2))}%@2133 GR3D_FREQ {int(min(99, j(gpu, 4)))}%@[624] "
            f"cpu@{j(temp, 0.4):.1f}C soc2@{j(temp - 1.5, 0.4):.1f}C soc0@{j(temp - 1.2, 0.4):.1f}C "
            f"gpu@{j(temp + 0.5, 0.4):.1f}C tj@{j(temp + 0.5, 0.4):.1f}C soc1@{j(temp - 1.8, 0.4):.1f}C "
            f"VDD_IN {p_in}mW/{p_in}mW VDD_CPU_GPU_CV {p_cpu_gpu}mW/{p_cpu_gpu}mW VDD_SOC 1450mW/1450mW")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fake_tegrastats", description=__doc__.splitlines()[0])
    p.add_argument("--interval", type=int, default=1000, help="ms between lines (tegrastats default 1000)")
    p.add_argument("--profile", choices=[*PROFILES, "ramp"], default="idle")
    p.add_argument("--replay", type=Path, help="replay lines of a saved tegrastats log (loops)")
    p.add_argument("--count", type=int, default=0, help="stop after N lines (0 = run until killed)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    rng = random.Random(a.seed)
    replay = [ln for ln in a.replay.read_text().splitlines() if "RAM " in ln] if a.replay else None
    t0 = time.monotonic()
    for i in itertools.count():
        if a.count and i >= a.count:
            break
        out = replay[i % len(replay)] if replay else line(a.profile, time.monotonic() - t0, rng)
        try:
            print(out, flush=True)
        except BrokenPipeError:
            return 0
        if not (a.count and i + 1 >= a.count):
            time.sleep(a.interval / 1000.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
