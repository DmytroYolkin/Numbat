"""Live, read-only display: current joint angles vs carry pose. Sends no motion. Ctrl-C to stop."""
import os, termios, time
PORT = "/dev/ttyACM0"
CARRY = [10.0, 30.9, -62.1, -91.4, -15.9, -90.0]
TOL = 5.0
NAMES = ["J1 base swivel", "J2 shoulder", "J3 elbow", "J4 wrist bend", "J5 wrist turn", "J6 gripper turn"]
fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
a = termios.tcgetattr(fd); a[2] &= ~termios.HUPCL; termios.tcsetattr(fd, termios.TCSANOW, a); os.close(fd)
try:
    from pymycobot import MyCobot280 as MC
except ImportError:
    from pymycobot import MyCobot as MC
mc = MC(PORT, 115200)
time.sleep(0.5)
while True:
    ang = mc.get_angles()
    if not isinstance(ang, list) or len(ang) != 6:
        time.sleep(0.2); continue
    lines = ["\033[2J\033[H  ARM vs CARRY POSE  (read-only, Ctrl-C to quit)", ""]
    ok_all = True
    for n, cur, tgt in zip(NAMES, ang, CARRY):
        d = tgt - cur
        ok = abs(d) <= TOL
        ok_all &= ok
        status = "  OK" if ok else f"  move {d:+7.1f} deg"
        lines.append(f"  {n:16s} now {cur:7.1f}   target {tgt:7.1f}{status}")
    lines += ["", "  >>> ALL OK - hold still and tell Claude 'folded' <<<" if ok_all else "  Fix the first joint that is not OK, one at a time."]
    print("\n".join(lines), flush=True)
    time.sleep(0.5)
