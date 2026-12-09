"""Lock the arm where it is: read angles, check limits, command those same angles slowly (servos on)."""
import os, sys, termios, time
PORT = "/dev/ttyACM0"
LIM = [165, 165, 165, 165, 160, 179]   # J5 kept <= 160 (error_info 5 above that)
fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
a = termios.tcgetattr(fd); a[2] &= ~termios.HUPCL; termios.tcsetattr(fd, termios.TCSANOW, a); os.close(fd)
try:
    from pymycobot import MyCobot280 as MC
except ImportError:
    from pymycobot import MyCobot as MC
mc = MC(PORT, 115200)
time.sleep(0.5)
def angles():
    for _ in range(10):
        v = mc.get_angles()
        if isinstance(v, list) and len(v) == 6:
            return v
        time.sleep(0.2)
    sys.exit("could not read angles; NOT locking")
before = angles()
err = mc.get_error_information()
print("before:", before, "error_info:", err)
if err not in (0, None):
    sys.exit("error_info != 0; NOT locking")
for i, (v, l) in enumerate(zip(before, LIM)):
    if abs(v) > l:
        sys.exit(f"J{i+1}={v} outside +-{l}; NOT locking")
mc.send_angles(before, 10)
time.sleep(3.0)
after = angles()
print("after: ", after, "error_info:", mc.get_error_information())
print("max drift deg:", round(max(abs(x - y) for x, y in zip(before, after)), 1))
