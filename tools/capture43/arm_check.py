"""Read-only arm check: clears HUPCL, reads angles / error_info / power. Sends no motion."""
import os, sys, termios, time
PORT = "/dev/ttyACM0"
fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
a = termios.tcgetattr(fd); a[2] &= ~termios.HUPCL; termios.tcsetattr(fd, termios.TCSANOW, a); os.close(fd)
fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK); hup = bool(termios.tcgetattr(fd)[2] & termios.HUPCL); os.close(fd)
print("HUPCL set:", hup)
try:
    from pymycobot import MyCobot280 as MC
except ImportError:
    from pymycobot import MyCobot as MC
mc = MC(PORT, 115200)
time.sleep(0.5)
def retry(f, n=5):
    for _ in range(n):
        try:
            v = f()
            if v not in (None, -1, []):
                return v
        except Exception as e:
            v = repr(e)
        time.sleep(0.2)
    return v
print("angles:", retry(mc.get_angles))
print("error_info:", retry(mc.get_error_information))
print("power_on:", retry(mc.is_power_on))
print("all_servo_enabled:", retry(mc.is_all_servo_enable))
