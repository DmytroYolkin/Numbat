"""Release all arm servos (arm goes limp). Clears HUPCL first so closing does not reset the board."""
import os, termios, time
PORT = "/dev/ttyACM0"
fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
a = termios.tcgetattr(fd); a[2] &= ~termios.HUPCL; termios.tcsetattr(fd, termios.TCSANOW, a); os.close(fd)
try:
    from pymycobot import MyCobot280 as MC
except ImportError:
    from pymycobot import MyCobot as MC
mc = MC(PORT, 115200)
time.sleep(0.5)
mc.release_all_servos()
time.sleep(1.0)
print("released; all_servo_enabled:", mc.is_all_servo_enable(), "error_info:", mc.get_error_information())
