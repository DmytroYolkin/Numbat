"""One backend owns serial; radians/normalized gripper at the driver boundary."""
import math


class MockSerial:
    is_mock = True

    def __init__(self):
        self.angles = [0.0] * 6
        self.gripper = 1.0
        self.commands = []
        self.stops = 0

    def read(self):
        return list(self.angles), self.gripper

    def command(self, angles, gripper, speed):
        self.angles, self.gripper = list(angles), gripper
        self.commands.append((list(angles), gripper, speed))

    def stop(self):
        self.stops += 1

    def close(self):
        pass


class PymycobotSerial:
    is_mock = False

    def __init__(self, port, baud=115200, client=None, *, gripper_open_value=None, gripper_closed_value=None):
        if not isinstance(port, str) or not port.strip() or port == "TBD":
            raise ValueError("A measured serial port is required")
        endpoints = (gripper_open_value, gripper_closed_value)
        if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 100 for v in endpoints) or endpoints[0] == endpoints[1]:
            raise ValueError("Measured, distinct open/closed gripper values in 0..100 are required")
        self.open_value, self.closed_value = endpoints
        if client is None:
            from pymycobot import MyCobot280
            client = MyCobot280(port, baudrate=baud, timeout=0.1)
        self.client = client

    def read(self):
        angles, gripper = self.client.get_angles(), self.client.get_gripper_value()
        if not isinstance(angles, (tuple, list)) or len(angles) != 6:
            raise RuntimeError("Invalid/missing arm joint feedback")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in angles):
            raise RuntimeError("Non-finite arm feedback")
        if isinstance(gripper, bool) or not isinstance(gripper, (int, float)) or not math.isfinite(gripper) or not 0 <= gripper <= 100:
            raise RuntimeError("Invalid/missing gripper feedback")
        normalized = (gripper - self.closed_value) / (self.open_value - self.closed_value)
        if not 0 <= normalized <= 1:
            raise RuntimeError("Gripper feedback outside calibrated endpoints")
        return [math.radians(v) for v in angles], normalized

    def command(self, angles, gripper, speed):
        self.client.send_angles([math.degrees(v) for v in angles], speed)
        value = self.closed_value + gripper * (self.open_value - self.closed_value)
        self.client.set_gripper_value(round(value), speed)

    def stop(self):
        try:
            self.client.stop()
        finally:
            self.client.gripper_stop()

    def close(self):
        self.client.close()
