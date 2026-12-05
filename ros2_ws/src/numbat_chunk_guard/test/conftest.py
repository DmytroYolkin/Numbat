"""Isolate DDS per test run: random domain, localhost-only discovery (CI runs several jobs per host)."""
import os
import random
import threading
import time

import pytest

os.environ.setdefault("ROS_DOMAIN_ID", str(random.Random(os.getpid()).randint(30, 100)))
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"


def wait_for(predicate, timeout: float = 5.0, period: float = 0.02) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(period)
    return predicate()


@pytest.fixture(scope="session")
def rclpy_session():
    import rclpy

    rclpy.init()
    yield rclpy
    rclpy.try_shutdown()


class Harness:
    """Background MultiThreadedExecutor + a test node for clients and subscribers."""

    def __init__(self, rclpy_mod):
        from rclpy.executors import MultiThreadedExecutor

        self.rclpy = rclpy_mod
        self.executor = MultiThreadedExecutor(num_threads=8)
        self.node = rclpy_mod.create_node(f"test_client_{os.getpid()}_{random.randint(0, 99999)}")
        self.nodes = [self.node]
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def add(self, node):
        self.nodes.append(node)
        self.executor.add_node(node)
        return node

    def result(self, future, timeout: float = 10.0):
        assert wait_for(future.done, timeout), "future timed out"
        return future.result()

    def close(self):
        self.executor.shutdown(timeout_sec=2)
        for n in self.nodes:
            n.destroy_node()


@pytest.fixture
def ros(rclpy_session):
    h = Harness(rclpy_session)
    yield h
    h.close()

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "config"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "vla" / "policy"))
