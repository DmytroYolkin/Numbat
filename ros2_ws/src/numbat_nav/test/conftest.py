"""Shared ROS 2 pytest fixtures for numbat_nav tests."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node


def wait_for(predicate, timeout: float = 10.0, step: float = 0.05) -> bool:
    """Poll predicate until truthy or timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return bool(predicate())


@pytest.fixture(scope="module")
def ros():
    """Spin a dedicated ROS 2 client node for service/action queries during launch tests."""
    rclpy.init()
    node = Node("numbat_nav_test_client")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    stop = threading.Event()
    thread = threading.Thread(target=_spin_loop, args=(executor, stop), daemon=True)
    thread.start()

    def result(future, timeout: float = 10.0):
        ok = wait_for(future.done, timeout=timeout, step=0.02)
        if not ok:
            raise TimeoutError(f"Future did not complete within {timeout} s")
        return future.result()

    yield SimpleNamespace(node=node, result=result)

    stop.set()
    thread.join(timeout=2.0)
    executor.shutdown()
    node.destroy_node()
    rclpy.try_shutdown()


def _spin_loop(executor: SingleThreadedExecutor, stop: threading.Event) -> None:
    while not stop.is_set() and rclpy.ok():
        executor.spin_once(timeout_sec=0.05)
