"""Conda-side client for the system-Python Gazebo ROS bridge."""

from __future__ import annotations

from contextlib import ExitStack
import math
import socket
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from .protocol import receive_packet, request, require_response, send_packet


class GazeboBridgeClient:
    def __init__(self, socket_path: str | Path, timeout: float = 10.0):
        self.socket_path = str(socket_path)
        self.timeout = float(timeout)
        self._socket: socket.socket | None = None

    def connect(self, wait_seconds: float = 30.0) -> dict:
        wait_seconds = float(wait_seconds)
        if not math.isfinite(wait_seconds) or wait_seconds <= 0:
            raise ValueError("wait_seconds must be finite and positive")
        self.close()
        deadline = time.monotonic() + wait_seconds
        last_error: OSError | None = None
        while (remaining := deadline - time.monotonic()) > 0:
            with ExitStack() as cleanup:
                self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                cleanup.callback(self.close)
                self._socket.settimeout(min(self.timeout, remaining))
                try:
                    self._socket.connect(self.socket_path)
                except (FileNotFoundError, ConnectionRefusedError) as exc:
                    # The launcher may not have created/listened on its socket yet.
                    last_error = exc
                else:
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError(
                                "Gazebo bridge connected but camera and PX4 odometry did not become ready"
                            )
                        self._socket.settimeout(min(self.timeout, remaining))
                        status = self.ping()
                        if status["ready"]:
                            self._socket.settimeout(self.timeout)
                            cleanup.pop_all()
                            return status
                        time.sleep(min(0.2, max(0., deadline - time.monotonic())))
            time.sleep(min(0.1, max(0., deadline - time.monotonic())))
        raise ConnectionError(
            f"Gazebo bridge did not appear at {self.socket_path}"
        ) from last_error

    @property
    def connected(self) -> bool:
        return self._socket is not None

    def _call(self, command: str, **values) -> dict:
        if self._socket is None:
            raise ConnectionError("Gazebo bridge client is not connected")
        send_packet(self._socket, request(command, **values))
        return require_response(receive_packet(self._socket))

    def ping(self) -> dict:
        return self._call("ping")

    def snapshot(self, after_sequence: int = -1, timeout: float | None = None,
                 *, after_image_ns: int = -1) -> dict:
        return self._call(
            "snapshot",
            after_sequence=int(after_sequence),
            timeout=float(self.timeout if timeout is None else timeout),
            after_image_ns=int(after_image_ns),
        )["snapshot"]

    def action(self, values: Iterable[float]) -> dict:
        action = np.asarray(values, dtype=np.float64)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("action must be a finite four-vector")
        return self._call("action", action=action.tolist())["command"]

    def hold(self) -> dict:
        return self._call("hold")["command"]

    def set_paused(self, paused: bool) -> None:
        self._call("pause", paused=bool(paused))

    def begin_stepping(self) -> list[dict]:
        return self._call("begin_stepping")["snapshots"]

    def end_stepping(self) -> None:
        self._call("end_stepping")

    def advance(self, action: np.ndarray) -> dict:
        return self._call("advance", action=action.tolist())

    def reset(
        self,
        position_ned: Iterable[float],
        yaw: float = 0.0,
        *,
        look_at_target: bool = True,
        scenario: dict | None = None,
    ) -> dict:
        position = np.asarray(position_ned, dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("reset position must be a finite NED three-vector")
        values = dict(position=position.tolist(), yaw=float(yaw), look_at_target=bool(look_at_target))
        if scenario is not None:
            values["scenario"] = scenario
        return self._call("reset", **values)["command"]

    def close(self) -> None:
        if self._socket is not None:
            connection = self._socket
            self._socket = None
            connection.close()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.close()
