"""UDP client for the SCR server robot of TORCS.

SCR protocol manual: https://arxiv.org/abs/1304.1672
Client adapted from https://github.com/ugo-nama-kun/gym_torcs
"""

from __future__ import annotations

import logging
import select
import socket
import sys
import time
from dataclasses import dataclass

from gym_torcs.constants import TRACK_SENSOR_ANGLES

BUFFER_SIZE = 65535  # Enough for any IPv4 UDP datagram.
HANDSHAKE_RETRY_DELAY = 0.01
IP_RECVERR = getattr(socket, "IP_RECVERR", 11) if sys.platform == "linux" else None

logger = logging.getLogger(__name__)

Sensors = dict[str, float | list[float]]


@dataclass(slots=True)
class Action:
    steer: float = 0.0
    accel: float = 0.0
    brake: float = 0.0
    gear: int = 1

    def encode(self) -> bytes:
        return (
            f"(accel {self.accel:.3f})(brake {self.brake:.3f})(clutch 0.000)"
            f"(gear {self.gear})(steer {self.steer:.3f})"
            f"(focus -90 -45 0 45 90)(meta 0)"
        ).encode()


def parse_sensors(message: str) -> Sensors:
    """Parse a message like ``(angle 0.01)(track 7.3 8.1 ...)``."""
    sensors: Sensors = {}
    for item in message.strip("\x00 \t\r\n").strip("()").split(")("):
        parts = item.split()
        if len(parts) == 2:
            sensors[parts[0]] = float(parts[1])
        elif len(parts) > 2:
            sensors[parts[0]] = list(map(float, parts[1:]))
    return sensors


class TorcsClient:
    def __init__(self, host: str, port: int, socket_timeout: float = 2.0) -> None:
        self.address = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(socket_timeout)
        self.socket_timeout = socket_timeout
        self.stale_messages = 0

    def connect(self, timeout: float) -> None:
        angles = " ".join(str(a) for a in TRACK_SENSOR_ANGLES)
        handshake = f"SCR(init {angles})".encode()

        # IP_RECVERR lets us retry a refused handshake immediately. Guessing
        # with a short timeout risks TORCS reading a duplicate as the first action.
        if IP_RECVERR is not None:
            self.sock.setsockopt(socket.IPPROTO_IP, IP_RECVERR, 1)
        try:
            deadline = time.monotonic() + timeout
            while (remaining := deadline - time.monotonic()) > 0:
                try:
                    self.sock.sendto(handshake, self.address)
                    data = self._recv(remaining)
                except ConnectionRefusedError:
                    time.sleep(HANDSHAKE_RETRY_DELAY)
                    continue
                except socket.timeout:
                    continue
                if b"***identified***" in data:
                    return
        finally:
            if IP_RECVERR is not None:
                self.sock.setsockopt(socket.IPPROTO_IP, IP_RECVERR, 0)

        raise TimeoutError(f"No SCR server answered on {self.address[0]}:{self.address[1]}.")

    def receive(self, timeout: float, keepalive: Action | None = None) -> Sensors:
        """Wait for the next sensor message.

        While the race is still loading, TORCS gives up on clients that stay
        silent. Passing ``keepalive`` resends that action on every socket timeout.
        """
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                data = self._recv(remaining)
            except socket.timeout:
                if keepalive is not None and time.monotonic() < deadline:
                    self.send(keepalive)
                continue

            message = self._newest(data).decode(errors="replace")
            if "***shutdown***" in message or "***restart***" in message:
                raise ConnectionError(message.strip("\x00 "))
            if message and "***identified***" not in message:
                return parse_sensors(message)

        raise TimeoutError(f"No sensor data from {self.address[0]}:{self.address[1]}.")

    def _recv(self, remaining: float) -> bytes:
        # A final socket timeout must not extend the caller's deadline.
        if remaining < self.socket_timeout and not self._readable(remaining):
            raise TimeoutError
        return self.sock.recv(BUFFER_SIZE)

    def _readable(self, timeout: float) -> bool:
        return bool(select.select([self.sock], [], [], timeout)[0])

    def _newest(self, data: bytes) -> bytes:
        """Drop stale readings if TORCS has stopped waiting for actions."""
        dropped = 0
        while self._readable(0):
            data = self.sock.recv(BUFFER_SIZE)
            dropped += 1

        if dropped:
            self.stale_messages += dropped
            logger.warning(
                "Dropped %d old messages from %s:%d. Check the TORCS -t timeout.", dropped, *self.address
            )
        return data

    def send(self, action: Action) -> None:
        self.sock.sendto(action.encode(), self.address)

    def close(self) -> None:
        self.sock.close()
