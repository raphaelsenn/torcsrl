"""Launching one TORCS process for one SCR driver slot.

Each server gets its own temporary HOME with a copy of ``~/.torcs``, so the
race file and screen settings written here never touch the user's config.
Only graph.xml, where TORCS saves the camera view, is copied back on close
in GUI mode.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from gym_torcs.constants import (
    CLIENT_TIMEOUT_US,
    DEFAULT_TORCS_EXECUTABLE,
    SCR_FIRST_PORT,
    SCR_NUM_SLOTS,
    TRACK_CATEGORIES,
)

logger = logging.getLogger(__name__)

# Menu path from the TORCS start screen to "New Race" of the practice race.
GUI_START_KEYS = ("Return", "Return", "Up", "Up", "Return", "Return")
GUI_MENU_DELAY = 3.0
GUI_KEY_DELAY = 0.1
STOP_TIMEOUT = 5.0

RACE_TEMPLATE = files(__package__).joinpath("practice.xml").read_text(encoding="utf-8")


@dataclass(frozen=True, slots=True, init=False)
class TrackSpec:
    """A TORCS track with a category inferred from the name when omitted."""

    name: str
    category: str

    def __init__(self, name: str, category: str | None = None) -> None:
        if category is None:
            category = TRACK_CATEGORIES.get(name, "road")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "category", category)


class TorcsServer:
    """Owns one TORCS process driving the SCR robot that listens on ``port``.

    Without ``gui`` TORCS runs headless from the command line. With ``gui`` the
    window opens and the race is started by sending key presses with ``xte``.
    ``window_size`` fixes the window resolution, which vision depends on.
    """

    def __init__(
        self,
        port: int,
        *,
        executable: str | Path = DEFAULT_TORCS_EXECUTABLE,
        gui: bool = False,
        window_size: tuple[int, int] | None = None,
        startup_sleep: float = 0.0,
        client_timeout_us: int = CLIENT_TIMEOUT_US,
        verbose: bool = False,
    ) -> None:
        last_port = SCR_FIRST_PORT + SCR_NUM_SLOTS - 1
        if not SCR_FIRST_PORT <= port <= last_port:
            raise ValueError(f"port must be in {SCR_FIRST_PORT}..{last_port}, got {port}.")
        if gui and shutil.which("xte") is None:
            raise RuntimeError("Starting a race in the TORCS window needs xte (package xautomation).")

        self.port = port
        self.driver_idx = port - SCR_FIRST_PORT
        self.executable = os.fspath(executable)
        self.gui = gui
        self.window_size = window_size
        self.startup_sleep = startup_sleep
        self.client_timeout_us = client_timeout_us
        self.verbose = verbose
        self.process: subprocess.Popen[bytes] | None = None
        self._temp_home: tempfile.TemporaryDirectory | None = None

    def start(self, track: TrackSpec, laps: int) -> None:
        self.stop()
        try:
            if self._temp_home is None:
                self._prepare_home()
            self._launch(track, laps)
        except BaseException:
            self.close()
            raise

    def _prepare_home(self) -> None:
        self._temp_home = tempfile.TemporaryDirectory(prefix=f"torcs-{self.port}-")
        self.home = Path(self._temp_home.name)
        self.config_dir = self.home / ".torcs" / "config"
        user_config = Path.home() / ".torcs"
        if user_config.exists():
            shutil.copytree(user_config, self.home / ".torcs")
        if self.window_size is not None:
            self._set_window_size(*self.window_size)

    def _launch(self, track: TrackSpec, laps: int) -> None:
        race_file = self.config_dir / "raceman" / "practice.xml"
        race_file.parent.mkdir(parents=True, exist_ok=True)
        race = RACE_TEMPLATE.format(track=track, laps=laps, driver_idx=self.driver_idx)
        race_file.write_text(race, encoding="utf-8")

        command = [self.executable, "-nofuel", "-nodamage", "-nolaptime", "-t", str(self.client_timeout_us)]
        if not self.gui:
            command += ["-r", str(race_file)]

        env = os.environ | {"HOME": str(self.home)}
        env.setdefault("XAUTHORITY", str(Path.home() / ".Xauthority"))

        logger.info("Starting %s on port %d (%s/%s)", " ".join(command), self.port, track.category, track.name)
        output = None if self.verbose else subprocess.DEVNULL
        try:
            self.process = subprocess.Popen(
                command, env=env, stdout=output, stderr=output, start_new_session=True
            )
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Cannot launch {self.executable!r}. Install TORCS with the SCR patch "
                "and put its launcher on PATH or pass executable=... to TorcsEnv."
            ) from error
        if self.startup_sleep:
            time.sleep(self.startup_sleep)

        if self.gui:
            time.sleep(GUI_MENU_DELAY)
            for key in GUI_START_KEYS:
                subprocess.run(["xte", f"key {key}"], check=True)
                time.sleep(GUI_KEY_DELAY)

    def stop(self) -> None:
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            if hasattr(os, "killpg"):
                _stop_group(process)
            else:
                process.terminate()
                try:
                    process.wait(timeout=STOP_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
            process.wait()
        self.process = None

    def close(self) -> None:
        if self._temp_home is None:
            return
        try:
            self.stop()
            if self.gui:
                self._save_graphics_config()
        finally:
            self._temp_home.cleanup()
            self._temp_home = None

    def _save_graphics_config(self) -> None:
        """Copy graph.xml back to ~/.torcs, so the camera picked with F2..F11 is kept."""
        graph_file = self.config_dir / "graph.xml"
        user_config = Path.home() / ".torcs" / "config"
        if graph_file.exists() and user_config.is_dir():
            shutil.copy2(graph_file, user_config / "graph.xml")

    def _set_window_size(self, width: int, height: int) -> None:
        screen_file = self.config_dir / "screen.xml"
        if not screen_file.exists():
            # On first launch TORCS installs a windowed 640 x 480 default.
            return

        values = {"x": width, "y": height, "window width": width, "window height": height}
        xml = screen_file.read_text()
        for name, value in values.items():
            xml = re.sub(rf'(<attnum name="{name}" val=")[^"]*', rf"\g<1>{value}", xml)
        xml = re.sub(r'(<attstr name="fullscreen"[^>]*val=")[^"]*', r"\g<1>no", xml)
        screen_file.write_text(xml)


def _stop_group(process: subprocess.Popen) -> None:
    """Wait for the simulator too. Its launcher can exit before it releases the port and camera."""
    deadline = time.monotonic() + STOP_TIMEOUT
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
        while time.monotonic() < deadline:
            process.poll()  # Reap the launcher so only live children keep the group around.
            os.killpg(process.pid, 0)  # Raises ProcessLookupError once the group is gone.
            time.sleep(0.005)
        os.killpg(process.pid, signal.SIGKILL)
