"""Camera frames from the TORCS window, read through System V shared memory.

The patched TORCS (``src/linux/main.cpp``) creates a shared_use_st segment
with key 1234. While ``pause`` is 1, the engine copies the lower left 640x480
pixels of the OpenGL window into ``data`` about ten times per simulated second
and sets ``written`` to 1. The fixed key limits capture to one window per machine.
"""

from __future__ import annotations

import ctypes
from functools import cache

import numpy as np

SHM_KEY = 1234
FRAME_WIDTH = 640
FRAME_HEIGHT = 480


class _SharedFrame(ctypes.Structure):
    _fields_ = [
        ("written", ctypes.c_int),
        ("data", ctypes.c_uint8 * (FRAME_WIDTH * FRAME_HEIGHT * 3)),
        ("pause", ctypes.c_int),
        ("zmq_flag", ctypes.c_int),
        ("save_flag", ctypes.c_int),
    ]


@cache
def _shared_memory() -> ctypes.CDLL:
    """Only camera users need System V shared memory."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.shmget.argtypes = (ctypes.c_int, ctypes.c_size_t, ctypes.c_int)
        libc.shmat.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
        libc.shmat.restype = ctypes.c_void_p
        libc.shmdt.argtypes = (ctypes.c_void_p,)
    except (AttributeError, OSError, TypeError) as error:
        raise RuntimeError("TORCS vision requires System V shared memory.") from error
    return libc


class FrameBuffer:
    """Attach to the running simulator's segment. TORCS owns its lifetime."""

    def __init__(self) -> None:
        self._libc = _shared_memory()
        shm_id = self._libc.shmget(SHM_KEY, ctypes.sizeof(_SharedFrame), 0)
        if shm_id == -1:
            raise OSError(ctypes.get_errno(), "shmget failed for the TORCS frame buffer")

        address = self._libc.shmat(shm_id, None, 0)
        if address == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "shmat failed for the TORCS frame buffer")

        self._address = address
        self._shared = _SharedFrame.from_address(address)
        self._pixels = np.ctypeslib.as_array(self._shared.data).reshape(FRAME_HEIGHT, FRAME_WIDTH, 3)
        self._resized: np.ndarray | None = None

    def start_capture(self) -> None:
        """Ask TORCS to write frames. TORCS clears the flag on every launch."""
        self._resized = None
        self._shared.written = 0
        self._shared.pause = 1

    @property
    def has_frame(self) -> bool:
        return self._resized is not None or self._shared.written == 1

    def read(self, shape: tuple[int, int] | None = None) -> np.ndarray:
        """Return an independent RGB image, top row first."""
        image = self._pixels[::-1]
        if shape is None or shape == image.shape[:2]:
            return image.copy()
        # The camera runs at 10 Hz, the controller at 50 Hz. Acknowledge the
        # frame before reading so a new write during resizing is still visible.
        if self._shared.written or self._resized is None or self._resized.shape[:2] != shape:
            self._shared.written = 0
            self._resized = resize(image, *shape)
        return self._resized.copy()

    def close(self) -> None:
        if self._address is None:
            return
        self._shared.pause = 0
        if self._libc.shmdt(self._address) == -1:
            raise OSError(ctypes.get_errno(), "shmdt failed for the TORCS frame buffer")
        self._pixels = None
        self._shared = None
        self._resized = None
        self._address = None


def resize(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Downscale an image by averaging over the pixel block behind each output pixel."""
    if not (0 < height <= image.shape[0] and 0 < width <= image.shape[1]):
        raise ValueError(f"Cannot downscale {image.shape[:2]} to {(height, width)}.")
    rows = np.linspace(0, image.shape[0], height + 1).astype(int)
    cols = np.linspace(0, image.shape[1], width + 1).astype(int)

    # Sum strips directly from the frame to avoid a full-size float copy.
    sums = np.empty((height, *image.shape[1:]), dtype=np.float32)
    for i, (start, end) in enumerate(zip(rows, rows[1:])):
        image[start:end].sum(axis=0, dtype=np.float32, out=sums[i])
    sums = np.add.reduceat(sums, cols[:-1], axis=1)
    areas = np.outer(np.diff(rows), np.diff(cols))[..., None]
    return np.round(sums / areas).astype(np.uint8)
