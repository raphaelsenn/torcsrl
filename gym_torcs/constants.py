from __future__ import annotations

from math import pi
from pathlib import Path

DEFAULT_TORCS_EXECUTABLE = "torcs"  # Resolve the launcher on PATH.

# Editable installs use the repository's racing_lines/ directory. Wheels use ./racing_lines/.
_ROOT = Path(__file__).resolve().parents[1]
RACING_LINE_DIR = (_ROOT if (_ROOT / "setup.py").is_file() else Path(".")) / "racing_lines"

# The default 10 ms action timeout is too short to train between steps.
CLIENT_TIMEOUT_US = 1_000_000

# SCR driver i listens on SCR_FIRST_PORT + i.
SCR_FIRST_PORT = 3001
SCR_NUM_SLOTS = 10

# Scales used to bring the raw sensors to roughly [-1, 1].
MAX_SPEED = 250.0           # km/h
MAX_LATERAL_SPEED = 30.0    # km/h
MAX_ACCEL = 50.0            # m/s^2
MAX_ANGLE = pi / 6          # rad
MAX_SIDESLIP = pi / 12      # rad (15 degrees)
MAX_TRACK = 200.0           # m
TRACK_POS_SCALE = 1.2       # Leave room for sensor noise beyond the off-track limit.
MAX_RPM = 10_000.0
MAX_CURVATURE = 0.08        # 1/m (12.5 m radius, just tighter than aalborg's sharpest hairpin)

# The asphalt ends at |trackPos| = 1. Allow tita to cut across inside
# kerbs as it does in aalborg's last hairpin (berniw/trackdesc.cpp).
OFF_TRACK_LIMIT = 1.1

# Check for a stall once the car has had time to accelerate.
STALL_GRACE_STEPS = 100
MIN_SPEED = 5.0             # km/h

# Discounting makes braking to a stop cheaper than crashing at equal
# penalties. The larger stall penalty offsets that incentive (see README).
FAILURE_REWARD = -100.0
STALL_REWARD = 2.0 * FAILURE_REWARD

# Distances ahead of the car (in m) at which the racing line curvature is sampled.
LOOKAHEAD_DISTANCES = tuple(range(0, 300, 25))

# Angles of the 19 track edge range finders, dense around the heading.
# See https://github.com/ugo-nama-kun/gym_torcs/blob/master/snakeoil3_gym.py
TRACK_SENSOR_ANGLES = (
    -45.0, -19.0, -12.0, -7.0, -4.0, -2.5, -1.7, -1.0, -0.5,
    0.0,
    0.5, 1.0, 1.7, 2.5, 4.0, 7.0, 12.0, 19.0, 45.0,
)

# Some TORCS builds crash on e-track-1.
TRACK_CATEGORIES = {
    **dict.fromkeys([
        "aalborg", "alpine-1", "alpine-2", "brondehach", "corkscrew", "e-track-1", "e-track-2",
        "e-track-3", "e-track-4", "e-track-6", "eroad", "forza", "g-track-1", "g-track-2",
        "g-track-3", "ole-road-1", "ruudskogen", "spring", "street-1", "wheel-1", "wheel-2",
    ], "road"),
    **dict.fromkeys([
        "a-speedway", "b-speedway", "c-speedway", "d-speedway", "e-speedway", "e-track-5",
        "f-speedway", "g-speedway", "michigan",
    ], "oval"),
    **dict.fromkeys([
        "dirt-1", "dirt-2", "dirt-3", "dirt-4", "dirt-5", "dirt-6", "mixed-1", "mixed-2",
    ], "dirt"),
}

# Track, length in metres, and tita's one-lap return from the grid.
# Lengths from the TORCS track gallery (https://torcs.sourceforge.net/tracks/).
_TRACK_STATS = (
    ("e-track-4",   7040, 4511.56),
    ("forza",       5780, 3820.59),
    ("g-track-1",   2060, 1348.95),
    ("wheel-1",     4330, 2732.95),
    ("eroad",       3260, 1924.58),
    ("g-track-3",   2840, 1853.45),
    ("wheel-2",     6210, 3859.45),
    ("corkscrew",   3610, 2220.90),
    ("street-1",    3820, 2392.33),
    ("e-track-2",   5380, 3301.29),
    ("alpine-1",    6360, 3855.23),
    ("aalborg",     2590, 1619.31),
    ("michigan",    2310, 1584.82),
    ("g-track-2",   3190, 2069.63),
    ("e-track-6",   4440, 2755.46),
    ("ruudskogen",  3270, 2111.69),
    ("brondehach",  3920, 2479.91),
    ("alpine-2",    3770, 2365.30),
)
TRACK_LENGTHS = {name: float(length) for name, length, _ in _TRACK_STATS}
TITA_RETURNS = {name: score for name, _, score in _TRACK_STATS}
