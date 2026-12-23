# gym_torcs

Gymnasium environment for TORCS (`TorcsSCR-v0`).

## Usage

### Headless

```python
from gym_torcs import TorcsEnv, TrackSpec

env = TorcsEnv(port=3001, track=TrackSpec("forza"))
obs, info = env.reset()

while True:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

print(info["end_reason"])
env.close()
```

### Vision

```python
from gym_torcs import TorcsEnv, TrackSpec

env = TorcsEnv(port=3001, track=TrackSpec("forza"), render_mode="human", vision=True)
obs, info = env.reset()

while True:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    state = obs["state"]  # (40,)
    image = obs["image"]  # (64, 64, 3) RGB
    if terminated or truncated:
        break

print(info["end_reason"])
env.close()
```

## Spaces

| Value | Shape | Type | Range |
| --- | --- | --- | --- |
| Action | `(2,)` | `float32` | `[-1, 1]` |
| `obs` (with vision, `obs["state"]`) | `(40,)` | `float32` | `[-1, 1]` |
| `obs["image"]` (vision only) | `(H, W, 3)` | `uint8` | RGB, `[0, 255]` |

### Actions

| Index | Control | `-1` | `0` | `+1` |
| --- | --- | --- | --- | --- |
| 0 | Steering | Full right | Straight | Full left |
| 1 | Throttle | Full brake | Coast | Full throttle |

Gears shift automatically.

### Observations

| Index | State | Scaled to `[-1, 1]` from |
| --- | --- | --- |
| 0 | Forward speed | ±250 km/h |
| 1 | Lateral speed | ±30 km/h |
| 2–3 | Forward and lateral acceleration | ±50 m/s² |
| 4 | Engine speed | 0–10,000 rpm |
| 5 | Heading relative to the track | ±30° |
| 6 | Track position | ±1.2 in raw `trackPos` units (edges scale to approximately ±0.83) |
| 7–25 | Distance to track edge along [19 rays](constants.py) from −45° to +45° | 0–200 m |
| 26 | Offset from `tita`’s racing line | ±1 track width |
| 27–38 | Racing line curvature every 25 m from 0 to 275 m ahead | ±0.08 m⁻¹ |
| 39 | Sideslip angle | ±15° |

Sideslip uses `atan2(speedY, speedX)` and defaults to zero below 5 km/h.

## Reward

```text
# speedX in km/h, angle in radians, offset in track widths
offset = (trackPos - titaLineTrackPos) / 2
progress = (speedX / 250) * (cos(angle) - abs(sin(angle))) * (1 - abs(offset))
```

| `info["end_reason"]` | Condition | Episode flag | Reward |
| --- | --- | --- | --- |
| `None` | Still driving | Neither | Progress |
| `crashed` | Damage increased | `terminated` | `failure_reward` |
| `off_track` | `abs(trackPos) > 1.1` | `terminated` | `failure_reward` |
| `backwards` | Heading error over 90° | `terminated` | `failure_reward` |
| `stalled` | Forward speed below 5 km/h after 100 steps | `terminated` | `stall_reward` |
| `lap_completed` | Finished a lap with `truncate_on_lap=True` | `truncated` | Progress |
| `max_steps` | Reached the step limit | `truncated` | Progress |
| `race_over`, `torcs_timeout` | Race ended or TORCS stopped responding | `truncated` | 0 |

## Info

| Key | Meaning |
| --- | --- |
| `expert_action` | `tita`’s next action |
| `end_reason` | [Episode outcome](#reward) |
| `episode_steps` | Steps since reset |
| `lap_completed`, `laps_completed` | Finished a lap this step, total laps this episode |
| `lap_time`, `current_lap_time` | Last completed lap and current lap (s) |
| `distance_raced`, `distance_from_start` | Distance driven and position along the lap (m) |
| `speed`, `track_position` | Forward speed (km/h) and lateral position |
| `position_x`, `position_y` | World coordinates (m) |
| `damage`, `damage_delta` | Total damage and damage this step |
| `track`, `track_length` (reset only) | Name and category, length in metres (`None` without a CSV) |
| `random_start` (reset only) | Whether the episode started at a random point |

## Parameters

| `TorcsEnv` argument | Default | Effect |
| --- | --- | --- |
| `track` | `TrackSpec("michigan")` | Switch with `env.reset(options={"track": TrackSpec("forza")})` |
| `laps` | `20` | Laps per TORCS race |
| `truncate_on_lap` | `True` | End the episode after one lap |
| `max_steps` | `25_000` | Episode limit in 20 ms steps |
| `random_start` | `0.0` | Probability of starting partway through a lap (requires a [racing line](#racing-lines)) |
| `racing_line_dir` | `racing_lines/` | Directory of `<track>.csv` files |
| `observation_noise` | `0.01` | Gaussian noise standard deviation before clipping the state |
| `failure_reward` | `-100` | Crash, off track or backwards |
| `stall_reward` | `-200` | Stall penalty |
| `render_mode` | `None` | Headless by default, `"human"` opens a window using `xte` |
| `vision` | `False` | Add RGB frames in `"human"` mode. One camera at a time (System V shared memory). |
| `image_shape` | `(64, 64)` | Height and width, up to `(480, 640)` |
| `port` | `3001` | Unique UDP port per environment, 3001–3010 |
| `host` | `"127.0.0.1"` | SCR server address |
| `executable` | `"torcs"` | Launcher on `PATH` or path to the executable |
| `startup_sleep` | `0.0` | Extra seconds before connecting |
| `verbose` | `False` | Show TORCS output |

## Wrappers

| [Wrapper](wrappers.py) | Effect |
| --- | --- |
| `ActionRepeatWrapper(env, repeats=2)` | Repeat each action twice (25 Hz) and sum rewards |
| `HistoryWrapper(env, horizon_obs=3, horizon_act=2)` | Stack three states and two past actions, oldest first |
| `RandomTrackWrapper(env, tracks)` | Sample uniformly each episode. Seed the first reset for reproducible draws. |
| `RandomTrackWrapper(env, tracks, replace=False)` | Visit each track once per cycle and shuffle again for the next cycle. |
| `TimedTrackSelectionWrapper(env, tracks, switch_every_steps=1)` | Cycle through tracks in order, one per episode |

Both track wrappers switch on the first reset after `switch_every_steps` agent steps.

## Racing lines

Without a CSV, the car starts on the grid and TORCS supplies curvature.
To enable random starts on Forza, install the [experiment dependencies](../README.md#install) and record `racing_lines/forza.csv`.

```bash
python scripts/collect_racing_lines.py forza --laps 10
```
