# Deep Reinforcement Learning on TORCS

Model-free off-policy deep reinforcement learning on TORCS.

| | | |
| -- | -- | -- |
| ![gif_1](./assets/1.gif) | ![gif_2](./assets/2.gif) | ![gif_3](./assets/3.gif) | 
| ![gif_4](./assets/4.gif) | ![gif_5](./assets/5.gif) | ![gif_6](./assets/6.gif) | 

## Algorithms

* DDPG: ["Continuous control with deep reinforcement learning"](https://arxiv.org/abs/1509.02971), Lillicrap et al., 2015

* TD3: ["Addressing Function Approximation Error in Actor-Critic Methods"](https://arxiv.org/abs/1802.09477), Fujimoto et al., 2018

* SAC: ["Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor"](https://arxiv.org/abs/1801.01290), Haaranoja et al., 2018

* TD7: ["For SALE: State-Action Representation Learning for Deep Reinforcement Learning"](https://arxiv.org/abs/2306.02451), Fujimoto et al., 2023


## Usage

For a first drive, follow the [environment quick start](gym_torcs/README.md#usage).
The environment uses the simulator's curvature estimates until you record a racing line.
For training with random starts, record the [racing lines](gym_torcs/README.md#racing-lines)
for the experiment tracks. The look-ahead features draw on [Formula RL](https://arxiv.org/abs/2104.11106)
and [Assetto Corsa Gym](https://arxiv.org/abs/2407.16680).

```bash
python scripts/collect_racing_lines.py --laps 10
```

The recorder saves one CSV per track in `racing_lines/`, for example `racing_lines/forza.csv`.

### Training

```python
from gym_torcs import TorcsEnv, TrackSpec
from gym_torcs import HistoryWrapper, ActionRepeatWrapper, RandomTrackWrapper, TimedTrackSelectionWrapper
from torcsrl import TD3 # or TD7, SAC, DDPG, ...


# Training tracks ordered by difficulty (NOTE: difficulty = my own experience playing TORCS :D)
# 6 training tracks
TRAIN_TRACKS = [TrackSpec(name) for name in [
    "hidden-valley", "street-1", "e-track-2", "alpine-1", "alpine-2", "aalborg"
]]

# Validation tracks ordered by difficulty
# 12 validation tracks
VAL_TRACKS = [TrackSpec(name) for name in [
    "michigan", "forza", "e-track-4", "g-track-2", "wheel-2",
    "e-track-6", "ruudskogen", "brondehach", "wheel-1",
    "g-track-1", "corkscrew", "eroad"
]]

# Agent steps per run, excluding replay buffer warm-up.
TRAINING_STEPS = 1_000_000

# Horizon = 1 / (1 - gamma) = ~100 steps at 12.5 Hz = ~8s
GAMMA = 0.99

# Repeat actions for this many steps
# ACTION_REPEAT = 4 reduces 50Hz to 12.5Hz
ACTION_REPEAT = 4

# History observation wrapper settings
#
# NOTE: This is really important to prevent the agent from "shaky steering control"...
# Thanks to Antonin Raffin, he found that the solution to smooth the control is to constrain the change in steering angle while augmenting the input with the history of previous commands.
# Read more here:
# https://medium.com/data-science/learning-to-drive-smoothly-in-minutes-450a7cdb35f4
# https://github.com/araffin/learning-to-drive-in-5-minutes 
HISTORY_OBS, HISTORY_ACT = 3, 3

# Draw a track on the first reset after 25,000 environment steps.
TRAIN_SWITCH_EVERY_STEPS = 25_000

# Share of training episodes that start somewhere on the lap instead of the grid.
# Validation always starts on the grid.
TRAIN_RANDOM_START = 0.5

# Training env
train_env = TorcsEnv(port=3001, track=TRAIN_TRACKS[0], random_start=TRAIN_RANDOM_START)
train_env = ActionRepeatWrapper(train_env, ACTION_REPEAT)
train_env = HistoryWrapper(train_env, HISTORY_OBS, HISTORY_ACT)
train_env = RandomTrackWrapper(train_env, TRAIN_TRACKS, switch_every_steps=TRAIN_SWITCH_EVERY_STEPS, replace=False)

# Validation env
val_env = TorcsEnv(port=3002, track=VAL_TRACKS[0])
val_env = ActionRepeatWrapper(val_env, ACTION_REPEAT)
val_env = HistoryWrapper(val_env, HISTORY_OBS, HISTORY_ACT)
val_env = TimedTrackSelectionWrapper(val_env, TRAIN_TRACKS + VAL_TRACKS, switch_every_steps=1)

agent = TD3(train_env, val_env, ac_kwargs={"h1_dim": 256, "h2_dim": 256}, gamma=GAMMA, device="cuda")
agent.train(TRAINING_STEPS)
```

## Experiment

* DDPG, TD3, SAC and TD7 were each trained for 5M environment steps on 12 training tracks
and validated on 6 held-out tracks

* In this experiment the agent drove one training track at a time and moved on to the next one every 25,000 steps

* Every 10,000 steps the policy is evaluated for one episode on each of the 18 tracks (12 training + 6 validation)

* At the beginning of training the replay buffer is filled with 25,000 transitions from the `tita` expert bot with added Gaussian noise.


| Split | Tracks |
| --- | --- |
| Training (12) | e-track-4, forza, g-track-1, wheel-1, eroad, g-track-3, wheel-2, corkscrew, street-1, e-track-2, alpine-1, aalborg |
| Validation (6) | michigan, g-track-2, e-track-6, ruudskogen, brondehach, alpine-2 |

<p align="center">
  <img src="./assets/tracks_curvature.png">
</p>

<p align="center"> <em>Figure 1: Training (blue) and validation (orange) tracks, colored by the curvature of the racing line.</em> </p>

### Results

<p align="center">
  <img src="./assets/curves_return.png">
</p>

<p align="center"> <em>Figure 2: Return on training and validation tracks. </em> </p>

<p align="center">
  <img src="./assets/curves_lap_time.png">
</p>

<p align="center"> <em>Figure 3: Lap time per evaluation. </em> </p>

<p align="center">
  <img src="./assets/curves_lap_completion_rate.png">
</p>

<p align="center"> <em>Figure 4: Share of evaluations that completed a lap. </em> </p>

<p align="center">
  <img src="./assets/curves_distance_raced.png">
</p>

<p align="center"> <em>Figure 5: Distance raced per evaluation. </em> </p>

### TODO: Detailed Analysis is COMMING SOON

### Hyperparameters

Shared by all algorithms:

| Setting | Value |
| --- | --- |
| Timesteps | 1,000,000 |
| Action repeat | 4 (12.5 Hz) |
| History (obs / actions) | 3 / 3 |
| Track switch every | 25,000 steps |
| Random start probability | 0.5 (training only) |
| Optimizer | Adam |
| Discount γ | 0.99 (horizon = 100 steps ≈ 8.0 s) |
| Batch size | 256 |
| Buffer size | 1,000,000 |
| Warmup | 25,000 steps, noisy `tita` expert |
| Evaluation | every 10,000 steps, 1 episode per track |

Per algorithm:

| Algorithm | Actor LR | Critic LR | Other LR | Hidden units | Polyak τ | Policy delay | Exploration | Extra |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| DDPG | 3e-4 | 3e-4 | – | 256, 256 | 0.005 | 2 | Gaussian, σ = 0.1 | – |
| TD3 | 3e-4 | 3e-4 | – | 256, 256 | 0.005 | 2 | Gaussian, σ = 0.1 | target noise σ = 0.2, clip 0.5 |
| SAC | 3e-4 | 3e-4 | α: 3e-4 | 256, 256 | 0.005 | – | stochastic policy | learned temperature α |
| TD7 | 3e-4 | 3e-4 | encoder: 3e-4 | 256 (z<sub>s</sub> dim 256) | – (hard update every 250 steps) | 2 | Gaussian, σ = 0.1 | LAP (α = 0.4, min priority 1), target noise σ = 0.2, clip 0.5 |

### Reproducing the Experiment

Just run: 

```bash
bash ./scripts/run.sh
```

## Install

Tested on Ubuntu 26.04 and Fedora Linux 44 Workstation.

### 1. TORCS 1.3.7 with the SCR server patch

1. Clone the TORCS repository:

```bash
git clone https://github.com/raphaelsenn/torcs-1.3.7
```

2. Enter the repository:

```bash
cd torcs-1.3.7
```

3. Install the required packages:

<details open>
<summary><b>Ubuntu 26.04</b></summary>

```bash
sudo apt install -y \
    libglib2.0-dev \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    freeglut3-dev \
    libplib-dev \
    libopenal-dev \
    libalut-dev \
    libxi-dev \
    libxmu-dev \
    libxrender-dev \
    libxrandr-dev \
    libpng-dev \
    libvorbis-dev \
    gcc \
    g++ \
    make \
    cmake \
    automake \
    autoconf \
    libtool \
    libxxf86vm-dev \
    xautomation
```

</details>

<details>
<summary><b>Fedora Linux 44 Workstation</b></summary>

```bash
sudo dnf install \
  glib2-devel \
  mesa-libGL-devel \
  mesa-libGLU-devel \
  freeglut-devel \
  plib-devel \
  openal-soft-devel \
  freealut-devel \
  libXi-devel \
  libXmu-devel \
  libXrender-devel \
  libXrandr-devel \
  libpng-devel \
  libvorbis-devel \
  gcc \
  gcc-c++ \
  make \
  cmake \
  automake \
  autoconf \
  libtool \
  libXxf86vm-devel \
  xautomation
```

</details>

4. Build and install TORCS:

```bash
make
sudo make install
sudo make datainstall
```

You should now be able to start TORCS with:

```bash
torcs
```

### 2. `torcsrl`

1. Clone the repository:

```bash
git clone https://github.com/raphaelsenn/torcsrl
```

2. Enter the repository:

```bash
cd torcsrl
```

3. Create and activate a conda environment:

```bash
conda create -n torcsrl python=3.11 -y
conda activate torcsrl
```

4. Install the Python requirements:

```bash
pip install -r requirements.txt
```

5. Install `torcsrl` in editable mode:

```bash
pip install -e .
```

## Citations

```bibtex
@misc{lillicrap2019continuouscontroldeepreinforcement,
      title={Continuous control with deep reinforcement learning}, 
      author={Timothy P. Lillicrap and Jonathan J. Hunt and Alexander Pritzel and Nicolas Heess and Tom Erez and Yuval Tassa and David Silver and Daan Wierstra},
      year={2019},
      eprint={1509.02971},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/1509.02971}, 
}

@misc{fujimoto2018addressingfunctionapproximationerror,
      title={Addressing Function Approximation Error in Actor-Critic Methods}, 
      author={Scott Fujimoto and Herke van Hoof and David Meger},
      year={2018},
      eprint={1802.09477},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/1802.09477}, 
}

@misc{haarnoja2018softactorcriticoffpolicymaximum,
      title={Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor}, 
      author={Tuomas Haarnoja and Aurick Zhou and Pieter Abbeel and Sergey Levine},
      year={2018},
      eprint={1801.01290},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/1801.01290}, 
}

@misc{fujimoto2023salestateactionrepresentationlearning,
      title={For SALE: State-Action Representation Learning for Deep Reinforcement Learning}, 
      author={Scott Fujimoto and Wei-Di Chang and Edward J. Smith and Shixiang Shane Gu and Doina Precup and David Meger},
      year={2023},
      eprint={2306.02451},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2306.02451}, 
}
```
