"""
Watch a trained RL agent or the tita expert drive.

Examples:
    python scripts/evaluate.py runs/td3/td3-lr_pi0.0003-lr_q0.0003-seed0/actor-td3-100000.pt
    python scripts/evaluate.py actor-sac-best.pt --tracks aalborg alpine-2 --laps 3
    python scripts/evaluate.py --expert --tracks aalborg
"""

import argparse
from pathlib import Path

import torch

from configs import ALGORITHMS, TRAIN_TRACKS, VAL_TRACKS, wrap_env
from gym_torcs import TorcsEnv, TrackSpec

# runs/td7/td7-lr_pi0.0003-lr_q0.0003-alpha0.4-h256-zs256-seed0-mirror0.5/970791.pt
# runs/sac/sac-lr_pi0.0003-lr_q0.0003-seed1-mirror0.5/actor-sac-930078.pt

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    driver = parser.add_mutually_exclusive_group(required=True)
    driver.add_argument("checkpoint", type=Path, nargs="?", help="actor checkpoint from a training run")
    driver.add_argument("--expert", action="store_true", help="drive with tita")

    parser.add_argument("--tracks", type=TrackSpec, nargs="+", default=TRAIN_TRACKS + VAL_TRACKS)
    parser.add_argument("--episodes", type=int, default=1, help="episodes per track")
    parser.add_argument("--laps", type=int, default=1, help="laps per episode")
    parser.add_argument("--port", type=int, default=3001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    return parser.parse_args()


def load_mlp(model, checkpoint: Path, device: str) -> None:
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()


def load_policy(env, checkpoint: Path, device: str):
    """Load the actor and, for TD7, its matching encoder."""
    parts = checkpoint.stem.split("-", 2)
    if len(parts) != 3 or parts[0] != "actor":
        raise SystemExit(f"Expected an actor checkpoint such as actor-td3-best.pt, got {checkpoint.name}.")

    name = parts[1]
    if name not in ALGORITHMS:
        raise SystemExit(f"Unknown algorithm {name!r} in {checkpoint.name}.")

    algorithm, config = ALGORITHMS[name]
    config = config | {"buffer_size": config["batch_size"], "verbose": False}
    agent = algorithm(env, env, device=device, **config)

    load_mlp(agent.actor, checkpoint, device)
    if name == "td7":
        encoder_path = checkpoint.with_name(checkpoint.name.replace("actor-", "encoder-", 1))
        load_mlp(agent.encoder_fixed, encoder_path, device)

    return agent.act_numpy


def print_progress(track: TrackSpec, info: dict, total_reward: float) -> None:
    print(
        f"\r{track.name:<12s} step {info['episode_steps']:>6d}  "
        f"speed {info['speed']:6.1f} km/h  distance {info['distance_raced']:8.1f} m  "
        f"return {total_reward:9.2f}",
        end="",
        flush=True,
    )


def run_episode(env, policy, track: TrackSpec, seed: int, laps: int) -> str:
    """Drive one episode and return a one-line summary."""
    obs, info = env.reset(seed=seed, options={"track": track})
    total_reward = 0.0
    lap_times = []

    while info["laps_completed"] < laps:
        action = info["expert_action"] if policy is None else policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # A lap can finish before the last step of a repeated action.
        if info["laps_completed"] > len(lap_times):
            lap_times.append(info["lap_time"])
        if info["episode_steps"] % 50 == 0:
            print_progress(track, info, total_reward)
        if terminated or truncated:
            break

    print("\r\033[K", end="")  # Clear the progress line.
    end = info["end_reason"] or f"{laps} laps"
    best_lap = f"{min(lap_times):.2f}s" if lap_times else "-"
    return (
        f"{track.name:<12s} {end:<14s} return {total_reward:9.2f}  "
        f"distance {info['distance_raced']:8.1f} m  best lap {best_lap}"
    )


def main() -> None:
    args = parse_args()
    env = TorcsEnv(
        render_mode="human",
        port=args.port,
        laps=args.laps,
        truncate_on_lap=args.laps == 1,
    )
    env = wrap_env(env)
    policy = None if args.expert else load_policy(env, args.checkpoint, args.device)

    for track in args.tracks:
        for episode in range(args.episodes):
            seed = args.seed + episode
            print(run_episode(env, policy, track, seed, args.laps))

    env.close()


if __name__ == "__main__":
    main()
