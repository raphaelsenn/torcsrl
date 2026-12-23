"""
Train an RL agent on randomly sampled tracks and validate it on all tracks in order.

Example:
    python scripts/train.py --algorithm td3 --seed 0 --device cuda

Training writes checkpoints and validation stats to runs/<algorithm>/<run>/.
"""

import argparse

from configs import ALGORITHMS, TRAINING_STEPS, TRAIN_TRACKS, VAL_TRACKS, make_train_env, make_val_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="sac")
    parser.add_argument("--seed", type=int, default=0, help="seed for the agent and track selection")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--port", type=int, default=3001, help="training port, evaluation uses port + 1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    algorithm, config = ALGORITHMS[args.algorithm]
    eval_tracks = TRAIN_TRACKS + VAL_TRACKS

    print(f"Algorithm     {algorithm.__name__}")
    print(f"Device        {args.device}")
    print(f"Seed          {args.seed}")
    print(f"Timesteps     {TRAINING_STEPS:,}")
    print(f"Train tracks  {len(TRAIN_TRACKS)} (port {args.port})")
    print(f"Eval tracks   {len(eval_tracks)} (port {args.port + 1})")

    train_env = make_train_env(TRAIN_TRACKS, port=args.port)
    val_env = make_val_env(eval_tracks, port=args.port + 1)

    agent = algorithm(train_env, val_env, seed=args.seed, device=args.device, **config)
    agent.train(TRAINING_STEPS)


if __name__ == "__main__":
    main()
