"""Watch a trained checkpoint play Tennis, in the Unity window.

    python watch_tennis.py                  # greedy, loops until Ctrl-C
    python watch_tennis.py --sample         # the STOCHASTIC policy - what the
                                            # training curve actually plots
    python watch_tennis.py --random         # a random policy, for scale
    python watch_tennis.py --episodes 5     # then stop and report
    python watch_tennis.py --headless       # numbers only, much faster

Ctrl-C at any point; the Unity process is closed cleanly.

Why `--sample` matters here
===========================
Greedy plays the MEAN action. The score printed during training is the SAMPLED
action, with the policy's own std (~0.43 at the end of run H). Those are
different policies and they score differently, so if you are chasing a wobble in
the training curve, `--sample` is the one that reproduces it. Greedy scores
roughly 2-3x what the curve shows.

The live line
=============
    ep 3 | step  212 | score  0.90 | rackets +0.90 /+0.80 | hits  9/ 8

`score` is the project's own metric: the MAX over the two rackets of their
undiscounted reward so far, which is what the +0.5 bar refers to. `rackets` is
the two individual totals behind that max, and `hits` counts how many times each
racket has put the ball over the net (+0.1 each). A rally that is going well
shows both racket totals climbing in step and the step counter running into the
hundreds; Unity pays -0.01 to whichever racket lets the ball land.

"""

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tennis_ppo_nocritic import (  # noqa: E402
    DEFAULT_BINARY,
    SOLVE_SCORE,
    Policy,
    TennisEnv,
    device,
)

DEFAULT_CHECKPOINT = os.path.join(HERE, "tennis_ppo_nocritic.policy")


def load_policy(checkpoint_path, state_size, action_size):
    """Rebuild the policy from a checkpoint, inferring the hidden width from it."""
    chkpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    hidden = chkpt["policy"]["fc_net.fc1.weight"].shape[0]

    policy = Policy(state_size=state_size, action_size=action_size,
                    hidden=hidden).to(device)
    policy.load_state_dict(chkpt["policy"])
    policy.eval()

    std = torch.exp(torch.clamp(policy.log_std, policy.log_std_min,
                                policy.log_std_max)).mean().item()
    print("checkpoint : {}".format(checkpoint_path))
    print("hidden     : {}   action std: {:.3f}".format(hidden, std))
    return policy


def run_episode(envs, policy, mode, tmax, refresh, train_mode, label):
    """One episode. `mode` is 'greedy', 'sample' or 'random'.

    `train_mode` is Unity's time scale, not ours: False runs the physics at real
    time so you can watch it, True runs it as fast as it will go.

    Returns (score, per_racket, steps, hits).
    """
    states = envs.reset(train_mode=train_mode)
    totals = np.zeros(envs.num_envs)
    hits = np.zeros(envs.num_envs, dtype=int)
    t0 = time.time()
    t = 0

    for t in range(1, tmax + 1):
        if mode == "random":
            actions = np.random.uniform(-1, 1, (envs.num_envs, envs.action_size))
        else:
            batch = torch.as_tensor(states, dtype=torch.float32, device=device)
            with torch.no_grad():
                if mode == "greedy":
                    actions, _ = policy(batch)
                    actions = actions.cpu().numpy()
                else:
                    actions, _ = policy.act(batch)

        next_states, rewards, dones = envs.step(actions)
        totals += rewards
        hits += (rewards > 0.05).astype(int)
        states = next_states

        if t % refresh == 0 or dones.any():
            sys.stdout.write(
                "\r  {} | step {:4d} | score {:5.2f} | rackets {:+.2f} /{:+.2f}"
                " | hits {:2d}/{:2d} ".format(
                    label, t, totals.max(), totals[0], totals[1],
                    hits[0], hits[1])
            )
            sys.stdout.flush()

        if dones.any():
            break

    sys.stdout.write("\r" + " " * 78 + "\r")
    score = float(totals.max())
    print("  score {:5.2f}   rackets {:+.2f} /{:+.2f}   rally {:4d} steps"
          "   hits {:2d}/{:2d}   {:.1f}s".format(
              score, totals[0], totals[1], t, hits[0], hits[1],
              time.time() - t0))
    return score, totals.copy(), t, hits.copy()


def main(args=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--binary", default=DEFAULT_BINARY)
    parser.add_argument("--episodes", type=int, default=0,
                        help="0 = loop until Ctrl-C")
    parser.add_argument("--tmax", type=int, default=1001)
    parser.add_argument("--sample", action="store_true",
                        help="sample from the policy instead of using its mean")
    parser.add_argument("--random", action="store_true",
                        help="ignore the checkpoint, act uniformly at random")
    parser.add_argument("--headless", action="store_true",
                        help="no Unity window; much faster, numbers only")
    parser.add_argument("--refresh", type=int, default=5,
                        help="steps between live-line updates")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worker-id", type=int, default=0)
    parsed = parser.parse_args(args)

    mode = "random" if parsed.random else ("sample" if parsed.sample else "greedy")

    scores, lengths = [], []

    envs = TennisEnv(
        file_name=parsed.binary,
        seed=parsed.seed,
        no_graphics=parsed.headless,
        worker_id=parsed.worker_id,
    )

    try:
        policy = None
        if mode != "random":
            policy = load_policy(
                parsed.checkpoint, envs.state_size, envs.action_size)

        print("mode       : {}\n".format(mode))

        e = 0
        while parsed.episodes == 0 or e < parsed.episodes:
            e += 1
            print("episode {}".format(e))
            score, _, steps, _ = run_episode(
                envs, policy, mode, parsed.tmax, parsed.refresh,
                train_mode=parsed.headless, label="ep {}".format(e))
            scores.append(score)
            lengths.append(steps)
            window = scores[-100:]
            print("  mean over {} episode(s): {:.3f}   "
                  "(last 100: {:.3f} vs {:.1f} bar)   mean rally {:.0f} steps\n"
                  .format(len(scores), float(np.mean(scores)),
                          float(np.mean(window)), SOLVE_SCORE,
                          float(np.mean(lengths))))
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        envs.close()
        if scores:
            print("\n{} episodes | mean {:.3f} | best {:.3f} | mean rally {:.0f}"
                  .format(len(scores), float(np.mean(scores)),
                          float(np.max(scores)), float(np.mean(lengths))))


if __name__ == "__main__":
    main()
