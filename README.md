# Project 3: Collaboration and Competition

### Introduction

This repo is for solving the "Tennis" unity game engine gym. Two agents each control
a racket and try to bounce a ball over a net between them. An agent gets +0.1 every
time it puts the ball over the net, and -0.01 when it lets the ball hit the ground or
knocks it out of bounds. Keeping the rally going is therefore the whole objective, and
a good policy produces very long episodes.

The twist of the project is that both rackets are controlled individually by the same policies.
So for watching the final policy, two policies are instantiated and fed the input independently.
Ofcourse technically, since one state contains all relevant information, the same instance can
be used with a mini batch of 2.

### Project Details

The entry point for training is `tennis_ppo_nocritic.py`. The defaults are the config
that solves the environment, so

```bash
python tennis_ppo_nocritic.py
```

is all that is needed. It reaches the +0.5 bar in about 30 minutes headless.
Continuing to train reaches an average of about 1.25.

There is also a script for watching the trained policy:

```bash
python watch_tennis.py
```

#### State and action space

The output of the gym env and the input to the policy is a (2, 24) float64 martix.
First dimension is the racket index. Two rackets, so two rows.
Each row is made up of 3 stacked frames of an 8 value observation, so the policy sees velocity history without needing a recurrent net or keeping state itself.

| dims  |  n  | purpose                                  |
| ----- | --- | ---------------------------------------- |
| 0:8   | 8   | observation at t-2                       |
| 8:16  | 8   | observation at t-1                       |
| 16:24 | 8   | observation at t (the current frame)     |

and each 8 value frame is:

| dim | purpose                        |
| --- | ------------------------------ |
| 0   | racket position, x             |
| 1   | racket position, y             |
| 2   | racket velocity, x             |
| 3   | racket velocity, y             |
| 4   | ball position, x               |
| 5   | ball position, y               |
| 6   | ball velocity, x               |
| 7   | ball velocity, y               |

The two rackets see mirrored observations of the same world. This way the policy does not need the info if it is on the left or right side and why a single shared policy works for both
of them.

The output of the policy (action space) and the input of the env is a (2, 2) float64
matrix, clipped to [-1, 1]. The first dimension is again the racket index. The latter is the movement kind index.

| dim | purpose                                     |
| --- | ------------------------------------------- |
| 0   | movement toward / away from the net         |
| 1   | jump                                        |

### Solve condition

From the documentation:

The task is episodic, and in order to solve the environment, your agents must get an
average score of +0.5 (over 100 consecutive episodes, after taking the maximum over
both agents). Specifically,
- After each episode, we add up the rewards that each agent received (without
  discounting), to get a score for each agent. This yields 2 (potentially different)
  scores. We then take the maximum of these 2 scores. This yields a single score for each episode.

The environment is considered solved, when the average (over 100 episodes) of those
scores is at least +0.5.

Note this is a different reduction from project 2, which averaged over the 20 arms.
Here it is a max over the 2 rackets, so the printed score is the project's own metric.

### Installing dependencies

Really only pytorch, numpy and the tennis environment.

Create and activate the conda env:

```bash
conda env create -f environment.yml
conda activate p3-collab-compet

# --no-deps to avoid pip installing tensorflow etc. (a unityagents dependency)
pip install --no-deps unityagents==0.4.0

```

Matplotlib is in there as well, for the learning curve plot. The rest (grpcio, pillow,
protobuf) is only what `unityagents` needs to talk to the Unity binary. Two versions
are pinned: protobuf 3.20.3, because the generated `*_pb2.py` files are too old for
protobuf 4, and numpy < 2, because `unityagents` still uses `np.float_`.

The Tennis binary is in `Tennis_Linux/`. Both scripts look there first and fall back
to `../Tennis_Linux`. `--binary` overrides it.
