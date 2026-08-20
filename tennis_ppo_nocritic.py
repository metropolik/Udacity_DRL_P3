"""PPO with no critic and no GAE on Unity Tennis. This is run H, and it solves it.
Scoring
=======
Project 3 scores an episode as the MAX over the two agents of the undiscounted
per-agent sum, and asks for 0.5 averaged over 100 consecutive episodes.

Usage
=====
    conda activate p2-continuous-control
    cd p3_collab-compet/experiments
    python tennis_ppo_nocritic.py

The defaults are the solving config. Watch a trained checkpoint play with

    python watch_tennis.py
"""

import argparse
import math
import os
import sys
import time
from collections import OrderedDict

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
P3_DIR = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(P3_DIR)

try:
    from unityagents import UnityEnvironment
except ImportError:  # the package is vendored, not installed
    sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
    from unityagents import UnityEnvironment

DEFAULT_BINARY = os.path.join(HERE, "Tennis_Linux", "Tennis.x86_64")
if not os.path.exists(DEFAULT_BINARY):  # not vendored, sitting next to the repo
    DEFAULT_BINARY = os.path.join(P3_DIR, "Tennis_Linux", "Tennis.x86_64")

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

SOLVE_SCORE = 0.5


class TennisEnv:
    """One Unity process holds both rackets and steps them in lockstep.

    Same interface as ReacherEnv in p2: the first axis of everything is the
    agent. There are 2 of them instead of 20.
    """

    def __init__(self, file_name=DEFAULT_BINARY, seed=0, no_graphics=True,
                 worker_id=0):
        self.env = UnityEnvironment(
            file_name=file_name, seed=seed, no_graphics=no_graphics,
            worker_id=worker_id,
        )
        self.brain_name = self.env.brain_names[0]
        brain = self.env.brains[self.brain_name]
        info = self.env.reset(train_mode=True)[self.brain_name]

        self.num_envs = len(info.agents)
        self.action_size = brain.vector_action_space_size
        self.state_size = info.vector_observations.shape[1]

    def reset(self, train_mode=True):
        info = self.env.reset(train_mode=train_mode)[self.brain_name]
        return info.vector_observations

    def step(self, actions):
        info = self.env.step(np.clip(actions, -1.0, 1.0))[self.brain_name]
        return (
            info.vector_observations,
            np.asarray(info.rewards, dtype=np.float64),
            np.asarray(info.local_done, dtype=bool),
        )

    def close(self):
        self.env.close()


class Policy(nn.Module):
    """Unchanged from p2 apart from the default sizes (24 -> 2)."""

    def __init__(self, state_size=24, action_size=2, hidden=128, std0=0.5):
        super(Policy, self).__init__()

        self.fc_net = nn.Sequential(
            OrderedDict(
                [
                    ("fc1", nn.Linear(state_size, hidden)),
                    ("relu1", nn.ReLU()),
                    ("fc2", nn.Linear(hidden, hidden)),
                    ("relu2", nn.ReLU()),
                    ("fc3", nn.Linear(hidden, action_size)),
                ]
            )
        )
        self.tanh = nn.Tanh()

        # state-independent spread, one per action dim, learned
        self.log_std = nn.Parameter(
            torch.full((action_size,), math.log(std0), dtype=torch.float32)
        )
        self.log_std_min, self.log_std_max = -2.0, 0.5

        self.apply(self._he_init)
        nn.init.uniform_(self.fc_net.fc3.weight, -0.01, 0.01)
        nn.init.zeros_(self.fc_net.fc3.bias)

    @staticmethod
    def _he_init(module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        """states -> (mean, std)"""
        mean = self.tanh(self.fc_net(x))
        std = torch.exp(
            torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        )
        return mean, std.expand_as(mean)

    def distribution(self, x):
        mean, std = self(x)
        return torch.distributions.Normal(mean, std)

    def act(self, states):
        """Sample actions for one timestep. Returns detached numpy, as pi_old."""
        with torch.no_grad():
            dist = self.distribution(states)
            actions = dist.sample()
            log_probs = dist.log_prob(actions).sum(-1)
        return actions.cpu().numpy(), log_probs.cpu().numpy()


def states_to_log_prob(policy, states, actions):
    """(T, n, S) -> (T, n) log pi(a|s), plus the per-sample entropy."""
    flat_states = states.view(-1, states.shape[-1])
    flat_actions = actions.view(-1, actions.shape[-1])

    dist = policy.distribution(flat_states)
    log_probs = dist.log_prob(flat_actions).sum(-1)
    entropy = dist.entropy().sum(-1)

    return log_probs.view(states.shape[:-1]), entropy.view(states.shape[:-1])


def collect_episode(envs, policy, tmax):
    """One Tennis episode. Returns (states, actions, log_probs, rewards)."""
    state_list, action_list, log_prob_list, reward_list = [], [], [], []

    states = envs.reset(train_mode=True)

    for _ in range(tmax):
        batch_input = torch.as_tensor(states, dtype=torch.float32, device=device)
        actions, log_probs = policy.act(batch_input)
        next_states, rewards, dones = envs.step(actions)

        state_list.append(states)
        action_list.append(actions)
        log_prob_list.append(log_probs)
        reward_list.append(rewards)

        states = next_states

        # both rackets die together when the ball lands, but do not rely on it
        if dones.any():
            break

    return (
        np.asarray(state_list, dtype=np.float32),
        np.asarray(action_list, dtype=np.float32),
        np.asarray(log_prob_list, dtype=np.float32),
        np.asarray(reward_list, dtype=np.float64),
    )


def collect_round(envs, policy, tmax=1001, n_rollouts=1):
    """`n_rollouts` episodes, padded to the longest and stacked on the batch axis.

    Returns states (T, N, S), actions (T, N, A), old_log_probs (T, N),
    rewards (T, N), mask (T, N) and the list of per-episode per-agent scores,
    where N = n_rollouts * num_envs.
    """
    episodes = [collect_episode(envs, policy, tmax) for _ in range(n_rollouts)]

    n_ag = envs.num_envs
    T = max(ep[0].shape[0] for ep in episodes)
    N = n_rollouts * n_ag

    states = np.zeros((T, N, envs.state_size), dtype=np.float32)
    actions = np.zeros((T, N, envs.action_size), dtype=np.float32)
    old_log_probs = np.zeros((T, N), dtype=np.float32)
    rewards = np.zeros((T, N), dtype=np.float64)
    mask = np.zeros((T, N), dtype=np.float32)

    ep_scores = []
    for k, (S, A, LP, R) in enumerate(episodes):
        t = S.shape[0]
        sl = slice(k * n_ag, (k + 1) * n_ag)
        states[:t, sl] = S
        actions[:t, sl] = A
        old_log_probs[:t, sl] = LP
        rewards[:t, sl] = R
        mask[:t, sl] = 1.0
        ep_scores.append(R.sum(axis=0))

    return states, actions, old_log_probs, rewards, mask, ep_scores


def discounted_returns(rewards, discount):
    """(T, N) rewards -> (T, N) discounted future returns. Padding is 0, so the
    recursion stays correct past the end of a short episode."""
    G = rewards.copy()
    for t in reversed(range(len(rewards) - 1)):
        G[t] += discount * G[t + 1]
    return G


def normalize_returns(G):
    """The stand-in for the critic: p2's two lines

        G -= G.mean(axis=1, keepdims=True)
        G /= G.std(axis=1, keepdims=True) + 1e-10
    """
    G = G - G.mean(axis=1, keepdims=True)
    G = G / (G.std(axis=1, keepdims=True) + 1e-10)
    return G


def clipped_surrogate(policy, old_log_probs, states, actions, advantages, mask,
                      epsilon=0.1, beta=0.01):
    """Returns a SCALAR tensor carrying grad_fn, to be MAXIMIZED.

    Shapes:
        states        (T, N, 24)   raw Unity observations
        actions       (T, N, 2)    unclipped Gaussian samples
        old_log_probs (T, N)       detached, summed over action dims
        advantages    (T, N)       normalize_returns(discounted_returns(...))
        mask          (T, N)       1 where the step was really taken
    """
    G = torch.as_tensor(np.asarray(advantages), dtype=torch.float32, device=device)
    states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device)
    actions = torch.as_tensor(np.asarray(actions), dtype=torch.float32, device=device)
    old_log_probs = torch.as_tensor(np.asarray(old_log_probs), dtype=torch.float32,
                                    device=device)
    mask = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=device)

    new_log_probs, entropy = states_to_log_prob(policy, states, actions)

    # PPO: ratio = new_probs / old_probs. Same thing, in log space.
    ratio = torch.exp(new_log_probs - old_log_probs)
    l_clip = torch.min(ratio * G, torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * G)

    per_step = l_clip + beta * entropy
    # mean over the steps that actually happened
    return (per_step * mask).sum() / mask.sum().clamp(min=1.0)


def train(
    envs,
    rounds=2500,
    tmax=1001,
    rollouts_per_round=16,
    discount_rate=0.99,
    epsilon=0.1,
    epsilon_decay=1.0,
    beta=0.01,
    beta_decay=1.0,
    sgd_epoch=4,
    lr=3e-4,
    hidden=128,
    std0=0.5,
    seed=1234,
    print_every=25,
    plot_every=100,
    checkpoint_path="tennis_ppo_nocritic.policy",
    plot_path="tennis_ppo_nocritic.png",
    resume_from=None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    policy = Policy(
        state_size=envs.state_size,
        action_size=envs.action_size,
        hidden=hidden,
        std0=std0,
    ).to(device)

    if resume_from is not None:
        chkpt = torch.load(resume_from, map_location=device, weights_only=False)
        policy.load_state_dict(chkpt["policy"])
        print("Resuming from checkpoint:", resume_from)

    optimizer = optim.Adam(policy.parameters(), lr=lr)

    print("device:", device)
    print("agents: {0:d}  rollouts/round: {1:d}  batch axis: {2:d}"
          .format(envs.num_envs, rollouts_per_round,
                  envs.num_envs * rollouts_per_round))
    print("rounds: {0:d}  sgd_epoch: {1:d}  lr: {2:g}  beta: {3:g}  eps: {4:g}"
          .format(rounds, sgd_epoch, lr, beta, epsilon))

    episode_scores = []      # max over the two agents, one per episode
    best_avg100 = -np.inf
    solved_at = None
    t_start = time.time()

    for r in range(rounds):
        states, actions, old_log_probs, rewards, mask, ep_scores = collect_round(
            envs, policy, tmax=tmax, n_rollouts=rollouts_per_round
        )

        for s in ep_scores:
            episode_scores.append(float(np.max(s)))

        advantages = normalize_returns(
            discounted_returns(rewards, discount_rate))

        for _ in range(sgd_epoch):
            L = -clipped_surrogate(
                policy, old_log_probs, states, actions, advantages, mask,
                epsilon=epsilon, beta=beta,
            )
            optimizer.zero_grad()
            L.backward()
            optimizer.step()
            del L

        epsilon *= epsilon_decay
        beta *= beta_decay

        avg100 = float(np.mean(episode_scores[-100:]))
        if len(episode_scores) >= 100:
            best_avg100 = max(best_avg100, avg100)
            if solved_at is None and avg100 >= SOLVE_SCORE:
                solved_at = len(episode_scores)
                print("*** solved: avg100 = {0:.3f} after {1:d} episodes "
                      "({2:d} rounds, {3:.0f}s)".format(
                          avg100, solved_at, r + 1, time.time() - t_start))

        if (r + 1) % print_every == 0:
            with torch.no_grad():
                std = torch.exp(
                    torch.clamp(policy.log_std, policy.log_std_min,
                                policy.log_std_max)
                ).mean().item()
            print("Round: {0:d}, episodes: {1:d}, score: {2:.3f}, avg100: {3:.3f}, "
                  "len: {4:.0f}, std: {5:.3f}, beta: {6:.4f}, {7:.0f}s".format(
                      r + 1, len(episode_scores),
                      float(np.mean([np.max(s) for s in ep_scores])), avg100,
                      mask.sum() / (rollouts_per_round * envs.num_envs),
                      std, beta, time.time() - t_start))
            sys.stdout.flush()

        torch.save({"policy": policy.state_dict()}, checkpoint_path)

        # keep the curve on disk too, so a run that is interrupted - or still
        # going - always has an up to date plot next to its checkpoint
        if (r + 1) % plot_every == 0:
            save_score_plot(episode_scores, plot_path, rollouts_per_round,
                            verbose=False)

    print("final avg100: {0:.3f}   best avg100: {1:.3f}   solved at episode: {2}"
          .format(float(np.mean(episode_scores[-100:])), best_avg100,
                  solved_at if solved_at is not None else "never"))
    print("Saved checkpoint to", checkpoint_path)
    save_score_plot(episode_scores, plot_path, rollouts_per_round)

    return policy, episode_scores


def save_score_plot(episode_scores, output_path, rollouts_per_round,
                    verbose=True):
    import matplotlib.pyplot as plt

    scores = np.asarray(episode_scores)
    window = min(100, len(scores))
    rolling = (np.convolve(scores, np.ones(window) / window, mode="valid")
               if window > 0 else np.array([]))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(np.arange(1, len(scores) + 1), scores, color="#b8b8b4",
            linewidth=0.7, label="Episode score (max over the 2 agents)")
    ax.plot(np.arange(window, window + len(rolling)), rolling,
            color="#1f77b4", linewidth=2.0, label="{}-episode mean".format(window))
    ax.axhline(SOLVE_SCORE, color="#d62728", linewidth=1.0, linestyle="--",
               label="solved (+0.5)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Score")
    ax.set_title("PPO without critic/GAE on Tennis "
                 "({} rollouts/round)".format(rollouts_per_round))
    ax.grid(True, color="#e6e6e2", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print("Saved score plot to", output_path)


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2500,
                        help="PPO updates, not episodes")
    parser.add_argument("--rollouts-per-round", type=int, default=16,
                        help="episodes collected before each update. p2 used 1; "
                             "at 1 this algorithm does not learn Tennis at all")
    parser.add_argument("--tmax", type=int, default=1001)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--epsilon-decay", type=float, default=1.0,
                        help="p2 used 0.999, but p2 ran 1200 rounds and a Tennis "
                             "round is ~50x cheaper, so the same per-round decay "
                             "would close the trust region long before anything "
                             "was learned. 1.0 keeps the comparison meaningful.")
    parser.add_argument("--beta", type=float, default=0.01,
                        help="entropy bonus; 0 reproduces the current p2 script")
    parser.add_argument("--beta-decay", type=float, default=1.0,
                        help="p2 used 0.995; same reasoning as --epsilon-decay "
                             "(0.995^5000 is 0)")
    parser.add_argument("--sgd-epoch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--std0", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--print-every", type=int, default=25)
    parser.add_argument("--plot-every", type=int, default=100,
                        help="rounds between plot rewrites; the plot is\n"
                             "kept current so an interrupted run keeps it")
    parser.add_argument("--binary", default=DEFAULT_BINARY)
    parser.add_argument("--worker-id", type=int, default=0,
                        help="bump this to run trainings side by side")
    parser.add_argument("--checkpoint", default="tennis_ppo_nocritic.policy")
    parser.add_argument("--plot", default="tennis_ppo_nocritic_scores.png")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--graphics", action="store_true",
                        help="open the Unity window instead of running headless")
    parsed = parser.parse_args(args)

    envs = TennisEnv(
        file_name=parsed.binary,
        seed=parsed.seed,
        no_graphics=not parsed.graphics,
        worker_id=parsed.worker_id,
    )

    try:
        train(
            envs,
            rounds=parsed.rounds,
            tmax=parsed.tmax,
            rollouts_per_round=parsed.rollouts_per_round,
            discount_rate=parsed.discount,
            epsilon=parsed.epsilon,
            epsilon_decay=parsed.epsilon_decay,
            beta=parsed.beta,
            beta_decay=parsed.beta_decay,
            sgd_epoch=parsed.sgd_epoch,
            lr=parsed.lr,
            hidden=parsed.hidden,
            std0=parsed.std0,
            seed=parsed.seed,
            print_every=parsed.print_every,
            plot_every=parsed.plot_every,
            checkpoint_path=parsed.checkpoint,
            plot_path=parsed.plot,
            resume_from=parsed.checkpoint if parsed.resume else None,
        )
    finally:
        envs.close()


if __name__ == "__main__":
    main()
