
## Description of the implementation

For project 2 I solved the Reacher task with a PPO that has no critic and no GAE, using
only a monte carlo baseline: the discounted return normalized per timestep across the
20 parallel arms. The obvious question for project 3 was whether that same code also
solves the Tennis task.

Tl;dr: the algorithm transfers unchanged, under the condition that the batch size per PPO iteration is increased to reacher like levels.
Reacher gave the baseline 20 arms per timestep. Tennis has 2 agents. Collecting 16
episodes per PPO update instead of 1 is the entire fix.

## Learning Algorithm

Same PPO as project 2: clipped surrogate, 4 SGD steps per trajectory unroll, a monte carlo baseline instead of a critic, and the entropy bonus.
The overall code template is still very similar to pong-PPO.ipynb from the udacity deep-rl course repo. Which is where I implemented PPO for the first time.

Both rackets share one policy. They already are two rows of the batch axis, exactly
like the 20 Reacher arms were, and because their observations are mirrored the task
looks identical from either side. So the multi-agent part needed no special handling.

### The baseline detail that decides it

Tennis episodes have different lengths and Reacher's never did (always exactly 1001
steps) so several episodes per round have to be padded to the longest one and carry a
mask. That forces a choice project 2 never had to make: what do the finished
trajectories contribute to the per timestep mean and std?

My first instinct was to mask them out, since they are padding. That is wrong, and it
costs the task. The padded slots are not missing data. A finished episode collects
nothing more, so its discounted future return really is 0. 

If only few games are still alive at higher iterations, when normalizing with masking, that would lead to the std divide to amplify noise.
It therefore makes sense but was also empirically validated that normalization should be done before masking.

The mask is still needed in the loss though, so that padded steps contribute no gradient.

### The entropy term

Project 2 shipped without the entropy bonus because the task was already solved without
it. Here it goes back in. It is what keeps the policy from collapsing into the
saturated state described above, and it is worth roughly +0.02 average score on its own
even in the runs that never solve.

## Chosen hyperparameters

Most of this is unchanged from project 2:

| | |
| --- | --- |
| rollouts per round | 16 (project 2 used 1 because the environment already provided 20 per rollout) |
| SGD steps per round | 4 |
| learning rate | 3e-4, constant |
| discount | 0.99 |
| epsilon | 0.1, no decay |
| entropy beta | 0.01, no decy |
| initial action std | 0.5, learned, state independent |

The two decays are the one deliberate difference. Project 2 used epsilon_decay 0.999
and beta_decay 0.995 per update over 1200 updates.  

I also dropped the learning rate schedule from project 2 and just left it at 3e-4.

# Model Architecture

Unchanged from project 2 apart from the input and output widths. Simple 3 layer
ReLU-MLP with a TanH head, hidden dimensions 128, so (24-128-128-2). The weights and
biases of the first two layers are initalized with a He distribution. The
last layer is initialized with a uniform distribution at 0.01 gain and the biases set
to 0, which keeps the pre-tanh mean near zero so the head starts with a live gradient.

The action standard deviation is a single learned parameter per action dimension,
state independent, initialized at 0.5 and clamped to [exp(-2), exp(0.5)].

# Plot of rewards

![Learning curve](tennis_ppo_nocritic.png)

The environment is solved (100 episode average >= +0.5) at episode 11648, which is
round 728, about 13 minutes on my machine. The run above continues to episode 27200 to
show what happens afterwards: the average keeps climbing to roughly 1.3 by episode
17000 and then oscillates between about 1.0 and 1.5 without a clear trend.

# Outlook future ideas

- Add a critic with GAE. This removes the whole padding/masking question, since
  bootstrapping handles termination through the terminal mask in the TD target
  instead of through a hand-chosen normalization convention. It should also be far
  more sample efficient.
- Instead of mirroring the input space so the policy isn't aware of left-right, make the policy aware and give a additional input of -1 or +1.
- More rollouts per round still. 32 also solves, and I never found the point where it
  stops helping. Ofcourse, more rollouts decreases training speed. It would be
  interestinng to know if where the sweet spot between learning speed and rollout speed is.
  Is it better to have a higher batch size and therfore a steeper learning curve? Or smaller
  mini batch size and and train more PPO iterations overall?
- Learning rate scheduler to see if converge at a higher average
