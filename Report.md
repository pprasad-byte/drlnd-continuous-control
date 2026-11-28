# Report: DDPG on Reacher (20 agents)

## Result

- **Solved in 112 episodes.** The 100-episode average was 30.18 over episodes 113–212.
- **Evaluation:** the saved actor scores **37.76** on average over 3 test episodes with exploration noise off.

![Training scores](scores.png)

## Learning algorithm

**DDPG (Deep Deterministic Policy Gradient)** is an off-policy actor-critic method for continuous actions.

- **Actor μ(s):** maps a state directly to an action.
- **Critic Q(s, a):** estimates the return for a state-action pair. It is trained toward the target `r + γ·Q'(s', μ'(s'))·(1 − done)`.
- **Actor update:** gradient ascent on `Q(s, μ(s))`, so the actor moves in the direction the critic scores higher.
- **Target networks** μ' and Q' track the local networks with a soft update `θ' ← τθ + (1−τ)θ'`.
- **Exploration:** Ornstein-Uhlenbeck noise is added to the actions.

### Changes for 20 agents

- **Shared learning:** one actor, one critic and one replay buffer are shared by all 20 arms. Every step adds 20 transitions.
- **Learning schedule:** 10 learning passes every 20 environment steps, rather than one per step. That's about 1 update per 40 transitions, which keeps the critic stable.
- **Critic gradient clipping** at a norm of 1.
- **Decaying noise:** the noise is scaled by ε, which drops linearly from 1.0 to a floor of 0.05, reached at about episode 190.
- **Gaussian OU increments:** the lesson code drew from uniform [0, 1), which biased the noise in one direction.

## Network architecture

| Network | Layers |
|---|---|
| Actor | 33 → 256 (BatchNorm, ReLU) → 128 (ReLU) → 4 (tanh) |
| Critic | state 33 → 256 (BatchNorm, ReLU); concatenate 4 actions → 128 (ReLU) → 1 |

Hidden layers are initialized uniformly in ±1/√fan_in. The output layers use ±3e-3. Batch norm handles the unnormalized states, some of which reach about ±10.

## Hyperparameters

| Parameter | Value |
|---|---|
| Replay buffer | 1e6 |
| Batch size | 128 |
| γ (discount) | 0.99 |
| τ (soft update) | 1e-3 |
| Actor learning rate | 1e-3 |
| Critic learning rate | 1e-3 |
| Critic weight decay | 0 |
| Learn every / passes | 20 steps / 10 |
| Gradient clip (critic) | 1.0 |
| OU θ / σ | 0.15 / 0.1 |
| Noise ε decay | 1e-5 per pass (floor 0.05) |

## Attempt history

| Attempt | Changes | Outcome |
|---|---|---|
| 1 | Actor lr 1e-4, OU σ 0.2, ε decay 1e-6 | Plateaued at a score of ~2.5 by episode 56. Stopped. |
| 2 | Actor lr **1e-3**, OU σ **0.1**, ε decay **1e-5** | Slow until ~episode 90, then a steep climb. Score above 30 from episode 148, levelled off at ~38. **Solved in 112 episodes.** |

**Takeaway.** Attempt 1's actor learned too slowly, and its exploration noise stayed too large to show improvement. At σ 0.2 the noise was about ±0.37 per action dimension, and ε would still have been 0.85 at episode 300. A faster actor and smaller, decaying noise fixed both.

## Ideas for future work

- **Prioritized experience replay:** sample high-TD-error transitions more often to speed up the slow first 90 episodes.
- **D4PG:** a distributional critic plus N-step returns, which is generally faster and more stable on Reacher.
- **PPO or A2C:** on-policy methods that fit the 20 parallel agents naturally, for comparison.
- **Ablations and seeds:** remove batch norm, try Gaussian instead of OU noise, test other update schedules, and run multiple seeds to report variance.
- **Version 1 (one agent):** check that the same settings solve the single-agent environment.