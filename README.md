# Continuous Control: DDPG on Unity Reacher (20 agents)

Training a double-jointed robotic arm to track a moving target using **Deep Deterministic Policy Gradients (DDPG)**. Project 2 of the Udacity Deep Reinforcement Learning Nanodegree.

**Result:** solved in **112 episodes** (100-episode average of 30.18 over episodes 113–212). The trained policy scores **37.76** on average with exploration noise turned off.

![Training scores](scores.png)

---

## The environment

The [Reacher](https://github.com/Unity-Technologies/ml-agents) environment is built with Unity ML-Agents.

| | |
|---|---|
| **Agents** | 20 identical arms, each in its own copy of the environment (version 2) |
| **State space** | 33 continuous variables per agent: position, rotation, velocity and angular velocity of the arm |
| **Action space** | 4 continuous values per agent: torques applied to the two joints, each in [-1, 1] |
| **Reward** | +0.1 for every step the agent's hand is inside the moving goal sphere |
| **Episode length** | ~1,000 steps (maximum score ≈ 40) |

**Solving criterion.** After each episode, each agent's undiscounted rewards are summed, and the 20 scores are averaged into one episode score. The environment is solved when the average of those episode scores over 100 consecutive episodes is **at least +30**.

---

## Repository contents

| File | Purpose |
|---|---|
| `Continuous_Control.ipynb` | Main notebook: environment setup, training loop, score plot, evaluation of the trained agent |
| `ddpg_agent.py` | DDPG agent: shared replay buffer, Ornstein-Uhlenbeck noise, learning updates, soft target updates; all hyperparameters at the top |
| `model.py` | Actor and critic neural networks (PyTorch) |
| `checkpoint_actor.pth` | Trained actor weights |
| `checkpoint_critic.pth` | Trained critic weights |
| `scores.npy`, `scores.png` | Per-episode training scores and the plot above |
| `Report.md` | Description of the algorithm, hyperparameters, results and ideas for future work |

---

## Getting started

### 1. Set up Python

```bash
git clone https://github.com/pprasad-byte/drlnd-continuous-control.git
cd drlnd-continuous-control
pip install -r requirements.txt
pip install torch
pip install .            # installs the bundled unityagents package
```

Tested with Python 3.11 and PyTorch 2.15. The `unityagents` package bundled here is from ML-Agents v0.4; it requires `protobuf` and `grpcio` (both listed in `requirements.txt`).

### 2. Download the Unity environment (20-agent version)

Download the build for your OS and unzip it into the repository folder:

- Linux: [Reacher_Linux.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher_Linux.zip)
- Linux, headless (no display, e.g. cloud servers): [Reacher_Linux_NoVis.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher_Linux_NoVis.zip)
- Mac OSX: [Reacher.app.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher.app.zip)
- Windows (64-bit): [Reacher_Windows_x86_64.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher_Windows_x86_64.zip)

Then update the `file_name` path in the notebook's environment-loading cell to point at the unzipped build, e.g. `Reacher.app` on Mac or `Reacher_Linux/Reacher.x86_64` on Linux.

---

## Instructions

Open `Continuous_Control.ipynb` and run the cells in order:

1. **Setup and environment:** install the packages, load the environment, and inspect the state and action spaces.
2. **Training:** create the agent and run `ddpg(n_episodes=500)`. Training stops automatically once solved. Weights and scores are saved every few episodes. On a GPU it takes about 22 seconds per episode, roughly 80 minutes in total.
3. **Plot:** load `scores.npy` and draw the score curve with the solve point.
4. **Evaluate:** load `checkpoint_actor.pth` and run the trained policy with no exploration noise.

To use the trained agent without retraining, skip step 2 and run steps 3–4.

---

## Troubleshooting

- **`env.close()` cannot be undone.** Reopening the environment in the same kernel fails, so restart the kernel. If a "zombie" Unity process is left behind, the cleanup cell at the top of the notebook kills it.
- **`sys` has no attribute `get_int_max_str_digits`** (Python 3.11.0 release candidates only). Recent PyTorch versions call a function that was added in the final 3.11.0 release. `ddpg_agent.py` includes a small shim that supplies it. If you hit a `Duplicate dispatch rule` error after the first failure, restart the kernel.
- **`No module named 'torch'` right after installing.** The kernel started before the user site-packages folder existed. Restart the kernel; the notebook's setup cell also adds that folder to `sys.path`.
- **Udacity Workspace:** packages installed with pip live outside `/home/workspace` and are wiped when the workspace restarts. Re-run the setup cell after each restart.

---

## Report

See [`Report.md`](Report.md) for the learning algorithm, network architecture, hyperparameters, attempt history and ideas for future work.