# Deep Q-Network (DQN) Agent for Atari Breakout

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-Atari-0081A5)
![License](https://img.shields.io/badge/License-MIT-green)

A **Double Deep Q-Network** reinforcement-learning agent that learns to play `ALE/Breakout-v5` directly from raw pixels, implemented in PyTorch with Gymnasium and the Arcade Learning Environment.

## Approach

The agent follows the DeepMind DQN recipe with the Double-DQN target to reduce overestimation bias:

- **Preprocessing:** 84x84 grayscale frames, frame-skip of 4, and a 4-frame stack for temporal context
- **Q-network:** three convolutional layers into two fully connected layers, mapping stacked frames to action values
- **Experience replay:** a 200k-transition buffer sampled in minibatches to decorrelate updates
- **Target network:** a periodically synced copy of the Q-network for stable bootstrapping
- **Exploration:** epsilon-greedy with linear decay from 1.0 to 0.1
- **Stability:** reward clipping, Huber (smooth L1) loss, and gradient-norm clipping

## Training and evaluation

The agent trains for hundreds of thousands of environment steps, logging episode rewards. It is then evaluated greedily over 10 test episodes, with a reward-per-episode plot.

| Metric | Value |
|--------|-------|
| Average test reward (10 episodes) | ~10.3 |
| Best test episode | 17 |

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook dqn_atari_breakout.ipynb
```

Note: training from scratch is compute-intensive and benefits greatly from a GPU.

## Tech stack

PyTorch, Gymnasium (Atari), ale-py, NumPy, and Matplotlib.

## License

Released under the MIT License. See [LICENSE](LICENSE).
