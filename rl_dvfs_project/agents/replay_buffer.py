"""
replay_buffer.py — Experience Replay Memory for DQN
====================================================
KEY CONCEPT (RL): Experience Replay

The DQN algorithm stores past transitions (s, a, r, s', done) in a buffer
and samples RANDOM mini-batches to train on. This breaks the correlation
between consecutive experiences, which is critical for stable training.

Without replay: the network sees s[0], s[1], s[2], ... in order →
  correlated samples → unstable training (like memorizing vs. understanding).

With replay: the network sees random mixes of past experiences →
  decorrelated samples → stable, generalizable learning.

Think of it like a student who reviews random pages of their notes
instead of always reading linearly from the start.
"""

import numpy as np
from collections import deque
import random


class ReplayBuffer:
    """
    Fixed-size circular buffer that stores (state, action, reward, next_state, done)
    tuples and provides random mini-batch sampling.
    """

    def __init__(self, capacity: int = 10000, seed: int = None):
        """
        Args:
            capacity: Maximum number of transitions to remember.
                      When full, oldest experiences are discarded (FIFO).
            seed    : Random seed for reproducible sampling.
        """
        self.buffer   = deque(maxlen=capacity)   # deque auto-evicts oldest on overflow
        self.capacity = capacity

        if seed is not None:
            random.seed(seed)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool):
        """
        Store a single transition in the replay buffer.

        Args:
            state      : Observation before the action
            action     : Action taken (integer index)
            reward     : Reward received
            next_state : Observation after the action
            done       : True if the episode ended after this step
        """
        # Store as a tuple of numpy arrays / scalars
        self.buffer.append((
            np.array(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done),
        ))

    def sample(self, batch_size: int) -> tuple:
        """
        Randomly sample a mini-batch of transitions.

        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
            Each is a numpy array of shape (batch_size, ...).
        """
        assert len(self) >= batch_size, \
            f"Buffer has only {len(self)} samples, need {batch_size}"

        # Random sample WITHOUT replacement (each experience used once per batch)
        batch = random.sample(self.buffer, batch_size)

        # Unzip and stack into arrays for vectorized numpy operations
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.stack(states),                            # shape: (B, state_size)
            np.array(actions,    dtype=np.int64),        # shape: (B,)
            np.array(rewards,    dtype=np.float32),      # shape: (B,)
            np.stack(next_states),                       # shape: (B, state_size)
            np.array(dones,      dtype=np.float32),      # shape: (B,) — 1.0 or 0.0
        )

    def __len__(self) -> int:
        """Number of transitions currently stored."""
        return len(self.buffer)

    def is_ready(self, min_size: int) -> bool:
        """Returns True when we have enough samples to start training."""
        return len(self) >= min_size

    def clear(self):
        """Empty the replay buffer (used when resetting the agent)."""
        self.buffer.clear()
