"""
rl_agent.py — Deep Q-Network (DQN) Agent (Pure NumPy Implementation)
=====================================================================
KEY CONCEPT (RL): Deep Q-Learning

Q-Learning tries to learn a function Q(state, action) → expected future reward.
The agent always picks the action with the highest Q-value (greedy policy).
Deep Q-Network (DQN) uses a neural network to approximate this Q-function,
allowing it to work with continuous state spaces (unlike tabular Q-learning).

The "double network trick" (main + target network) prevents runaway learning:
  - Main network: updated frequently, learns fast
  - Target network: updated slowly, provides stable learning targets

TRAINING STEP (Bellman Equation):
  Q_target(s, a) = r + γ * max_a'[ Q_target(s', a') ]   if not done
                 = r                                       if done (episode over)
  Loss = MSE( Q_main(s, a) - Q_target(s, a) )
  Minimize loss via gradient descent on the main network.

ε-GREEDY EXPLORATION:
  - With probability ε: pick a RANDOM action (explore the state space)
  - With probability 1-ε: pick the action with highest Q-value (exploit)
  - ε starts at 1.0 (fully random) and DECAYS each episode toward 0.05
    → Early training: mostly random, discovering new states
    → Late training: mostly following the learned policy
"""

import numpy as np
from agents.replay_buffer import ReplayBuffer
from config import RL_CONFIG, STATE_SIZE, ACTION_SIZE


# ─────────────────────────────────────────────────────────────────────────────
# NEURAL NETWORK (pure NumPy — no PyTorch/TF required)
# ─────────────────────────────────────────────────────────────────────────────
class NeuralNetwork:
    """
    A simple fully-connected neural network implemented from scratch using NumPy.

    Architecture: Input(6) → Dense(128, ReLU) → Dense(64, ReLU)
                           → Dense(32, ReLU) → Output(5, Linear)

    We use ReLU activations in hidden layers because:
    - They don't suffer from vanishing gradients
    - They're computationally cheap
    - They work well for value-function approximation
    """

    def __init__(self, layer_sizes: list, lr: float = 0.001, seed: int = None):
        """
        Args:
            layer_sizes: e.g. [6, 128, 64, 32, 5]
            lr          : Learning rate (step size for gradient descent)
        """
        self.layer_sizes = layer_sizes
        self.lr          = lr
        rng              = np.random.default_rng(seed)

        # ── Initialize weights and biases ────────────────────────────────────
        # He initialization: scale by sqrt(2/fan_in) — works well with ReLU
        self.weights = []
        self.biases  = []
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            scale  = np.sqrt(2.0 / fan_in)  # He init
            W = rng.normal(0, scale, (fan_in, layer_sizes[i+1])).astype(np.float32)
            b = np.zeros(layer_sizes[i+1], dtype=np.float32)
            self.weights.append(W)
            self.biases.append(b)

        # Store intermediate values needed for backpropagation
        self._cache = {}

    def relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU(x) = max(0, x) — clips negative values to zero."""
        return np.maximum(0.0, x)

    def relu_grad(self, x: np.ndarray) -> np.ndarray:
        """Derivative of ReLU: 1 where x > 0, else 0."""
        return (x > 0).astype(np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass: compute Q-values for each action given state x.

        Args:
            x: Input array of shape (batch_size, state_size) or (state_size,)

        Returns:
            Q-values of shape (batch_size, action_size) or (action_size,)
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)   # Add batch dimension if single sample

        self._cache['inputs'] = [x]   # Cache inputs at each layer for backprop

        current = x
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = current @ W + b                    # Linear transform
            is_last_layer = (i == len(self.weights) - 1)
            if is_last_layer:
                current = z                        # Output layer: linear (no activation)
            else:
                current = self.relu(z)             # Hidden layers: ReLU
            self._cache['inputs'].append(current)  # Cache post-activation values

        return current   # Shape: (batch_size, action_size)

    def backward(self, x: np.ndarray, target_q: np.ndarray) -> float:
        """
        Backward pass: compute gradients and update weights via Gradient Descent.

        Args:
            x        : Input states (batch_size, state_size)
            target_q : Target Q-values (batch_size, action_size)

        Returns:
            loss: Mean Squared Error between predicted and target Q-values
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)

        batch_size = x.shape[0]

        # ── Forward pass to get predictions ──────────────────────────────────
        predictions = self.forward(x)    # Shape: (B, action_size)

        # ── Compute loss (MSE) ───────────────────────────────────────────────
        diff = predictions - target_q    # Error at output layer
        loss = float(np.mean(diff ** 2))

        # ── Backward pass (gradient of loss w.r.t. each weight) ─────────────
        # Delta = gradient of loss w.r.t. pre-activation at output layer
        delta = 2.0 * diff / batch_size  # dLoss/dOutput = 2*(pred-target)/N

        # Traverse layers in reverse (output → input)
        for i in reversed(range(len(self.weights))):
            layer_input = self._cache['inputs'][i]  # Input to this layer

            # Gradient w.r.t. weights: dL/dW = input.T @ delta
            dW = layer_input.T @ delta
            # Gradient w.r.t. biases: dL/db = sum(delta, axis=0)
            db = delta.sum(axis=0)

            # Gradient w.r.t. this layer's input (needed for previous layer)
            if i > 0:  # No need to propagate past the first layer
                delta_input = delta @ self.weights[i].T
                # Apply ReLU gradient (chain rule)
                prev_output = self._cache['inputs'][i]  # Post-activation
                delta = delta_input * self.relu_grad(prev_output)

            # ── Update weights (Gradient Descent step) ───────────────────────
            self.weights[i] -= self.lr * np.clip(dW, -1.0, 1.0)  # Gradient clipping
            self.biases[i]  -= self.lr * np.clip(db, -1.0, 1.0)

        return loss

    def get_weights(self) -> list:
        """Return a deep copy of all weights and biases (for saving/target sync)."""
        return [(W.copy(), b.copy()) for W, b in zip(self.weights, self.biases)]

    def set_weights(self, weights: list):
        """Load weights into this network (used for target network updates)."""
        for i, (W, b) in enumerate(weights):
            self.weights[i] = W.copy()
            self.biases[i]  = b.copy()


# ─────────────────────────────────────────────────────────────────────────────
# DQN AGENT
# ─────────────────────────────────────────────────────────────────────────────
class DQNAgent:
    """
    Deep Q-Network agent for DVFS frequency selection.

    KEY COMPONENTS:
      1. Main Q-network     — predicts Q-values, trained frequently
      2. Target Q-network   — same arch, updated every N episodes for stability
      3. Replay buffer      — stores past (s,a,r,s',done) transitions
      4. ε-greedy policy    — balances exploration vs. exploitation
    """

    def __init__(self, config: dict = None, seed: int = None):
        cfg = config or RL_CONFIG

        self.lr             = cfg['lr']
        self.gamma          = cfg['gamma']
        self.epsilon        = cfg['epsilon_start']
        self.eps_end        = cfg['epsilon_end']
        self.eps_decay      = cfg['epsilon_decay']
        self.batch_size     = cfg['batch_size']
        self.target_update  = cfg['target_update']
        self.min_replay     = cfg.get('min_replay_size', 500)
        hidden_layers       = cfg['hidden_layers']

        # Full layer size list: [state_size, h1, h2, h3, action_size]
        layer_sizes = [STATE_SIZE] + list(hidden_layers) + [ACTION_SIZE]

        # ── Two networks (main trains every step, target updates every N eps) ─
        self.q_main   = NeuralNetwork(layer_sizes, lr=self.lr, seed=seed)
        self.q_target = NeuralNetwork(layer_sizes, lr=self.lr, seed=seed)

        # Initialize target network with same weights as main network
        self.q_target.set_weights(self.q_main.get_weights())

        # ── Experience Replay ─────────────────────────────────────────────────
        self.memory = ReplayBuffer(
            capacity=cfg['buffer_size'],
            seed=seed
        )

        # ── Tracking ──────────────────────────────────────────────────────────
        self.total_steps    = 0
        self.episode_count  = 0
        self.loss_history   = []    # MSE loss per training step
        self.q_val_history  = []    # Mean Q-value per episode (shows learning)
        self.epsilon_history= []    # ε value at start of each episode

        self._rng = np.random.default_rng(seed)

    def select_action(self, state: np.ndarray) -> int:
        """
        ε-greedy action selection:
          - With probability ε → random action (EXPLORATION)
          - Otherwise         → argmax Q(state, ·) (EXPLOITATION)

        Args:
            state: Current observation vector (shape: [6])

        Returns:
            action: Integer in [0, ACTION_SIZE-1]
        """
        if self._rng.random() < self.epsilon:
            # Explore: try a random frequency
            return int(self._rng.integers(0, ACTION_SIZE))
        else:
            # Exploit: pick the action with the highest predicted Q-value
            q_vals = self.q_main.forward(state.reshape(1, -1))[0]
            return int(np.argmax(q_vals))

    def store_transition(self, state, action, reward, next_state, done):
        """Add one experience tuple to the replay buffer."""
        self.memory.push(state, action, reward, next_state, done)
        self.total_steps += 1

    def train_step(self) -> float:
        """
        Sample a mini-batch and perform one gradient descent step.
        Returns the training loss, or 0.0 if not ready yet.

        BELLMAN UPDATE EQUATION:
          Q(s, a) ← Q(s, a) + α * [ r + γ * max_a' Q_target(s', a') - Q(s, a) ]

        Here we compute this as a batch MSE loss and minimize it via backprop.
        """
        # Don't train until we have enough diverse experiences
        if not self.memory.is_ready(self.min_replay):
            return 0.0

        # ── Sample a random mini-batch ────────────────────────────────────────
        states, actions, rewards, next_states, dones = \
            self.memory.sample(self.batch_size)

        # ── Current Q-values for all actions ─────────────────────────────────
        current_q = self.q_main.forward(states)       # shape: (B, 5)

        # ── Target Q-values using the target network ──────────────────────────
        next_q    = self.q_target.forward(next_states)# shape: (B, 5)

        # Bellman target: r + γ * max_a'[Q_target(s', a')]  (if not done)
        #                 r                                   (if done)
        max_next_q = np.max(next_q, axis=1)           # shape: (B,)
        td_targets  = rewards + self.gamma * max_next_q * (1.0 - dones)

        # ── Build the full target Q-matrix ───────────────────────────────────
        # Only update Q-values for the actions that were actually taken.
        # Leave Q-values for other actions unchanged → no gradient for them.
        target_q = current_q.copy()                   # start from current preds
        for i, a in enumerate(actions):
            target_q[i, a] = td_targets[i]            # update only taken action

        # ── Gradient descent step ─────────────────────────────────────────────
        loss = self.q_main.backward(states, target_q)
        self.loss_history.append(loss)

        return loss

    def decay_epsilon(self):
        """
        Reduce exploration rate after each episode.
        ε_new = max(ε_end, ε_current × ε_decay)
        """
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)
        self.epsilon_history.append(self.epsilon)
        self.episode_count += 1

    def sync_target_network(self):
        """
        Copy weights from the main network to the target network.
        Called every `target_update` episodes to provide stable training targets.
        """
        self.q_target.set_weights(self.q_main.get_weights())

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Return Q-values for all actions for a given state."""
        return self.q_main.forward(state.reshape(1, -1))[0]

    def get_weights_as_flat_array(self) -> np.ndarray:
        """Serialize all network weights to a flat array (for downloading)."""
        parts = []
        for W, b in self.q_main.get_weights():
            parts.append(W.flatten())
            parts.append(b.flatten())
        return np.concatenate(parts)

    def reset_for_new_training(self, config: dict = None):
        """Re-initialize agent for a fresh training run."""
        self.__init__(config=config)
