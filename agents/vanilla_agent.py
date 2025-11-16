from collections import defaultdict
import gymnasium as gym
import numpy as np


class BlackjackAgent:
    def __init__(
        self,
        env: gym.Env,
        learning_rate: float,
        initial_epsilon: float,
        final_epsilon: float,
        epsilon_decay: float,
        discount_factor: float = 0.95,
    ):
        self.env = env
        self.lr = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = final_epsilon

        self.q_table = defaultdict(lambda: np.zeros(env.action_space.n))

        self.training_error = []

    def get_action(self, state: tuple[int, int, bool]) -> int:
        # Exploration vs. exploitation
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            return np.argmax(self.q_table[state])

    def update(
        self,
        state: tuple[int, int, bool],
        action: int,
        reward: int,
        next_state: tuple[int, int, bool],
        terminated: bool,
    ):
        # What the future Q-value is.
        future_q_value = (not terminated) * np.max(self.q_table[next_state])

        # What the current Q-value ideally should be, ie. the backup.
        backup = reward + self.discount_factor * future_q_value

        # How off the current Q-value is from the backup.
        td_error = backup - self.q_table[state][action]

        # Update the Q-value.
        self.q_table[state][action] = self.q_table[state][action] + (self.lr * td_error)

        self.training_error.append(td_error)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)
