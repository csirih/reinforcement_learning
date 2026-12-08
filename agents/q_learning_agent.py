
import numpy as np
import random


class QLearningAgent:

    def __init__(
        self,
        learning_rate=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995
    ):

        self.alpha = learning_rate
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: rows, columns, cup states, actions
        # 5 x 5 x 2 x 5 = 250 Q-values
        self.q_table = np.zeros((5, 5, 2, 5))

    def state_index(self, state):

        row, col, cup_full = state

        state_index = (
            int(row),
            int(col),
            int(cup_full)
        )

        if not (
            0 <= state_index[0] < 5
            and 0 <= state_index[1] < 5
            and state_index[2] in (0, 1)
        ):
            raise ValueError(f"Invalid state: {state}")

        return state_index

    def choose_action(self, state, explore=True):

        state = self.state_index(state)

        # Exploration: choose a random action
        if explore and random.random() < self.epsilon:
            return random.randint(0, 4)

        # Exploitation: select the action with the highest Q-value
        q_values = self.q_table[state]

        # Randomly select among equally good actions
        best_actions = np.flatnonzero(
            q_values == np.max(q_values)
        )

        return int(np.random.choice(best_actions))

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        terminated
    ):

        state = self.state_index(state)
        next_state = self.state_index(next_state)

        current_q = self.q_table[state + (action,)]

        # Do not bootstrap after a true terminal state
        if terminated:
            target = reward
        else:
            target = (
                reward
                + self.gamma * np.max(self.q_table[next_state])
            )

        # Calculate TD error
        td_error = target - current_q

        # Q-learning update
        self.q_table[state + (action,)] = (
            current_q + self.alpha * td_error
        )

        return td_error

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def get_q_values(self, state):

        state = self.state_index(state)

        return self.q_table[state]

    def save(self, filename="coffee_robot_q_table.npy"):

        np.save(filename, self.q_table)

    def load(self, filename="coffee_robot_q_table.npy"):

        self.q_table = np.load(filename)
