
import torch
import torch.nn as nn
from torch.distributions import Categorical


class TabularPPOAgent:

    def __init__(
        self,
        rows=5,
        cols=5,
        cup_states=2,
        action_size=5,
        learning_rate=0.01,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        entropy_coef=0.001,
        value_coef=0.5
    ):

        self.rows = rows
        self.cols = cols
        self.cup_states = cup_states
        self.action_size = action_size

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

        # Policy preference table (logits)
        self.policy_table = nn.Parameter(
            torch.zeros(
                rows, cols, cup_states, action_size
            )
        )

        # State-value table
        self.value_table = nn.Parameter(
            torch.zeros(rows, cols, cup_states)
        )

        self.optimizer = torch.optim.Adam(
            [self.policy_table, self.value_table],
            lr=learning_rate
        )

    # Convert state into table indices
    def state_index(self, state):

        row, col, cup_full = state

        return (
            int(row),
            int(col),
            int(cup_full)
        )

    # Get action distribution and value
    def get_distribution(self, state):

        index = self.state_index(state)

        logits = self.policy_table[index]

        return Categorical(logits=logits)

    # Select action
    def select_action(self, state):

        index = self.state_index(state)

        distribution = self.get_distribution(state)

        action = distribution.sample()

        log_prob = distribution.log_prob(action)

        value = self.value_table[index]

        return (
            action.item(),
            log_prob.item(),
            value.item()
        )

    # Evaluate a batch of state-action pairs
    def evaluate_actions(self, states, actions):

        logits = self.policy_table[
            states[:, 0],
            states[:, 1],
            states[:, 2]
        ]

        values = self.value_table[
            states[:, 0],
            states[:, 1],
            states[:, 2]
        ]

        distribution = Categorical(logits=logits)

        log_probs = distribution.log_prob(actions)

        entropy = distribution.entropy()

        return log_probs, values, entropy

    # PPO update
    def update(
        self,
        states,
        actions,
        old_log_probs,
        advantages,
        returns,
        epochs=10,
        minibatch_size=64
    ):

        device = self.policy_table.device

        states = torch.as_tensor(
            states, dtype=torch.long, device=device
        )

        actions = torch.as_tensor(
            actions, dtype=torch.long, device=device
        )

        old_log_probs = torch.as_tensor(
            old_log_probs,
            dtype=torch.float32,
            device=device
        )

        advantages = torch.as_tensor(
            advantages,
            dtype=torch.float32,
            device=device
        )

        returns = torch.as_tensor(
            returns,
            dtype=torch.float32,
            device=device
        )

        # Normalize advantages
        if len(advantages) > 1:
            advantages = (
                advantages - advantages.mean()
            ) / (advantages.std(unbiased=False) + 1e-8)

        dataset_size = len(states)

        entropy_history = []
        policy_loss_history = []
        value_loss_history = []

        for _ in range(epochs):

            indices = torch.randperm(
                dataset_size,
                device=device
            )

            for start in range(
                0, dataset_size, minibatch_size
            ):

                batch = indices[
                    start:start + minibatch_size
                ]

                new_log_probs, values, entropy = (
                    self.evaluate_actions(
                        states[batch],
                        actions[batch]
                    )
                )

                # Probability ratio
                ratio = torch.exp(
                    new_log_probs - old_log_probs[batch]
                )

                # PPO clipped objective
                unclipped = (
                    ratio * advantages[batch]
                )

                clipped = (
                    torch.clamp(
                        ratio,
                        1 - self.clip_epsilon,
                        1 + self.clip_epsilon
                    )
                    * advantages[batch]
                )

                policy_loss = -torch.min(
                    unclipped,
                    clipped
                ).mean()

                # Critic loss
                value_loss = torch.mean(
                    (values - returns[batch]) ** 2
                )

                # Entropy bonus
                entropy_bonus = entropy.mean()

                # Combined loss
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - self.entropy_coef * entropy_bonus
                )

                self.optimizer.zero_grad()

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    [self.policy_table, self.value_table],
                    max_norm=0.5
                )

                self.optimizer.step()

                entropy_history.append(
                    entropy_bonus.item()
                )

                policy_loss_history.append(
                    policy_loss.item()
                )

                value_loss_history.append(
                    value_loss.item()
                )

        return {
            "entropy": sum(entropy_history) / max(1, len(entropy_history)),
            "policy_loss": sum(policy_loss_history) / max(1, len(policy_loss_history)),
            "value_loss": sum(value_loss_history) / max(1, len(value_loss_history))
        }
