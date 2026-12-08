
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class ActorCritic(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()

        # Shared feature extraction
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )

        # Actor: action probabilities (via logits)
        self.actor = nn.Linear(128, action_dim)

        # Critic: state value
        self.critic = nn.Linear(128, 1)
   

    def forward(self, state):
        features = self.shared(state)

        action_logits = self.actor(features)
        state_value = self.critic(features)

        return action_logits, state_value
'''    
def select_action(model, state):

    state = torch.tensor(state, dtype=torch.float32)

    logits, value = model(state)

    dist = Categorical(logits=logits)

    action = dist.sample()
    
    log_prob = dist.log_prob(action)

    return action.item(), log_prob, value

def train_actor_critic(
    env,
    episodes=3000,
    gamma=0.99,
    learning_rate=0.001
):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    model = ActorCritic(state_dim, action_dim).to(device)


    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate
    )
 
    episode_rewards = []

    for episode in range(episodes):

        state, info = env.reset()
        done = False
        total_reward = 0

        while not done:

            state_tensor = torch.tensor(
                state, dtype=torch.float32
            ).unsqueeze(0).to(device)

            # Actor and Critic predictions
            logits, value = model(state_tensor)

            # Actor selects an action
            distribution = Categorical(logits=logits)
            action, log_prob, value = select_action(model, state)

            #log_prob = distribution.log_prob(action)
            entropy = distribution.entropy()

            # Execute action
            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            done = terminated or truncated

            # Critic evaluates next state
            next_tensor = torch.tensor(
                next_state, dtype=torch.float32
            ).unsqueeze(0).to(device)

            with torch.no_grad():
                _, next_value = model(next_tensor)

                # Bootstrap on truncation, not true termination
                target = reward + gamma * (
                    0.0 if terminated else next_value.item()
                )

            # TD advantage
            advantage = target - value.squeeze()

            # Actor loss
            actor_loss = -log_prob.squeeze() * advantage.detach()

            # Critic loss
            critic_loss = F.mse_loss(
                value.squeeze(),
                torch.tensor(target, device=device)
            )

            # Encourage exploration
            loss = (
                actor_loss
                + 0.5 * critic_loss
                - 0.01 * entropy.squeeze()
            )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            state = next_state
            total_reward += reward

        episode_rewards.append(total_reward)

        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])

            print(
                f"Episode {episode+1}, "
                f"Average Reward: {avg_reward:.2f}"
            )

    return model, episode_rewards
'''