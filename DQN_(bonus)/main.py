import numpy as np
import pygame
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from environment import WallE_RL, PygameInit, ACTIONS


# ============================================================================
# DQN Neural Network
# ============================================================================
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)


# ============================================================================
# Replay Buffer
# ============================================================================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


# ============================================================================
# DQN Agent
# ============================================================================
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Hyperparameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.0005
        self.batch_size = 64
        self.target_update_freq = 10

        # Networks
        self.policy_net = DQN(state_size, action_size).to(self.device)
        self.target_net = DQN(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.memory = ReplayBuffer(10000)
        self.steps = 0

    def get_state_vector(self, position, power, trash_state):
        """Convert state to vector format"""
        state = [
            position[0] / 4.0,  # Normalize row
            position[1] / 4.0,  # Normalize col
            power / 30.0,  # Normalize power
        ]
        # Add trash state (True/False for each trash)
        state.extend([1.0 if t else 0.0 for t in trash_state])
        return np.array(state, dtype=np.float32)

    def select_action(self, state, training=True):
        """Epsilon-greedy action selection"""
        if training and random.random() < self.epsilon:
            return random.choice(ACTIONS)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax().item()

    def train_step(self):
        """Train the network on a batch"""
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Current Q values
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))

        # Target Q values
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # Compute loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    def update_target_network(self):
        """Update target network"""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def update_epsilon(self):
        """Decay epsilon"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# ============================================================================
# Training Function
# ============================================================================
def train_dqn(episodes=2000, render_freq=100):
    env = WallE_RL()

    # State size: position (2) + power (1) + trash states (3)
    state_size = 6
    action_size = len(ACTIONS)

    agent = DQNAgent(state_size, action_size)

    episode_rewards = []
    losses = []

    print("Starting DQN training...")
    print(f"Device: {agent.device}")

    for episode in range(episodes):
        position, power = env.reset()
        trash_state = [True, True, True]  # All trash initially present
        state = agent.get_state_vector(position, power, trash_state)

        total_reward = 0
        episode_loss = []

        for step in range(200):
            # Select and execute action
            action = agent.select_action(state, training=True)
            next_position, reward, next_trash_state, done, next_power = env.step(action)

            next_state = agent.get_state_vector(next_position, next_power, next_trash_state)

            # Store transition
            agent.memory.push(state, action, reward, next_state, done)

            # Train
            loss = agent.train_step()
            if loss is not None:
                episode_loss.append(loss)

            total_reward += reward
            state = next_state
            agent.steps += 1

            if done:
                break

        episode_rewards.append(total_reward)

        # Update target network
        if episode % agent.target_update_freq == 0:
            agent.update_target_network()

        # Update epsilon
        agent.update_epsilon()

        # Logging
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:]) if len(episode_rewards) >= 50 else np.mean(episode_rewards)
            avg_loss = np.mean(episode_loss) if episode_loss else 0
            losses.append(avg_loss)
            print(
                f"Episode {episode}/{episodes} | Avg Reward: {avg_reward:.1f} | Epsilon: {agent.epsilon:.3f} | Loss: {avg_loss:.4f}")

    return agent, episode_rewards, losses


# ============================================================================
# Testing Function
# ============================================================================
def test_agent(agent, num_episodes=5, render=True, fps=2):
    env = WallE_RL()

    if render:
        screen, clock = PygameInit.initialization()

    episode_rewards = []

    print(f"\nTesting trained agent for {num_episodes} episodes...")

    for episode in range(num_episodes):
        position, power = env.reset()
        trash_state = [True, True, True]
        state = agent.get_state_vector(position, power, trash_state)

        total_reward = 0
        running = True

        while running:
            if render:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return episode_rewards

                env.render(screen)

            # Select action (no exploration)
            action = agent.select_action(state, training=False)

            # Execute action
            next_position, reward, next_trash_state, done, next_power = env.step(action)
            next_state = agent.get_state_vector(next_position, next_power, next_trash_state)

            total_reward += reward
            state = next_state

            if done:
                print(f"Test Episode {episode + 1} finished with reward: {total_reward:.0f}")
                episode_rewards.append(total_reward)
                running = False
                break

            if render:
                pygame.display.flip()
                clock.tick(fps)

    if render:
        pygame.quit()

    return episode_rewards


# ============================================================================
# Main Execution
# ============================================================================
if __name__ == "__main__":
    # Train the agent
    agent, train_rewards, losses = train_dqn(episodes=2000, render_freq=100)

    # Save model
    torch.save(agent.policy_net.state_dict(), 'dqn_walle_model.pth')
    print("\nModel saved as 'dqn_walle_model.pth'")

    # Test the agent
    test_rewards = test_agent(agent, num_episodes=5, render=True, fps=10)

    # Final results
    print("-" * 50)
    print(f"MEAN REWARD (DQN Agent): {np.mean(test_rewards):.1f}")
    print(f"Test Rewards: {[f'{r:.0f}' for r in test_rewards]}")
    print("-" * 50)

    # Grading
    mean_score = np.mean(test_rewards)
    if mean_score > 1300:
        print("Grade: 100% - Excellent!")
    elif mean_score > 1000:
        print("Grade: 70% - Good!")
    elif mean_score > 500:
        print("Grade: 50% - Acceptable")
    else:
        print("Grade: < 50% - Needs improvement")