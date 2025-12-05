import numpy as np
import pygame
import os
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt
from environment import WallE_RL, PygameInit, ACTIONS


# ============================================================================
# DQN Neural Network
# ============================================================================
class DQNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=128):
        super(DQNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# ============================================================================
# Experience Replay Buffer
# ============================================================================
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))

    def __len__(self):
        return len(self.buffer)


# ============================================================================
# DQN Agent
# ============================================================================
class DQNAgent:
    def __init__(self, state_size, action_size, learning_rate=0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Q-Networks
        self.q_network = DQNetwork(state_size, action_size).to(self.device)
        self.target_network = DQNetwork(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())

        # Optimizer and loss
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()

        # Replay buffer
        self.memory = ReplayBuffer(capacity=10000)

        # Hyperparameters
        self.gamma = 0.99  # Discount factor
        self.epsilon = 1.0  # Exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.batch_size = 64
        self.update_target_every = 10  # Update target network every N episodes

    def get_state_vector(self, position, agent_power, trash_state):
        """Convert state to a feature vector"""
        row, col = position
        # Normalize position to [0, 1]
        norm_row = row / 4.0
        norm_col = col / 4.0
        # Normalize power to [0, 1] (assuming max power ~30)
        norm_power = agent_power / 30.0
        # Trash state as binary features
        trash_features = [1.0 if t else 0.0 for t in trash_state]

        state_vector = [norm_row, norm_col, norm_power] + trash_features
        return np.array(state_vector, dtype=np.float32)

    def select_action(self, state, training=True):
        """Select action using epsilon-greedy policy"""
        if training and random.random() < self.epsilon:
            return random.choice(ACTIONS)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()

    def train_step(self):
        """Perform one training step"""
        if len(self.memory) < self.batch_size:
            return None

        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Next Q values from target network
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # Compute loss
        loss = self.criterion(current_q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_target_network(self):
        """Update target network with current Q-network weights"""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# ============================================================================
# Training Function
# ============================================================================
def train_dqn(env, agent, num_episodes=1000, render_every=100):
    """Train the DQN agent"""
    episode_rewards = []
    losses = []
    avg_rewards = []

    print(f"Starting training for {num_episodes} episodes...")
    print(f"Device: {agent.device}")

    for episode in range(num_episodes):
        state_pos, agent_power = env.reset()
        _, _, trash_state, _, _ = env.step(0)  # Get initial trash state
        env.reset()  # Reset after getting trash state

        state = agent.get_state_vector(state_pos, agent_power, trash_state)
        total_reward = 0
        episode_loss = []

        done = False
        steps = 0

        while not done and steps < 150:
            # Select and perform action
            action = agent.select_action(state, training=True)
            next_state_pos, reward, next_trash_state, done, next_agent_power = env.step(action)

            # Get next state vector
            next_state = agent.get_state_vector(next_state_pos, next_agent_power, next_trash_state)

            # Store transition in replay buffer
            agent.memory.push(state, action, reward, next_state, float(done))

            # Train the network
            loss = agent.train_step()
            if loss is not None:
                episode_loss.append(loss)

            state = next_state
            total_reward += reward
            steps += 1

        # Update target network periodically
        if episode % agent.update_target_every == 0:
            agent.update_target_network()

        # Decay epsilon
        agent.decay_epsilon()

        # Record statistics
        episode_rewards.append(total_reward)
        if episode_loss:
            losses.append(np.mean(episode_loss))

        # Calculate average reward over last 100 episodes
        if len(episode_rewards) >= 100:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_rewards.append(avg_reward)
        else:
            avg_rewards.append(np.mean(episode_rewards))

        # Print progress
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
            print(f"Episode {episode + 1}/{num_episodes} | "
                  f"Reward: {total_reward:.0f} | "
                  f"Avg Reward (100): {avg_reward:.0f} | "
                  f"Epsilon: {agent.epsilon:.3f}")

    return episode_rewards, losses, avg_rewards


# ============================================================================
# Testing Function
# ============================================================================
def test_dqn(env, agent, num_episodes=5, render=True, fps=10):
    """Test the trained DQN agent"""
    episode_rewards = []

    if render:
        screen, clock = PygameInit.initialization()

    print(f"\nStarting test run for {num_episodes} episodes...")

    for episode in range(num_episodes):
        state_pos, agent_power = env.reset()
        _, _, trash_state, _, _ = env.step(0)
        env.reset()

        state = agent.get_state_vector(state_pos, agent_power, trash_state)
        total_reward = 0
        done = False
        steps = 0

        while not done and steps < 150:
            if render:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return episode_rewards

                env.render(screen)
                pygame.display.flip()
                clock.tick(fps)

            # Select action (no exploration)
            action = agent.select_action(state, training=False)
            next_state_pos, reward, next_trash_state, done, next_agent_power = env.step(action)

            next_state = agent.get_state_vector(next_state_pos, next_agent_power, next_trash_state)

            state = next_state
            total_reward += reward
            steps += 1

        print(f"Test Episode {episode + 1} finished with reward: {total_reward:.0f}")
        episode_rewards.append(total_reward)

    if render:
        pygame.quit()

    return episode_rewards


# ============================================================================
# Plotting Function
# ============================================================================
def plot_results(episode_rewards, losses, avg_rewards):
    """Plot training results"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    # Plot rewards
    axes[0].plot(episode_rewards, alpha=0.3, label='Episode Reward')
    axes[0].plot(avg_rewards, label='Average Reward (100 episodes)', linewidth=2)
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('Training Rewards')
    axes[0].legend()
    axes[0].grid(True)

    # Plot loss
    axes[1].plot(losses)
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Training Loss')
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('dqn_training_results.png', dpi=150)
    print("\nTraining plots saved as 'dqn_training_results.png'")
    plt.show()


# ============================================================================
# Main Program
# ============================================================================
if __name__ == "__main__":
    # Initialize environment
    env = WallE_RL()

    # State size: (row, col, power, trash1, trash2, trash3) = 6 features
    state_size = 6
    action_size = len(ACTIONS)

    # Create DQN agent
    agent = DQNAgent(state_size=state_size, action_size=action_size, learning_rate=0.001)

    # Training parameters
    NUM_TRAINING_EPISODES = 1000
    NUM_TEST_EPISODES = 5

    # Train the agent
    episode_rewards, losses, avg_rewards = train_dqn(
        env, agent,
        num_episodes=NUM_TRAINING_EPISODES
    )

    # Save the model
    torch.save(agent.q_network.state_dict(), 'dqn_walle_model.pth')
    print("\nModel saved as 'dqn_walle_model.pth'")

    # Plot training results
    plot_results(episode_rewards, losses, avg_rewards)

    # Test the trained agent
    print("\n" + "=" * 50)
    print("Testing trained agent...")
    print("=" * 50)
    test_rewards = test_dqn(env, agent, num_episodes=NUM_TEST_EPISODES, render=True, fps=10)

    # Calculate and display results
    mean_test_reward = np.mean(test_rewards)
    print("\n" + "=" * 50)
    print(f"MEAN TEST REWARD: {mean_test_reward:.0f}")

    # Score based on project criteria
    if mean_test_reward > 1300:
        score = 100
    elif mean_test_reward > 1000:
        score = 70
    elif mean_test_reward > 500:
        score = 50
    else:
        score = 0

    print(f"PROJECT SCORE: {score}%")
    print("=" * 50)