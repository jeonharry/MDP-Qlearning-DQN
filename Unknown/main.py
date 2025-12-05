import numpy as np
import pygame
import os

from matplotlib import pyplot as plt

from environment import WallE_RL, PygameInit, ACTIONS, THRESHOLDS, MAX_ACTIONS

def get_state_index(state, agent_power, trash_state, step_count):
    x, y = state
    position_index = x * 8 + y  # محیط 8x8 است

    thresholds_idx = 0
    for i in range(len(THRESHOLDS)):
        if agent_power >= THRESHOLDS[i]:
            thresholds_idx = i
        else:
            break

    # تبدیل وضعیت زباله‌ها به ماسک بیتی (6 زباله) 2 به توان 6 حالت
    trash_mask = 0
    for i, exists in enumerate(trash_state):
        if exists:
            trash_mask |= (1 << i)

    remaining_steps_bin = int((MAX_ACTIONS - step_count) / (MAX_ACTIONS / 3))

    state_index = (((trash_mask * 8 * 8) + position_index) * len(THRESHOLDS) + thresholds_idx) * 3 + remaining_steps_bin
    return state_index

if __name__ == "__main__":

    FPS = 2
    env = WallE_RL()
    screen, clock = PygameInit.initialization()

    # --- Project Parameters ---
    # These parameters are part of the problem definition
    MAX_ACTIONS_PER_EPISODE = 200
    NUM_TEST_EPISODES = 5

    # Q-learning parameters
    alpha_start = 0.1
    alpha_end = 0.1
    alpha_decay = 1
    # گاما میتواند 0.97 صدم باشد برای کاهش تعداد گام و دیدن پاداش زودتر و آینده نگری کمتر و تعداد گام کمتر
    gamma = 0.97
    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay = 0.9996
    num_training_episodes = 100000 #بخاطر بزرگ بودن جدول و تصادفی بودن اکشن ها برای یادگیری بهتر میتونه بیشتر هم باشه مثلا 120000
    theta = 1e-3

    # Initialize Q-table
    num_states = 61440  # 8*8 * 3 * 5 * 64 = 61440 حالت
    num_actions = 4
    # Q = np.zeros((num_states, num_actions))
    Q = np.random.uniform(low= -0.1, high= 0.1, size=(num_states, num_actions))

    # برای نمودار همگرایی
    prev_Q = Q.copy()
    convergence = []
    rewards = []

    # --- فاز آموزش ---
    print("Training...")
    epsilon = epsilon_start
    alpha = alpha_start
    for episode in range(num_training_episodes):
        step_count = 0
        state, agent_power = env.reset()
        # در ابتدا همه زباله‌ها موجود هستند
        trash_state = env._WallE_RL__get_trash_state()
        state_index = get_state_index(state, agent_power, trash_state, step_count)

        total_reward = 0
        done = False
        while not done and step_count < MAX_ACTIONS_PER_EPISODE:

            # انتخاب عمل با epsilon-greedy
            if np.random.rand() < epsilon:
                action = np.random.choice(ACTIONS)
            else:
                action = np.argmax(Q[state_index, :])

            step_count += 1

            next_state, reward, next_trash_state, done, next_agent_power = env.step(action)
            next_state_index = get_state_index(next_state, next_agent_power, next_trash_state, step_count)

            total_reward += reward

            # به‌روزرسانی Q-value
            Q[state_index, action] = Q[state_index, action] + alpha * (
                    reward + gamma * np.max(Q[next_state_index, :]) - Q[state_index, action]
            )

            state_index = next_state_index
            trash_state = next_trash_state

        # محاسبه همگرایی
        if episode > 0 and (episode + 1) % 100 == 0:
            value_diff = np.sum(np.abs(Q - prev_Q))
            convergence.append(value_diff)
            prev_Q = Q.copy()
            if value_diff < theta:
                print(f"Training episode {episode + 1}, epsilon: {epsilon:.3f}, algorithm converged, {value_diff:.3f}")
                break
        rewards.append(total_reward)

        # کاهش epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        alpha = max(alpha_end, alpha * alpha_decay)

        if (episode + 1) % 500 == 0:
            print(f"Training episode {episode + 1}, epsilon: {epsilon:.3f}")

    # رسم نمودار همگرایی
    plt.figure()
    plt.plot(convergence)
    plt.title('Q-Learning Convergence')
    plt.xlabel('Episode')
    plt.ylabel('Sum of Absolute Differences in Q-Table')
    plt.grid(True)
    plt.show()

    # # رسم نمودار reward در طول training
    # plt.figure()
    # plt.plot(rewards)
    # plt.title('Training Rewards per Episode')
    # plt.xlabel('Episode')
    # plt.ylabel('Total Reward')
    # plt.grid(True)
    # plt.show()


    episode_rewards = []

    print(f"Starting test run for {NUM_TEST_EPISODES} episodes...")

    # Main game loop (for 5 test episodes)
    for episode in range(NUM_TEST_EPISODES):
        step_count = 0

        # ------------------------------------------------------------------
        # This section resets the environment for the start of each new episode
        state, agent_power = env.reset()
        trash_state = env._WallE_RL__get_trash_state()
        state_index = get_state_index(state, agent_power, trash_state, step_count)
        # ------------------------------------------------------------------

        running = True
        total_reward = 0

        while running:

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()

            # Render the environment
            env.render(screen)

            # -------------------------------- #
            #     Implement your logic here    #
            # -------------------------------- #
            #
            # Currently, this is a "Random Policy".
            # You must replace this section with your Q-Learning logic.
            # Your agent needs to select an 'action' based on the current 'state'.
            # انتخاب بهترین عمل از Q-table
            action = np.argmax(Q[state_index, :])
            # if action == 0:
            #     print('up')
            # if action == 1:
            #     print('down')
            # if action == 2:
            #     print('left')
            # if action == 3:
            #     print('right')

            # -------------------------------- #
            #     Execute the action           #
            # -------------------------------- #
            #
            # The env.step() function returns the information needed for learning.
            # In this random template, we only need 3 of the 5 returned values.
            #
            step_count += 1
            next_state, reward, next_trash_state, done, next_agent_power = env.step(action)

            # Update the current state and total reward
            state_index = get_state_index(next_state, next_agent_power, next_trash_state, step_count)
            state = next_state
            total_reward += reward

            # Check if the episode is over
            if done:
                print(f"Episode {episode + 1} finished with reward: {total_reward:.0f}")
                episode_rewards.append(total_reward)
                running = False
                break

            pygame.display.flip()
            clock.tick(FPS)

    print("-" * 30)
    print(f"MEAN REWARD : {np.mean(episode_rewards)}")
    pygame.quit()