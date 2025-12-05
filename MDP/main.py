import numpy as np
import pygame
from environment import WallE, PygameInit, GOOD_TRASH_REWARD, DEFAULT_REWARD
from matplotlib import pyplot as plt
import seaborn as sns

class MySolver(WallE):
    def __init__(self, gamma=.9, epsilon=0.01, max_iterations=1000):
        super().__init__()
        self.gamma = gamma
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def actions_model(self, reward_map):
        grid_size = self._WallE__grid_size

        V = np.zeros((grid_size, grid_size))
        policy = np.full((grid_size, grid_size), -1, dtype=np.int8)

        transition_model = self._WallE__calculate_transition_model(
            grid_size,
            self._WallE__probability_dict,
            reward_map
        )

        convergence_history = []
        for iteration in range(self.max_iterations):
            V_new = np.copy(V)
            max_change = 0

            for row in range(grid_size):
                for col in range(grid_size):
                    state = (row, col)

                    if self.grid[row][col][0] == 'B':
                        continue

                    if self.grid[row][col][0] == 'F':
                        V_new[row, col] = reward_map[row][col]
                        continue

                    q_values = []
                    for action in range(4):
                        q_value = 0
                        for prob, next_state, reward in transition_model[state][action]:
                            next_row, next_col = next_state

                            if self.grid[next_row][next_col][0] == 'B':
                                q_value += prob * (reward + self.gamma * V[row, col])
                            else:
                                q_value += prob * (reward + self.gamma * V[next_row, next_col])
                        q_values.append(q_value)

                    V_new[row, col] = max(q_values)
                    policy[row, col] = np.argmax(q_values)

                    max_change = max(max_change, abs(V_new[row, col] - V[row, col]))

            convergence_history.append(max_change)
            V = V_new

            if max_change < self.epsilon:
                break

        return policy, convergence_history, V

def plot_abs_err_value_iter(value_change_history, title):
    plt.plot(value_change_history)
    plt.xlabel('Iteration')
    plt.ylabel('values Change')
    plt.title(title)
    plt.show()

def visualize_values(value_map, title):
    plt.figure(figsize=(8, 6))

    sns.heatmap(value_map, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, square=True,
                linewidths=0.5, linecolor='black', xticklabels=False, yticklabels=False)
    plt.title(title)
    plt.xlabel("Columns (States)")
    plt.ylabel("Rows (States)")
    plt.show()

def build_all_vtables(env, trash_positions):

    v_tables = {}

    reward_map = build_reward_map_for_goal(env)
    goal_table, losses, V = env.actions_model(reward_map)
    v_tables['goal'] = goal_table

    visualize_values(V, f"Value Iteration for goal")
    plot_abs_err_value_iter(losses, f"sum of absolute errors of goal")

    trash_list = []
    for pos in trash_positions:
        tile, val = env.grid[pos[0]][pos[1]]
        if tile == 'S':
            if pos[0] > 0:
                up, _ = env.grid[pos[0]-1][pos[1]]
            else:
                up = 'B'

            if pos[0] < 7:
                down, _ = env.grid[pos[0] + 1][pos[1]]
            else:
                down = 'B'

            if pos[1] > 0:
                left, _ = env.grid[pos[0]][pos[1] - 1]
            else:
                left = 'B'

            if pos[1] < 7:
                right, _ = env.grid[pos[0]][pos[1] + 1]
            else:
                right = 'B'

            if all(x in ('E', 'B') for x in [up, down, left, right]):
                continue

            trash_list.append((pos, val))

    trash_list.sort(key=lambda x: x[1])

    for i, (trash_pos, trash_val) in enumerate(trash_list):
        key = f"trash_{i}"
        reward_map = build_reward_map_for_trash(env, trash_pos)
        policy, losses, V = env.actions_model(reward_map)
        v_tables[key] = policy

    v_tables['trash_list'] = trash_list
    return v_tables


def build_reward_map_for_trash(env, target_trash_pos):

    grid_size = env._WallE__grid_size
    reward_map = [[DEFAULT_REWARD for _ in range(grid_size)] for _ in range(grid_size)]

    for r in range(grid_size):
        for c in range(grid_size):
            tile, val = env.grid[r][c]

            if tile == 'S':
                if (r, c) == target_trash_pos:
                    trash_value = val
                    reward_map[r][c] = 2 * (GOOD_TRASH_REWARD + trash_value)
                else:
                    reward_map[r][c] = -val
            elif tile == 'E':  # Enemy
                reward_map[r][c] = -1000
            elif tile == 'B':  # Building
                reward_map[r][c] = -5
            elif tile == 'F':
                reward_map[r][c] = -500
            else:
                reward_map[r][c] = -1

    return reward_map


def build_reward_map_for_goal(env):
    grid_size = env._WallE__grid_size
    reward_map = [[-1 for _ in range(grid_size)] for _ in range(grid_size)]

    for r in range(grid_size):
        for c in range(grid_size):
            tile, val = env.grid[r][c]
            if tile == 'F':  # Goal
                reward_map[r][c] = 500
            elif tile == 'E':  # Enemy
                reward_map[r][c] = -1000
            elif tile == 'B':  # Building
                reward_map[r][c] = -5
            else:
                reward_map[r][c] = -1
    return reward_map

def get_current_threshold(agent_value, thresholds):
    current_threshold = thresholds[0]
    for t in thresholds:
        if agent_value >= t:
            current_threshold = t
    return current_threshold


def select_table(v_tables, env, remaining_moves, thresholds, state):
    trash_list = v_tables['trash_list']
    agent_value = env.agent_value
    current_threshold = get_current_threshold(agent_value, thresholds)

    remaining_trashes = []
    for i, (trash_pos, trash_val) in enumerate(trash_list):
        if env.grid[trash_pos[0]][trash_pos[1]][0] == 'S':
            remaining_trashes.append((i, trash_pos, trash_val))

    if len(remaining_trashes) == 0 or remaining_moves < 10:
        return v_tables['goal']


    collectible_trashes = []
    for t in remaining_trashes:
        if t[2] <= current_threshold:
            pos = t[1]
            agent_pos = state
            dist = (pos[0] - agent_pos[0]) ** 2 + (pos[1] - agent_pos[1]) ** 2
            collectible_trashes.append((t, dist))

    if collectible_trashes:
        collectible_trashes.sort(key=lambda x: x[1])
        target_idx = collectible_trashes[0][0][0]
    else:
        remaining_trashes.sort(key=lambda x: x[2])
        target_idx = remaining_trashes[0][0]

    key = f"trash_{target_idx}"
    if key in v_tables:
        return v_tables[key]
    else:
        return v_tables['goal']


if __name__ == "__main__":
    FPS = 10
    env = MySolver()
    state = env.reset()
    # Parameters
    THRESHOLDS = [5, 10, 20, 30, 40]
    MAX_MOVES_PER_EPISODE = 150

    # Collect trash positions
    trash_positions = env.get_trash_points() # in WallE class

    # Pre-compute all policy tables
    v_tables_map = build_all_vtables(env, trash_positions)

    screen, clock = PygameInit.initialization()
    sum_of_all = 0
    episode_scores = []

    # Run 5 episodes
    for episode in range(5):
        running = True
        current_score = 0
        moves = 0
        state = env.reset()

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    pygame.quit()
                    exit()

            env.render(screen)

            # Select appropriate policy based on current state
            remaining_moves = MAX_MOVES_PER_EPISODE - moves
            action_table = select_table(v_tables_map, env, remaining_moves, THRESHOLDS, state)

            # Get action from policy
            action = action_table[state]

            # Execute action
            next_state, probability, reward_episode, done = env.step(action, THRESHOLDS)
            state = next_state
            current_score += reward_episode
            moves += 1

            # Episode termination
            if done or moves >= MAX_MOVES_PER_EPISODE:
                print(f"Episode {episode + 1}: Score = {current_score:.2f}, "
                      f"Agent Power = {env.agent_value}, Moves = {moves}")
                sum_of_all += current_score
                episode_scores.append(current_score)
                break

            pygame.display.flip()
            clock.tick(FPS)

    print(f"Average Score: {sum_of_all / 5:.2f}")


    pygame.quit()