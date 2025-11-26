import numpy as np
import pygame
import random
import copy
from environment import WallE, PygameInit


# -------------------------------- #
#     Implement your code here     #
# -------------------------------- #
class MySolver(WallE):
    def build_all_vtables(self, reward_map, enemy_poses, trash_poses, building_poses, goal_pos, ordered_trashes):
        """Extract the policy for each trash and store it in the policies dictionary."""
        policies = {}
        for target_pos in ordered_trashes[1:]:
            policy = self.get_policy_for_trash(reward_map, enemy_poses, building_poses, goal_pos, ordered_trashes,
                                               target_pos, gamma=0.9)
            policies[target_pos] = policy

        policies[goal_pos] = self.actions_model(reward_map, ordered_trashes, goal_pos, enemy_poses, gamma=0.9)

        return policies

    def get_policy_for_trash(self, reward_map, enemy_poses, building_poses, goal_pos, ordered_trashes, target_pos,
                             gamma=0.9):
        grid_size = self._WallE__grid_size
        probability_dict = self._WallE__probability_dict
        trash_reward_map = np.copy(reward_map)
        for pos in ordered_trashes[1:]:
            if (pos != target_pos):
                trash_reward_map[pos] = -1
        transition_table = self._WallE__calculate_transition_model(grid_size, probability_dict, trash_reward_map)

        # Perform value iteration
        v = self.value_iteration(trash_reward_map, enemy_poses, building_poses, goal_pos, transition_table, target_pos,
                                 gamma=gamma, theta=1, is_goal=False)
        transition_table = self._WallE__calculate_transition_model(grid_size, probability_dict, v)

        # Extract the optimal policy based on value function
        policy = {}
        for r in range(self.__grid_size):
            for c in range(self.__grid_size):
                state = (r, c)
                q_values = []

                for action in range(4):  # Up, Down, Left, Right
                    q = 0
                    for case in range(3):  # Intended move, neighbor1, neighbor2
                        prob, next_state, reward = transition_table[state][action][case]
                        next_row, next_col = next_state
                        q += prob * (reward + gamma * v[next_row][next_col])
                    q_values.append(q)

                # Store the action that maximizes the Q-value for the state
                best_action = np.argmax(q_values)
                policy[state] = best_action

        return policy

    def actions_model(self, reward_map, ordered_trashes, goal_pos, enemy_poses, gamma=0.9):
        """
        Implement your MDP solver (e.g., Value Iteration) here.
        This function receives a reward_map and must return an 8x8 policy table.

        HINT: Access private members from the WallE base class using their "mangled" names:
              - self._WallE__grid_size
              - self._WallE__probability_dict
              - self._WallE__calculate_transition_model(...)
        """
        grid_size = self._WallE__grid_size
        probability_dict = self._WallE__probability_dict
        goal_reward_map = np.copy(reward_map)

        for enemy in enemy_poses:
            goal_reward_map[enemy] = -400

        goal_reward_map[goal_pos] = 400

        transition_table = self._WallE__calculate_transition_model(grid_size, probability_dict, goal_reward_map)

        # Perform value iteration for this isolated environment
        v = self.value_iteration(goal_reward_map, enemy_poses, building_poses, goal_pos, transition_table, goal_pos,
                                 gamma=gamma, theta=1, is_goal=True)
        transition_table = self._WallE__calculate_transition_model(grid_size, probability_dict, v)

        # Extract the optimal policy based on value function
        policy = {}
        for r in range(self.__grid_size):
            for c in range(self.__grid_size):
                state = (r, c)
                q_values = []

                for action in range(4):  # Up, Down, Left, Right
                    q = 0
                    for case in range(3):  # Intended move, neighbor1, neighbor2
                        prob, next_state, reward = transition_table[state][action][case]
                        next_row, next_col = next_state
                        q += prob * (reward + gamma * v[next_row][next_col])
                    q_values.append(q)

                # Store the action that maximizes the Q-value for the state
                best_action = np.argmax(q_values)
                policy[state] = best_action

        return policy

    def value_iteration(self, reward_map, enemy_poses, building_poses, goal_pos, transition_table, target_pos,
                        gamma=0.9, theta=1, is_goal=False):
        """Perform value iteration for a specific target (goal or trash) and reward map."""

        grid_size = self._WallE__grid_size
        delta = float('inf')
        i = 0
        max_it = 1000

        errors = []
        while (delta > theta) and (i < max_it):
            delta = 0
            error = 0
            for r in range(grid_size):
                for c in range(grid_size):
                    state = (r, c)

                    # Skip terminal or obstacle states
                    if (r, c) in (enemy_poses + [target_pos] + [goal_pos] + building_poses):
                        continue

                    q_values = []

                    for action in range(4):
                        q = 0
                        # Iterate over transition outcomes: intended move and neighbors
                        for case in range(3):
                            prob, next_state, reward = transition_table[state][action][case]
                            next_row, next_col = next_state
                            q += prob * (reward + gamma * reward_map[next_row][next_col])
                        q_values.append(q)

                    # Update the value for this state (use the maximum Q-value)
                    max_q = max(q_values)
                    delta = max(delta, abs(max_q - reward_map[r][c]))
                    error += abs(max_q - reward_map[r][c])

                    reward_map[r][c] = max_q

            errors.append(error)
            i += 1

        # if is_goal == False:
        #     self.visualize_values(reward_map, f"Value Iteration for Trash {target_pos} position")
        #     self.plot_abs_err_value_iter(errors, f"sum of absolute errors of trash pos {target_pos}")
        # else:
        #     self.visualize_values(reward_map, f"Value Iteration for goal")
        #     self.plot_abs_err_value_iter(errors, f"sum of absolute errors of goal")

        return reward_map


# -------------------------------- #
#     Implement your code here     #
# -------------------------------- #
# This function is needed to build the 'goal_table'
def build_reward_map(env):
    """
       Build and return the goal-oriented reward_map (used to create goal_table).
       A very simple and basic implementation
    """
    enemy_poses = []
    trash_poses = []
    building_poses = []
    goal_pos = ()
    grid_size = env._WallE__grid_size
    reward_map = [[-1 for _ in range(grid_size)] for _ in range(grid_size)]
    for r in range(env._WallE__grid_size):
        for c in range(env._WallE__grid_size):
            tile, val = env.grid[r][c]
            if tile == 'F':
                reward_map[r][c] = env.GOAL_REWARD
                goal_pos = (r, c)
            if tile == 'E':
                reward_map[r][c] = env.ENEMY_REWARD
                enemy_poses.append((r, c))
            if tile == 'S':
                reward_map[r][c] = env.GOOD_TRASH_REWARD
                trash_poses.append((r, c))
            if tile == 'B':
                reward_map[r][c] = env.DEFAULT_REWARD - 1
                building_poses.append((r, c))
            else:
                reward_map[r][c] = env.DEFAULT_REWARD
    return reward_map, enemy_poses, trash_poses, building_poses, goal_pos

# -------------------------------- #
#     Implement your code here     #
# -------------------------------- #
#
#  Based on the project document, you must now:
#  1. Implement your reward functions.
#  2. Implement your main policy generation logic (pre-computation).
#  3. Implement your policy selection logic.
#  4. Implement the main game loop to run 5 episodes and average the score.



if __name__ == "__main__":
    FPS = 3
    env = MySolver()
    state = env.reset()

    # --- parameters for precomputed table scheme ---
    # don't change these in your final code
    THRESHOLDS = [5, 10, 20, 30, 40]
    MAX_MOVES_PER_EPISODE = 100

    # collect trash positions (fixed ordering) and values from the base grid
    trash_positions = env.get_trash_points()

    # -------------------------------- #
    #     Implement your code here     #
    # -------------------------------- #
    # Build all V-Tables
    # (You need to implement all vtables and call it here)
    # v_tables_map = ...

    print("Building goal_table...")
    reward_map, enemy_poses, trash_poses, building_poses, goal_pos = build_reward_map(env)
    goal_table = env.actions_model(reward_map)
    print("Finished building goal_table.")

    # ---------------------------#

    screen, clock = PygameInit.initialization()
    sum_of_all = 0

    # game loop
    for episode in range(5):
        running = True
        current = 0
        moves = 0
        state = env.reset()

        while running:

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            env.render(screen)

            # --- Policy Selection ---
            # This is a simple implementation that ALWAYS uses the goal_table.
            # You MUST modify this section to implement the full logic
            action_table = goal_table
            # ------------------------

            moves += 1

            # Get action from the selected policy
            action = action_table[state]

            next_state, probability, reward_episode, done = env.step(action, THRESHOLDS)
            state = next_state
            current += reward_episode

            if done or moves > MAX_MOVES_PER_EPISODE:
                moves = 0
                print(f"episode {episode} current_score: {current}")
                print(f"agent_value at end: {env.agent_value}")
                sum_of_all += current
                break

            pygame.display.flip()
            clock.tick(FPS)

    print(f"Average score: {sum_of_all / 5}")
    pygame.quit()
