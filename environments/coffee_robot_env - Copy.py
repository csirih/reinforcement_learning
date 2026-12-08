import gymnasium as gym
from gymnasium import spaces
import numpy as np


class CoffeeRobotEnv(gym.Env):

    def __init__(self):

        super().__init__()

        # 1. Environment configuration
        self.grid_size = 5

        self.office = (0, 0)
        self.coffee_machine = (4, 4)

        self.obstacles = {
            (1, 1),
            (1, 3),
            (2, 2),
            (3, 1)
        }

        self.max_steps = 100

        # 2. Define action space
        # 0 = UP
        # 1 = DOWN
        # 2 = LEFT
        # 3 = RIGHT
        # 4 = FILL

        self.action_space = spaces.Discrete(5)

        # 3. Define observation space
        # row: 0-4
        # column: 0-4
        # cup_full: 0 or 1

        self.observation_space = spaces.MultiDiscrete(
            [5, 5, 2]
        )

        # Initialize environment
        self.reset()

    # 4. Reset environment
    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.robot_position = self.office
        self.cup_full = False
        self.steps = 0

        return self.get_state(), {}

    # 5. Get current observation
    def get_state(self):

        return np.array([
            self.robot_position[0],
            self.robot_position[1],
            int(self.cup_full)
        ], dtype=np.int64)

    # 6. Execute action
    def step(self, action):

        self.steps += 1

        reward = -1
        terminated = False

        # FILL COFFEE
        if action == 4:

            if (self.robot_position == self.coffee_machine
                    and not self.cup_full):

                self.cup_full = True
                reward = 20

            else:
                reward = -5

        # MOVEMENT
        else:

            movements = {
                0: (-1, 0),
                1: (1, 0),
                2: (0, -1),
                3: (0, 1)
            }

            dr, dc = movements[action]

            new_position = (
                self.robot_position[0] + dr,
                self.robot_position[1] + dc
            )

            r, c = new_position

            # Check grid boundaries
            if not (
                0 <= r < self.grid_size
                and 0 <= c < self.grid_size
            ):
                reward = -5

            # Check obstacles
            elif new_position in self.obstacles:
                reward = -5

            else:
                self.robot_position = new_position

        # Return to office after filling coffee
        if (self.robot_position == self.office
                and self.cup_full):

            reward = 50
            terminated = True

        # Maximum episode steps
        truncated = self.steps >= self.max_steps

        return (
            self.get_state(),
            reward,
            terminated,
            truncated,
            {}
        )

    # 7. Visualize environment
    def render(self):

        for r in range(self.grid_size):

            row = []

            for c in range(self.grid_size):

                position = (r, c)

                if position == self.robot_position:
                    cell = "R"

                elif position == self.coffee_machine:
                    cell = "C"

                elif position in self.obstacles:
                    cell = "X"

                elif position == self.office:
                    cell = "O"

                else:
                    cell = "."

                row.append(cell)

            print(" ".join(row))

        print("Cup full:", self.cup_full)