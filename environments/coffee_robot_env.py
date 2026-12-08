import gymnasium as gym
from gymnasium import spaces
import numpy as np
SEED = 11
class CoffeeRobotEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, max_steps=100):
        super().__init__()
        self.grid_size = 5
        self.office = (0, 0)
        self.coffee_machine = (4, 4)
        self.obstacles = {(1, 1), (1, 3), (2, 2), (3, 1)}
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.MultiDiscrete([5, 5, 2])
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.row, self.col = self.office
        self.cup_full = 0
        self.steps = 0
        return self._get_state(), {}

    def _get_state(self):
        return np.array([self.row, self.col, self.cup_full], dtype=np.int64)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        self.steps += 1
        reward = -1.0
        terminated = False
        truncated = False
        collision = False
        success = False

        if action == 0:       # UP
            candidate = (self.row - 1, self.col)
        elif action == 1:     # DOWN
            candidate = (self.row + 1, self.col)
        elif action == 2:     # LEFT
            candidate = (self.row, self.col - 1)
        elif action == 3:     # RIGHT
            candidate = (self.row, self.col + 1)
        else:                 # FILL
            if (self.row, self.col) == self.coffee_machine and self.cup_full == 0:
                self.cup_full = 1
                reward = 100.0
                terminated = True
                success = True
            else:
                reward = -5.0

            candidate = (self.row, self.col)

        if action in (0, 1, 2, 3):
            r, c = candidate
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                reward = -2.0
            elif candidate in self.obstacles:
                reward = -10.0
                collision = True
            else:
                self.row, self.col = candidate

        if not terminated and self.steps >= self.max_steps:
            truncated = True

        info = {"success": success, "collision": collision}
        return self._get_state(), reward, terminated, truncated, info

    def render(self):
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        for r, c in self.obstacles:
            grid[r][c] = "#"
        grid[self.coffee_machine[0]][self.coffee_machine[1]] = "M"
        grid[self.row][self.col] = "R"
        return "\n".join(" ".join(row) for row in grid)

env = CoffeeRobotEnv(max_steps=100)
state, info = env.reset(seed=SEED)
print("Initial state:", state)
print(env.render())