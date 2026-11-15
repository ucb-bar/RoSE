import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SensorPartsEnv(gym.Env):
    """No-physics env serving fixed-size sensor payloads for CoSMo sensor-selection runs.

    gym_kwargs: shapes = {name: [rows, bytes_per_row]}. Each payload is a uint8 array; 2-D payloads
    go out as one packet per row (e.g. one packet per camera line), 1-D as a single packet.
    """
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, *args, shapes=None, **kwargs):
        shapes = shapes or {"part_a": [12], "part_b": [12], "part_c": [128]}
        self._obs = {}
        space = {}
        for i, (k, shp) in enumerate(shapes.items()):
            shp = tuple(int(x) for x in shp)
            self._obs[k] = ((np.arange(int(np.prod(shp))) + 17 * i) % 251).astype(np.uint8).reshape(shp)
            space[k] = spaces.Box(low=0, high=255, shape=shp, dtype=np.uint8)
        self.observation_space = spaces.Dict(space)
        self.action_space = spaces.Discrete(1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return dict(self._obs), {}

    def step(self, action):
        return dict(self._obs), 0.0, False, False, {}

    def render(self):
        return None

    def close(self):
        pass
