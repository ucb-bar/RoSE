import gymnasium as gym
from gymnasium import spaces
import cv2

import numpy as np

class MiddleBuryEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, *args, image_dim=256, blob_shape=(56, 168), **kwargs):
        # image_dim: side of the square grey camera images (artifact: 256; the cache-warmup
        # study also uses 128). blob_shape: an extra fixed payload ("blob"), default
        # 56x168 = 9408 bytes, the image size used in the paper's interface bandwidth sweep.
        self.image_dim = int(image_dim)
        self.blob_shape = tuple(int(x) for x in blob_shape)
        self._cached_obs = None
        self.observation_space = spaces.Dict({
            "camera_lr": spaces.Box(low=0, high=255, shape=(self.image_dim, self.image_dim*2), dtype=np.uint8),
            "camera_l": spaces.Box(low=0, high=255, shape=(self.image_dim, self.image_dim), dtype=np.uint8),
            "camera_r": spaces.Box(low=0, high=255, shape=(self.image_dim, self.image_dim), dtype=np.uint8),
            "dummy": spaces.Box(low=0, high=255, shape=(4,), dtype=np.uint8),
            "lat_test": spaces.Box(low=0, high=255, shape=(1,), dtype=np.uint8),
            "blob": spaces.Box(low=0, high=255, shape=self.blob_shape, dtype=np.uint8),
        })
        self.action_space = spaces.Discrete(1)

    def calc_observation(self):
        # The observation is static (fixed stereo pair); build it once instead of
        # re-reading and resizing both PNGs on every env step.
        if self._cached_obs is None:
            self._cached_obs = self._build_observation()
        return self._cached_obs

    def _build_observation(self):
        # read image
        left_png = cv2.imread("envs/middlebury/left.png")
        right_png = cv2.imread("envs/middlebury/right.png")

        left_grey_img = cv2.cvtColor(left_png, cv2.COLOR_BGR2GRAY)
        right_grey_img = cv2.cvtColor(right_png, cv2.COLOR_BGR2GRAY)

        left_resized_grey_img = cv2.resize(left_grey_img, (self.image_dim, self.image_dim))
        right_resized_grey_img = cv2.resize(right_grey_img, (self.image_dim, self.image_dim))

        camera_lr_observation = np.empty((self.image_dim * 2, self.image_dim), dtype=np.uint8)
        camera_lr_observation[0::2, :] = left_resized_grey_img
        camera_lr_observation[1::2, :] = right_resized_grey_img

        camera_left_observation = np.empty((self.image_dim, self.image_dim), dtype=np.uint8)
        camera_left_observation = left_resized_grey_img

        camera_right_observation = np.empty((self.image_dim, self.image_dim), dtype=np.uint8)
        camera_right_observation = right_resized_grey_img

        dummy = np.array([1, 2, 3, 4])

        lat_test = np.array([1])

        observation = {
            "camera_l": camera_left_observation,
            "camera_lr": camera_lr_observation,
            "camera_r": camera_right_observation,
            "dummy": dummy,
            "lat_test": lat_test,
            "blob": (np.arange(int(np.prod(self.blob_shape))) % 251).astype(np.uint8).reshape(self.blob_shape),
        }

        return observation

    def reset(self, *, seed=None, options=None):
        # gymnasium 1.x API: accept seed/options, return (obs, info)
        super().reset(seed=seed)
        return self.calc_observation(), {}

    def step(self, action):
        reward = 0
        done = False
        info = {}

        return self.calc_observation(), reward, done, False, info

    def render(self, mode='human'):
        pass

    def close(self):
        pass

    def configure_logs(self):
        pass
