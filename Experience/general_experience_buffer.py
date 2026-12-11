"""
    通用经验回放缓冲区
"""

import random
from collections import deque, namedtuple

import numpy as np


Experience = namedtuple("Experience", ["state", "action", "reward", "nextState", "done"])


class GeneralExperienceBuffer:
    def __init__(self, capacity: int) -> None:
        """创建经验回放缓冲区

        参数:
            capacity: 缓冲区最大容量，超出后自动丢弃最旧的经验
        """
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action: int, reward: float, nextState, done: bool) -> None:
        """向缓冲区添加一条经验

        参数:
            state:     当前观测（Atari 中通常是预处理后的单帧或堆叠帧）
            action:    执行的动作编号
            reward:    该步获得的奖励
            nextState: 执行动作后的观测
            done:      回合是否结束（terminated or truncated）
        """
        self.buffer.append(Experience(state, action, reward, nextState, done))

    def sample(self, batchSize: int) -> tuple:
        """从缓冲区中随机采样一个批次，并按字段堆叠成数组

        参数:
            batchSize: 采样数量，不能超过当前缓冲区中的经验数量

        返回:
            states, actions, rewards, nextStates, dones
            - states / nextStates: 形状为 (batchSize, ...) 的数组
            - actions: shape (batchSize,)，int64
            - rewards: shape (batchSize,)，float32
            - dones:   shape (batchSize,)，float32
        """
        experiences = random.sample(self.buffer, k=batchSize)

        states = np.stack([experience.state for experience in experiences])
        nextStates = np.stack([experience.nextState for experience in experiences])
        actions = np.array([experience.action for experience in experiences], dtype=np.int64)
        rewards = np.array([experience.reward for experience in experiences], dtype=np.float32)
        dones = np.array([experience.done for experience in experiences], dtype=np.float32)

        return states, actions, rewards, nextStates, dones

    def __len__(self) -> int:
        """返回缓冲区中当前的经验数量"""
        return len(self.buffer)
