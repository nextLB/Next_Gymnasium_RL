"""
    通用经验回放缓冲区
"""

import random
from collections import deque, namedtuple

import numpy as np


Experience = namedtuple("Experience", ["state", "action", "reward", "nextState", "done"])


class GeneralExperienceBuffer:
    def __init__(self, capacity: int, frameStackSize: int = 4) -> None:
        """创建经验回放缓冲区

        参数:
            capacity:       缓冲区最大容量，超出后自动丢弃最旧的经验
            frameStackSize: 帧堆叠数量；供 resetFrameStack / appendFrame 使用
        """
        if frameStackSize <= 0:
            raise ValueError("frameStackSize 必须为正整数")

        self.buffer = deque(maxlen=capacity)
        self.frameStackSize = frameStackSize
        self.frameStack = deque(maxlen=frameStackSize)

    def push(self, state, action: int, reward: float, nextState, done: bool) -> None:
        """向缓冲区添加一条经验

        参数:
            state:     当前观测（Atari 中通常是预处理后的单帧或堆叠帧）
            action:    执行的动作编号
            reward:    该步获得的奖励
            nextState: 执行动作后的观测
            done:      是否 terminated（truncated 不应置为 1，计算 target 仍需 bootstrap）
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

    def resetFrameStack(self, frame: np.ndarray) -> np.ndarray:
        """用回合第一帧填满帧栈，返回堆叠后的状态

        参数:
            frame: 预处理后的单帧，形状 (C, H, W)，uint8

        返回:
            (C * frameStackSize, H, W) 的 uint8 数组
        """
        self.frameStack.clear()
        for _ in range(self.frameStackSize):
            self.frameStack.append(frame)
        return self.getStackedState()

    def appendFrame(self, frame: np.ndarray) -> np.ndarray:
        """向帧栈加入新帧，返回堆叠后的状态

        参数:
            frame: 预处理后的单帧，形状 (C, H, W)，uint8

        返回:
            (C * frameStackSize, H, W) 的 uint8 数组
        """
        self.frameStack.append(frame)
        return self.getStackedState()

    def getStackedState(self) -> np.ndarray:
        """返回当前帧堆叠，形状 (C * frameStackSize, H, W)"""
        if len(self.frameStack) != self.frameStackSize:
            raise RuntimeError(
                f"帧栈尚未填满: {len(self.frameStack)}/{self.frameStackSize}"
            )
        return np.concatenate(self.frameStack, axis=0)

    def __len__(self) -> int:
        """返回缓冲区中当前的经验数量"""
        return len(self.buffer)
