"""
    Atari 游戏环境的通用封装类
"""

import cv2
import numpy as np
import gymnasium as gym
import ale_py


# Gymnasium 1.x 中必须先注册 ALE 命名空间，否则 gym.make("ALE/xxx") 会报 Namespace ALE not found
gym.register_envs(ale_py)


class AtariEnvironment:
    def __init__(self, environmentName: str, obsType: str) -> None:
        """创建并保存 Atari 游戏环境

        参数:
            environmentName: Gymnasium 环境 ID，例如 "ALE/AirRaid-v5"
            obsType: 观测类型，可选 "rgb" / "grayscale" / "ram"
        """
        # 环境名称与观测类型
        self.environmentName = environmentName
        self.obsType = obsType

        # 创建具体的游戏环境
        self.env = gym.make(self.environmentName, obs_type=self.obsType)

        # 常用环境属性，便于类内部后续使用
        self.actionSpace = self.env.action_space
        self.observationSpace = self.env.observation_space
        self.numActions = self.env.action_space.n
        self.actionMeanings = self.env.unwrapped.get_action_meanings()

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple:
        """重置环境，返回初始状态和附加信息

        参数:
            seed:    随机种子，传入固定值可复现实验；None 表示不固定
            options: 传递给底层环境的附加选项（一般保持 None 即可）

        返回:
            state, info
            - state: 重置后的初始观测帧
            - info:  环境附加信息
        """
        state, info = self.env.reset(seed=seed, options=options)
        return state, info

    def step(self, action: int) -> tuple:
        """执行一个动作，环境向前推进一步

        参数:
            action: 动作编码（int），取值范围为 [0, self.numActions)，
                    例如 AirRaid 中 0=NOOP, 1=FIRE, 2=RIGHT ...

        返回:
            nextState, reward, terminated, truncated, info
            - nextState:  执行动作后的观测帧
            - reward:     该步获得的奖励
            - terminated: 游戏自然结束（如游戏失败、生命耗尽）
            - truncated:  因外部条件被截断（如时间限制）
            - info:       环境附加信息
        """
        nextState, reward, terminated, truncated, info = self.env.step(action)
        return nextState, reward, terminated, truncated, info

    def visualization(self, state, windowName: str = "AtariEnvironment",
                      delayMs: int = 30) -> bool:
        """实时显示观测画面（目前支持 rgb 与 grayscale）

        参数:
            state:    reset() / step() 返回的观测帧
            windowName: OpenCV 窗口名称
            delayMs:  每帧等待时间（毫秒），同时用于处理窗口事件

        返回:
            True  -> 窗口正常显示
            False -> 用户按下 q 或 Esc，请求结束
        """
        frame = np.asarray(state)

        if frame.ndim == 3 and frame.shape[2] == 3:
            # Gymnasium 观测是 RGB，OpenCV 使用 BGR，需要转换
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif frame.ndim == 2:
            # 灰度图直接显示
            pass
        else:
            raise ValueError(
                f"visualization 目前只支持 rgb 和 grayscale 观测，当前 shape={frame.shape}"
            )

        cv2.imshow(windowName, frame)
        key = cv2.waitKey(delayMs) & 0xFF

        if key in (ord("q"), 27):  # q 或 Esc
            cv2.destroyWindow(windowName)
            return False

        return True
