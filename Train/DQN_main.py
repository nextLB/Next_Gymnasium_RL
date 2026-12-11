"""
    DQN 训练主程序
"""

import os
import random
import shutil
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np
import torch

# 让脚本在任意工作目录下都能导入项目内的模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Agents.DQN_agent import DQNAgent
from Environment.atari import AtariEnvironment
from Experience.general_experience_buffer import GeneralExperienceBuffer


class TeeStream:
    """同时把输出写入终端和日志文件"""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def __getattr__(self, name: str):
        # encoding、isatty、fileno 等属性直接转发给原始输出流
        return getattr(self.streams[0], name)


@dataclass
class TrainingConfig:
    """训练配置参数"""

    # ---------- 环境 ----------
    environmentName: str = "ALE/Pong-v5"
    observationType: str = "rgb"
    # 预处理目标尺寸：int 表示正方形边长；None 表示保持原始分辨率
    imageSize: int | tuple[int, int] | None = 84
    # 由 observationSpace 自动推导，格式 (C, H, W)
    imageShape: tuple[int, int, int] | None = field(default=None, init=False)
    seed: int = 42
    device: torch.device = field(
        default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    numActions: int = 0

    # ---------- 训练 ----------
    trainingEpisodes: int = 1000
    learningRate: float = 1e-4
    discountFactor: float = 0.99
    replayBufferCapacity: int = 20000
    warmupSteps: int = 5000
    batchSize: int = 32
    targetUpdateFrequency: int = 1000
    max_grad_norm: float = 20.0
    lr_decay_steps: int = 10000       # StepLR 默认的 step_size
    clipReward: bool = True
    maxStepsPerEpisode: int | None = None

    # ---------- 优化器 ----------
    # optimizerName 对应 torch.optim 中的类名，例如 Adam、AdamW、RMSprop、SGD
    # Adam/AdamW 常用: {"eps": 1e-4, "weight_decay": 1e-5}
    # SGD 常用:        {"momentum": 0.9, "weight_decay": 1e-5}
    # RMSprop 常用:    {"alpha": 0.99, "eps": 1e-8, "weight_decay": 0.0}
    optimizerName: str = "Adam"
    optimizerKwargs: dict = field(
        default_factory=lambda: {"eps": 1e-4, "weight_decay": 1e-5}
    )

    # ---------- 学习率调度器 ----------
    # schedulerName 对应 torch.optim.lr_scheduler 中的类名，例如 StepLR、ExponentialLR；
    # 设为 None 表示不使用学习率调度器
    schedulerName: str | None = "StepLR"
    schedulerKwargs: dict = field(default_factory=lambda: {"gamma": 0.5})

    # ---------- 探索 ----------
    initialEpsilon: float = 1.0
    finalEpsilon: float = 0.05
    epsilonDecaySteps: int = 50000

    # ---------- 日志与保存 ----------
    # 日志目录：每次运行会备份旧的 train.log，再新建 train.log
    logDir: str = os.path.join(PROJECT_ROOT, "logs")
    logFileName: str = "train.log"
    logFrequency: int = 5
    movingAverageWindow: int = 50
    saveFrequency: int = 50
    # 模型保存目录：可直接改成任意路径，例如 r"D:\LB\models\assault"
    checkpointDir: str = r"D:\LB\results\DQN_models"


def preprocessFrame(frame: np.ndarray, imageShape: tuple[int, int, int]) -> np.ndarray:
    """将 ALE 的 RGB 帧预处理为模型输入格式

    参数:
        frame:      ALE 输出的 RGB 帧，形状为 (H, W, 3)，uint8
        imageShape: 目标形状 (C, H, W)，当前只支持 C=3

    返回:
        (C, H, W) 的 uint8 数组，数值范围 [0, 255]
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"当前预处理只支持 RGB 帧，得到的 shape={frame.shape}")
    if imageShape[0] != 3:
        raise ValueError(f"imageShape 的通道数必须为 3，当前为 {imageShape[0]}")

    targetHeight, targetWidth = imageShape[1], imageShape[2]

    if (frame.shape[0], frame.shape[1]) != (targetHeight, targetWidth):
        frame = cv2.resize(
            frame,
            (targetWidth, targetHeight),
            interpolation=cv2.INTER_AREA,
        )

    # HWC -> CHW，并保证内存连续，便于后续堆叠和送入网络
    frameChw = np.transpose(frame, (2, 0, 1))
    return np.ascontiguousarray(frameChw)


def resolveImageShape(environment: AtariEnvironment,
                      config: TrainingConfig) -> tuple[int, int, int]:
    """根据环境观测空间和预处理尺寸，自动推导模型输入形状

    返回:
        (C, H, W)
    """
    observationShape = tuple(environment.observationSpace.shape)

    # 当前只实现了 RGB 观测，形状应为 (H, W, 3)
    if len(observationShape) != 3 or observationShape[2] != 3:
        raise ValueError(
            f"当前训练流程仅支持 RGB 观测，observationSpace.shape={observationShape}"
        )

    channels = observationShape[2]

    if config.imageSize is None:
        height, width = observationShape[0], observationShape[1]
    elif isinstance(config.imageSize, int):
        if config.imageSize <= 0:
            raise ValueError("imageSize 必须为正整数")
        height = width = config.imageSize
    else:
        height, width = config.imageSize
        if height <= 0 or width <= 0:
            raise ValueError("imageSize 的宽高必须为正整数")

    return (channels, height, width)


def setupLogging(config: TrainingConfig) -> tuple:
    """备份旧的 train.log，并创建本次运行的新日志

    返回:
        (logFile, logPath, backupPath)
        backupPath 为 None 表示之前没有旧日志
    """
    os.makedirs(config.logDir, exist_ok=True)

    logPath = os.path.join(config.logDir, config.logFileName)
    backupPath = None

    if os.path.exists(logPath):
        backupDir = os.path.join(config.logDir, "backup")
        os.makedirs(backupDir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        baseName = os.path.splitext(config.logFileName)[0]
        backupPath = os.path.join(backupDir, f"{baseName}_{timestamp}.log")

        shutil.move(logPath, backupPath)

    logFile = open(logPath, "w", encoding="utf-8")
    logFile.write(f"===== 训练日志 {datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
    logFile.flush()

    return logFile, logPath, backupPath


def main(config: TrainingConfig | None = None) -> None:
    """构造并执行 DQN 训练循环"""
    if config is None:
        config = TrainingConfig()

    # 备份旧日志并创建新日志，同时把终端输出写入日志文件
    logFile, logPath, backupPath = setupLogging(config)
    originalStdout = sys.stdout
    originalStderr = sys.stderr
    sys.stdout = TeeStream(originalStdout, logFile)
    sys.stderr = TeeStream(originalStderr, logFile)

    try:
        print(f"日志文件: {logPath}")
        if backupPath is not None:
            print(f"上一次日志已备份: {backupPath}")

        if config.warmupSteps > config.replayBufferCapacity:
            raise ValueError("warmupSteps 不能大于 replayBufferCapacity")

        # 随机种子
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
            torch.backends.cudnn.benchmark = True

        # 创建环境，并从观测空间自动推导模型输入形状
        environment = AtariEnvironment(config.environmentName, config.observationType)
        agent = None
        lastModelPath = None

        try:
            config.imageShape = resolveImageShape(environment, config)
            config.numActions = environment.numActions

            print("=" * 64)
            print(f"环境: {config.environmentName}")
            print(f"设备: {config.device}")
            print(f"动作数: {config.numActions} | 动作含义: {environment.actionMeanings}")
            print(
                f"原始观测: {tuple(environment.observationSpace.shape)} | "
                f"模型输入: {config.imageShape} | "
                f"回放容量: {config.replayBufferCapacity}"
            )
            print(
                f"训练回合数: {config.trainingEpisodes} | "
                f"warmup: {config.warmupSteps} | batch: {config.batchSize}"
            )
            print(f"模型保存目录: {config.checkpointDir}")
            print("=" * 64)

            # 创建智能体和经验池
            agent = DQNAgent(config)
            experience = GeneralExperienceBuffer(config.replayBufferCapacity)

            # 训练统计
            episodeRewards = []
            episodeLosses = []
            movingAverageRewards = []
            epsilonHistory = []
            bestAverageReward = -float("inf")

            bestModelPath = os.path.join(config.checkpointDir, "best_model.pth")
            lastModelPath = os.path.join(config.checkpointDir, "last_model.pth")

            os.makedirs(config.checkpointDir, exist_ok=True)

            for episode in range(1, config.trainingEpisodes + 1):
                # 只在第一个回合固定随机种子，后续回合让环境继续使用自身随机状态
                if episode == 1:
                    state, info = environment.reset(seed=config.seed)
                else:
                    state, info = environment.reset()

                state = preprocessFrame(state, config.imageShape)

                totalReward = 0.0
                stepsInEpisode = 0
                totalLoss = 0.0
                lossCount = 0

                while True:
                    # selectAction 需要归一化到 [0, 1] 的 float32 状态
                    stateForAgent = state.astype(np.float32) / 255.0
                    action = agent.selectAction(stateForAgent)

                    # 与环境交互
                    nextState, reward, terminated, truncated, info = environment.step(action)
                    nextState = preprocessFrame(nextState, config.imageShape)
                    done = terminated or truncated

                    # 奖励裁剪，Pong 本身是 ±1，这里主要是为其他 Atari 游戏预留
                    rewardForBuffer = float(reward)
                    if config.clipReward:
                        rewardForBuffer = float(np.clip(rewardForBuffer, -1.0, 1.0))

                    # 注意：这里存 terminated 而不是 done；
                    # truncated 表示时间上限截断，计算 target 时仍需要 bootstrap
                    experience.push(
                        state, action, rewardForBuffer, nextState, terminated
                    )

                    # 经验池达到 warmup 数量后开始更新模型
                    if len(experience) >= config.warmupSteps:
                        states, actions, rewards, nextStates, dones = experience.sample(
                            config.batchSize
                        )

                        states = states.astype(np.float32) / 255.0
                        nextStates = nextStates.astype(np.float32) / 255.0

                        loss = agent.update(
                            states, actions, rewards, nextStates, dones
                        )
                        totalLoss += loss
                        lossCount += 1

                    # 统计信息与数据
                    state = nextState
                    totalReward += reward
                    stepsInEpisode += 1

                    if done:
                        break

                    if (config.maxStepsPerEpisode is not None
                            and stepsInEpisode >= config.maxStepsPerEpisode):
                        break

                agent.episodesCompleted += 1

                # 记录统计信息
                averageLoss = totalLoss / lossCount if lossCount > 0 else 0.0
                episodeRewards.append(totalReward)
                episodeLosses.append(averageLoss)
                epsilonHistory.append(agent.getCurrentEpsilon())

                # 计算移动平均奖励
                window = config.movingAverageWindow
                if len(episodeRewards) >= window:
                    movingAverage = float(np.mean(episodeRewards[-window:]))
                else:
                    movingAverage = float(np.mean(episodeRewards))
                movingAverageRewards.append(movingAverage)

                # 保存更新最佳模型
                if movingAverage > bestAverageReward:
                    bestAverageReward = movingAverage
                    agent.saveCheckpoint(bestModelPath)

                # 定期保存最新模型
                if config.saveFrequency > 0 and episode % config.saveFrequency == 0:
                    agent.saveCheckpoint(lastModelPath)

                # 定期日志输出
                if episode == 1 or episode % config.logFrequency == 0:
                    stats = agent.getTrainingStatistics()
                    print(
                        f"回合 {episode:4d} | "
                        f"奖励: {totalReward:7.2f} | "
                        f"步数: {stepsInEpisode:4d} | "
                        f"移动平均: {movingAverage:7.2f} | "
                        f"平均损失: {averageLoss:7.4f} | "
                        f"Epsilon: {stats['currentEpsilon']:.3f} | "
                        f"回放池: {len(experience):5d}"
                    )

        except KeyboardInterrupt:
            print("\n训练被中断，正在保存当前模型...")

        finally:
            if agent is not None and lastModelPath is not None:
                try:
                    agent.saveCheckpoint(lastModelPath)
                    print(f"模型已保存: {lastModelPath}")
                except Exception:
                    print("保存最终模型失败:")
                    traceback.print_exc()

            environment.env.close()
            print("环境已关闭")

    except Exception:
        # 把异常堆栈也同步记录到日志文件
        traceback.print_exc()
        raise

    finally:
        sys.stdout = originalStdout
        sys.stderr = originalStderr
        logFile.close()


if __name__ == "__main__":
    main()
