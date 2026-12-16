"""
    DQN 训练主程序
"""

import os
import random
import shutil
import sys
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np
import torch

try:
    import psutil
except ImportError:
    psutil = None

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

    # ---------- 预处理与帧堆叠 ----------
    frameColor: str = "rgb"        # "rgb" 或 "gray"
    # 缩放目标 (height, width)；None 表示不缩放，保持原始分辨率
    frameSize: tuple[int, int] | None = (84, 84)
    frameStackSize: int = 4

    # 由预处理配置和 observationSpace 自动推导，格式 (C, H, W)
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
    # StepLR 的 step_size，单位是 update 次数（仅 schedulerName="StepLR" 时使用）
    lr_decay_steps: int = 200000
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
    # ReduceLROnPlateau：按评估表现自适应。评估指标持续提升时保持学习率不变，
    # 连续 patience 次评估没有明显提升时才乘以 factor，且不会低于 min_lr。
    schedulerName: str | None = "ReduceLROnPlateau"
    schedulerKwargs: dict = field(
        default_factory=lambda: {
            "mode": "max",              # 评估奖励越大越好
            "factor": 0.5,              # 触发时学习率减半
            "patience": 4,              # 连续 4 次评估没进步才衰减
            "threshold": 0.1,           # 至少提升 0.1 才算法进步
            "threshold_mode": "abs",
            "cooldown": 1,              # 衰减后等待 1 次评估再重新计数
            "min_lr": 1e-6,             # 学习率下限
        }
    )

    # ---------- 评估（用于自适应学习率） ----------
    evalFrequency: int = 10      # 每训练多少回合评估一次
    evalEpisodes: int = 3        # 每次评估跑多少个 greedy 回合
    evalSeed: int = 1234         # 评估固定种子，降低评估噪声
    evalMetricWindow: int = 3    # 对最近几次评估奖励再做移动平均

    # ---------- 探索 ----------
    initialEpsilon: float = 1.0
    finalEpsilon: float = 0.05
    epsilonDecaySteps: int = 50000

    # ---------- 日志与保存 ----------
    # 模型保存根目录：实际目录按游戏自动分到 <modelRoot>/<游戏名>，
    # 例如 E:\LB\results\DQN_models\Pong-v5
    modelRoot: str = r"E:\LB\results\DQN_models"

    # 以下两个目录由 modelRoot 和 environmentName 自动推导，无需手动修改
    # 模型保存目录：<modelRoot>/<游戏名>
    checkpointDir: str = field(default="", init=False)
    # 日志目录：<modelRoot>/<游戏名>/logs；每次运行会备份旧 train.log，再新建 train.log
    logDir: str = field(default="", init=False)

    logFileName: str = "train.log"
    logFrequency: int = 5
    movingAverageWindow: int = 50

    # ---------- 资源监控 ----------
    enableResourceMonitor: bool = True
    resourceMonitorInterval: float = 180.0   # 每多少秒输出一次资源信息

    def __post_init__(self) -> None:
        """根据 environmentName 自动生成按游戏区分的模型和日志目录"""
        gameName = self.environmentName.split("/")[-1].strip()
        self.checkpointDir = os.path.join(self.modelRoot, gameName)
        self.logDir = os.path.join(self.checkpointDir, "logs")


def preprocessFrame(
    frame: np.ndarray,
    colorMode: str = "rgb",
    frameSize: tuple[int, int] | None = None,
) -> np.ndarray:
    """将 ALE 原始观测转换为 CHW，并可缩放到指定分辨率

    注意：本函数必须与 Inference/DQN_main.py 中的同名函数保持一致。

    参数:
        frame:     RGB 观测 (H, W, 3) 或灰度观测 (H, W)，uint8
        colorMode: "rgb" 保留三通道；"gray" 转为单通道
        frameSize: 缩放目标 (height, width)；None 表示不缩放，保持原始分辨率

    返回:
        uint8 数组，形状 (C, H, W)
    """
    # 1. 颜色处理：灰度先转再缩放，计算量只有 RGB 缩放的 1/3
    if colorMode == "rgb":
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"rgb 模式需要 (H, W, 3) 的 RGB 观测，得到 shape={frame.shape}"
            )
        image = frame
    elif colorMode == "gray":
        if frame.ndim == 3 and frame.shape[2] == 3:
            image = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        elif frame.ndim == 2:
            image = frame
        else:
            raise ValueError(f"gray 模式的观测 shape 不支持: {frame.shape}")
    else:
        raise ValueError(f"不支持的 colorMode: {colorMode}")

    # 2. 分辨率缩放
    if frameSize is not None:
        if len(frameSize) != 2:
            raise ValueError(f"frameSize 需要 (height, width)，得到 {frameSize}")

        targetH, targetW = int(frameSize[0]), int(frameSize[1])
        if targetH <= 0 or targetW <= 0:
            raise ValueError(f"frameSize 必须为正整数，得到 {frameSize}")

        sourceH, sourceW = image.shape[:2]
        if (targetH, targetW) != (sourceH, sourceW):
            # 缩小用 INTER_AREA 抗混叠，放大用 INTER_LINEAR
            shrinking = targetH * targetW < sourceH * sourceW
            interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
            # 注意 cv2.resize 的 dsize 顺序是 (width, height)
            image = cv2.resize(image, (targetW, targetH), interpolation=interpolation)

    # 3. HWC -> CHW；ascontiguousarray 会复制，避免引用到环境复用的观测缓冲区
    if colorMode == "gray":
        return np.ascontiguousarray(image[None, :, :])   # (H, W) -> (1, H, W)

    return np.ascontiguousarray(image.transpose(2, 0, 1))  # (H, W, 3) -> (3, H, W)


def resolveImageShape(environment: AtariEnvironment,
                      config: TrainingConfig) -> tuple[int, int, int]:
    """根据预处理配置和原始观测空间推导模型输入形状，返回 (C, H, W)"""
    observationShape = tuple(environment.observationSpace.shape)

    # 当前只实现了 RGB 观测，形状应为 (H, W, 3)
    if len(observationShape) != 3 or observationShape[2] != 3:
        raise ValueError(
            f"当前训练流程仅支持 RGB 观测，observationSpace.shape={observationShape}"
        )

    if config.frameColor == "rgb":
        channelsPerFrame = 3
    elif config.frameColor == "gray":
        channelsPerFrame = 1
    else:
        raise ValueError(f"不支持的 frameColor: {config.frameColor}")

    if config.frameSize is not None:
        if len(config.frameSize) != 2:
            raise ValueError(f"frameSize 需要 (height, width)，得到 {config.frameSize}")
        frameH, frameW = int(config.frameSize[0]), int(config.frameSize[1])
        if frameH <= 0 or frameW <= 0:
            raise ValueError(f"frameSize 必须为正整数，得到 {config.frameSize}")
    else:
        frameH, frameW = observationShape[0], observationShape[1]

    return (
        channelsPerFrame * config.frameStackSize,
        frameH,
        frameW,
    )


def evaluatePolicy(agent: DQNAgent, environment: AtariEnvironment,
                   config: TrainingConfig) -> float:
    """用 ε=0 跑 evalEpisodes 个回合，返回平均奖励

    使用固定评估种子，保证不同评估之间可比；不会修改 epsilon、stepsCompleted
    等训练状态，也不会写入回放池。
    """
    rewards = []
    frames = deque(maxlen=config.frameStackSize)

    agent.policyNetwork.eval()

    try:
        with torch.inference_mode():
            for episode in range(config.evalEpisodes):
                state, info = environment.reset(seed=config.evalSeed + episode)

                firstFrame = preprocessFrame(state, config.frameColor, config.frameSize)
                frames.clear()
                for _ in range(config.frameStackSize):
                    frames.append(firstFrame)
                stackedState = np.concatenate(frames, axis=0)

                totalReward = 0.0
                steps = 0

                while True:
                    stateTensor = torch.as_tensor(
                        stackedState, dtype=torch.float32, device=config.device
                    ).div_(255.0).unsqueeze(0)

                    qValues = agent.policyNetwork(stateTensor)
                    action = int(qValues.argmax(dim=1).item())

                    nextState, reward, terminated, truncated, info = environment.step(action)

                    totalReward += reward
                    steps += 1

                    frames.append(
                        preprocessFrame(nextState, config.frameColor, config.frameSize)
                    )
                    stackedState = np.concatenate(frames, axis=0)

                    if terminated or truncated:
                        break

                    if (config.maxStepsPerEpisode is not None
                            and steps >= config.maxStepsPerEpisode):
                        break

                rewards.append(totalReward)
    finally:
        agent.policyNetwork.train()

    return float(np.mean(rewards)) if rewards else 0.0


def printDeviceInfo(agent=None) -> None:
    """打印 PyTorch、CUDA、CPU 与模型实际设备信息"""
    print("-" * 64)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA build: {torch.version.cuda}")

    if torch.cuda.is_available():
        print(f"CUDA available: True | GPU 数量: {torch.cuda.device_count()}")
        for index in range(torch.cuda.device_count()):
            print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
    else:
        print("CUDA available: False | GPU: 不可用，使用 CPU")

    print(f"CPU 线程数: {torch.get_num_threads()}")

    if agent is not None:
        modelDevice = next(agent.policyNetwork.parameters()).device
        print(f"模型实际设备: {modelDevice}")

    # 预热 psutil 的 CPU 采样，避免第一次读取返回 0
    if psutil is not None:
        psutil.cpu_percent(interval=None)

    print("-" * 64)


def getResourceUsage() -> dict:
    """获取当前 CPU、内存与 GPU 使用情况"""
    usage = {
        "cpuPercent": None,
        "processRamMb": None,
        "systemRamPercent": None,
        "gpuUtilPercent": None,
        "gpuMemUsedGb": None,
        "gpuMemTotalGb": None,
        "torchCudaAllocatedMb": None,
    }

    if psutil is not None:
        usage["cpuPercent"] = psutil.cpu_percent(interval=None)
        process = psutil.Process(os.getpid())
        usage["processRamMb"] = process.memory_info().rss / 1024**2
        usage["systemRamPercent"] = psutil.virtual_memory().percent

    if torch.cuda.is_available():
        try:
            usage["gpuUtilPercent"] = torch.cuda.utilization(0)
        except Exception:
            pass

        try:
            freeBytes, totalBytes = torch.cuda.mem_get_info(0)
            usage["gpuMemUsedGb"] = (totalBytes - freeBytes) / 1024**3
            usage["gpuMemTotalGb"] = totalBytes / 1024**3
        except Exception:
            pass

        try:
            usage["torchCudaAllocatedMb"] = torch.cuda.memory_allocated(0) / 1024**2
        except Exception:
            pass

    return usage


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
        if config.evalFrequency <= 0:
            raise ValueError("evalFrequency 必须为正整数")
        if config.evalEpisodes <= 0:
            raise ValueError("evalEpisodes 必须为正整数")
        if config.evalMetricWindow <= 0:
            raise ValueError("evalMetricWindow 必须为正整数")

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
        evalEnvironment = None

        try:
            # 评估使用独立的环境，避免影响训练环境的随机状态
            evalEnvironment = AtariEnvironment(
                config.environmentName, config.observationType
            )
            config.imageShape = resolveImageShape(environment, config)
            config.numActions = environment.numActions

            print("=" * 64)
            print(f"环境: {config.environmentName}")
            print(f"设备: {config.device}")
            print(f"动作数: {config.numActions} | 动作含义: {environment.actionMeanings}")
            print(
                f"原始观测: {tuple(environment.observationSpace.shape)} | "
                f"模型输入: {config.imageShape} | "
                f"帧堆叠: {config.frameStackSize} × "
                f"{config.imageShape[1]}×{config.imageShape[2]} {config.frameColor} | "
                f"回放容量: {config.replayBufferCapacity}"
            )
            print(
                f"训练回合数: {config.trainingEpisodes} | "
                f"warmup: {config.warmupSteps} | batch: {config.batchSize}"
            )
            print(
                f"学习率: {config.learningRate} | "
                f"调度器: {config.schedulerName if config.schedulerName else '固定学习率'}"
            )
            print(
                f"评估: 每 {config.evalFrequency} 训练回合 × {config.evalEpisodes} 回合 | "
                f"评估种子: {config.evalSeed}"
            )
            print(f"模型保存目录: {config.checkpointDir}")
            print("=" * 64)

            # 创建智能体和经验池
            agent = DQNAgent(config)
            experience = GeneralExperienceBuffer(
                config.replayBufferCapacity, config.frameStackSize
            )

            # 打印硬件与设备信息
            printDeviceInfo(agent)

            # 训练统计
            episodeRewards = []
            episodeLosses = []
            movingAverageRewards = []
            epsilonHistory = []
            evalRewardHistory = []
            bestEpisodeReward = -float("inf")

            bestModelPath = os.path.join(config.checkpointDir, "best_model.pth")
            lastModelPath = os.path.join(config.checkpointDir, "last_model.pth")

            os.makedirs(config.checkpointDir, exist_ok=True)

            # 资源监控计时起点
            lastMonitorTime = time.perf_counter()
            lastMonitorSteps = agent.stepsCompleted
            lastMonitorUpdates = agent.updateCount

            for episode in range(1, config.trainingEpisodes + 1):
                # 只在第一个回合固定随机种子，后续回合让环境继续使用自身随机状态
                if episode == 1:
                    state, info = environment.reset(seed=config.seed)
                else:
                    state, info = environment.reset()

                state = experience.resetFrameStack(
                    preprocessFrame(state, config.frameColor, config.frameSize)
                )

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
                    nextState = experience.appendFrame(
                        preprocessFrame(nextState, config.frameColor, config.frameSize)
                    )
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

                    # 按时间间隔输出 CPU / 内存 / GPU / 训练速度
                    if config.enableResourceMonitor:
                        now = time.perf_counter()
                        if now - lastMonitorTime >= config.resourceMonitorInterval:
                            elapsed = now - lastMonitorTime
                            usage = getResourceUsage()

                            stepsPerSecond = (
                                (agent.stepsCompleted - lastMonitorSteps) / elapsed
                                if elapsed > 0 else 0.0
                            )
                            updatesPerSecond = (
                                (agent.updateCount - lastMonitorUpdates) / elapsed
                                if elapsed > 0 else 0.0
                            )

                            parts = []
                            if usage["cpuPercent"] is not None:
                                parts.append(f"CPU: {usage['cpuPercent']:.0f}%")
                            if usage["processRamMb"] is not None:
                                parts.append(f"进程内存: {usage['processRamMb']:.0f}MB")
                            if usage["systemRamPercent"] is not None:
                                parts.append(f"系统内存: {usage['systemRamPercent']:.0f}%")

                            if torch.cuda.is_available():
                                gpuUtil = usage["gpuUtilPercent"]
                                gpuUtilText = f"{gpuUtil}%" if gpuUtil is not None else "未知"
                                parts.append(f"GPU: {gpuUtilText}")

                                if usage["gpuMemUsedGb"] is not None:
                                    parts.append(
                                        f"显存: {usage['gpuMemUsedGb']:.2f}/"
                                        f"{usage['gpuMemTotalGb']:.2f}GB"
                                    )

                                if usage["torchCudaAllocatedMb"] is not None:
                                    parts.append(
                                        f"Torch显存: {usage['torchCudaAllocatedMb']:.0f}MB"
                                    )
                            else:
                                parts.append("GPU: 不可用")

                            parts.append(f"速度: {stepsPerSecond:.1f} step/s")
                            parts.append(f"更新: {updatesPerSecond:.1f} update/s")

                            print(f"资源 | {' | '.join(parts)}")

                            lastMonitorTime = now
                            lastMonitorSteps = agent.stepsCompleted
                            lastMonitorUpdates = agent.updateCount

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

                # 定期 greedy 评估，并用评估奖励驱动自适应学习率
                if episode == 1 or episode % config.evalFrequency == 0:
                    evalReward = evaluatePolicy(agent, evalEnvironment, config)
                    evalRewardHistory.append(evalReward)

                    evalMetric = float(np.mean(
                        evalRewardHistory[-config.evalMetricWindow:]
                    ))
                    agent.stepScheduler(evalMetric)

                    currentLr = agent.optimizer.param_groups[0]["lr"]
                    print(
                        f"评估 | 回合 {episode:4d} | "
                        f"评估奖励: {evalReward:7.2f} | "
                        f"平滑指标: {evalMetric:7.2f} | "
                        f"LR: {currentLr:.2e}"
                    )

                # 保存更新最佳模型：以训练回合总奖励（日志中的“奖励”）严格创新高为准
                if totalReward > bestEpisodeReward:
                    bestEpisodeReward = totalReward
                    agent.saveCheckpoint(bestModelPath)
                    print(
                        f"保存最优模型 | 回合 {episode:4d} | "
                        f"奖励: {totalReward:7.2f} | 步数: {stepsInEpisode:4d}"
                    )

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
                        f"LR: {stats['learningRate']:.2e} | "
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

            if evalEnvironment is not None:
                evalEnvironment.env.close()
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
