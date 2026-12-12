"""
    DQN 推理主程序：加载训练好的模型，在指定 Atari 游戏中实时演示决策
"""

import os
import sys
from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

# 让脚本在任意工作目录下都能导入项目内的模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Agents.DQN_agent import ResNetDeepQNetwork
from Environment.atari import AtariEnvironment


@dataclass
class InferenceConfig:
    """推理配置参数"""

    # ---------- 模型 ----------
    # 默认指向训练输出目录，可按实际路径修改
    modelPath: str = r"E:\LB\results\DQN_models\best_model.pth"

    # ---------- 环境 ----------
    environmentName: str = "ALE/Pong-v5"
    observationType: str = "rgb"
    seed: int | None = 42

    # ---------- 预处理 ----------
    frameColor: str = "rgb"
    frameStackSize: int = 4

    # ---------- 推理 ----------
    numEpisodes: int = 5
    maxStepsPerEpisode: int | None = None
    delayMs: int = 30
    device: torch.device = field(
        default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # ---------- 显示 ----------
    render: bool = True
    windowScale: int = 2
    showOverlay: bool = True
    showQValues: bool = True


def preprocessFrame(frame: np.ndarray, colorMode: str = "rgb") -> np.ndarray:
    """将 ALE 原始分辨率观测转换为 CHW，不做 resize

    注意：本函数必须与 Train/DQN_main.py 中的同名函数保持一致。
    """
    if colorMode == "rgb":
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"rgb 模式需要 (H, W, 3) 的 RGB 观测，得到 shape={frame.shape}"
            )
        return np.ascontiguousarray(frame.transpose(2, 0, 1))

    if colorMode == "gray":
        if frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        elif frame.ndim == 2:
            gray = frame
        else:
            raise ValueError(f"gray 模式的观测 shape 不支持: {frame.shape}")
        return np.ascontiguousarray(gray[None, :, :])

    raise ValueError(f"不支持的 colorMode: {colorMode}")


def getCheckpointConfigValue(checkpointConfig, key: str):
    """从 checkpoint 的 config 中取字段，兼容 dict 和对象两种形式"""
    if isinstance(checkpointConfig, dict):
        return checkpointConfig.get(key)
    return getattr(checkpointConfig, key, None)


def loadNetwork(config: InferenceConfig, environment: AtariEnvironment) -> tuple:
    """加载 checkpoint，重建网络并载入策略权重

    返回:
        (network, imageShape, numActions, checkpoint)
    """
    if not os.path.exists(config.modelPath):
        raise FileNotFoundError(f"找不到模型文件: {config.modelPath}")

    try:
        checkpoint = torch.load(
            config.modelPath, map_location=config.device, weights_only=False
        )
    except Exception as exc:
        raise RuntimeError(
            f"加载模型失败: {config.modelPath}\n"
            "如果训练仍在进行，模型文件可能正在写入，请先复制一份再加载。"
        ) from exc

    if "policyNetworkState" not in checkpoint:
        raise KeyError(
            "checkpoint 中缺少 policyNetworkState，"
            "请确认这是 DQNAgent.saveCheckpoint 保存的文件"
        )

    checkpointConfig = checkpoint.get("config")

    # 环境原始观测是 HWC，模型输入是 CHW + 帧堆叠
    observationShape = tuple(environment.observationSpace.shape)
    if len(observationShape) != 3 or observationShape[2] != 3:
        raise ValueError(
            f"当前推理只支持 RGB 观测，observationSpace.shape={observationShape}"
        )

    # 防止拿一个游戏的模型去跑另一个游戏
    checkpointEnv = getCheckpointConfigValue(checkpointConfig, "environmentName")
    if checkpointEnv is not None and checkpointEnv != config.environmentName:
        raise ValueError(
            f"checkpoint 是在 {checkpointEnv} 上训练的，"
            f"当前推理环境是 {config.environmentName}"
        )

    if config.frameColor == "rgb":
        channelsPerFrame = 3
    elif config.frameColor == "gray":
        channelsPerFrame = 1
    else:
        raise ValueError(f"不支持的 frameColor: {config.frameColor}")

    expectedImageShape = (
        channelsPerFrame * config.frameStackSize,
        observationShape[0],
        observationShape[1],
    )

    # checkpoint 中记录的预处理参数必须与当前推理配置一致
    for key, currentValue in (
        ("frameColor", config.frameColor),
        ("frameStackSize", config.frameStackSize),
    ):
        checkpointValue = getCheckpointConfigValue(checkpointConfig, key)
        if checkpointValue is not None and checkpointValue != currentValue:
            raise ValueError(
                f"checkpoint 的 {key}={checkpointValue} 与当前推理配置 "
                f"{currentValue} 不一致"
            )

    imageShape = getCheckpointConfigValue(checkpointConfig, "imageShape")
    if imageShape is None:
        imageShape = expectedImageShape
    else:
        imageShape = tuple(int(value) for value in imageShape)

    if imageShape != expectedImageShape:
        raise ValueError(
            f"checkpoint 的 imageShape={imageShape} 与当前推理预处理 "
            f"{expectedImageShape} 不一致；请确认模型和预处理配置匹配"
        )

    environmentNumActions = environment.actionSpace.n
    numActions = getCheckpointConfigValue(checkpointConfig, "numActions")
    if numActions is None or int(numActions) == 0:
        numActions = environmentNumActions
    else:
        numActions = int(numActions)

    if numActions != environmentNumActions:
        raise ValueError(
            f"checkpoint 的 numActions={numActions} 与当前环境 {environmentNumActions} 不一致；"
            "请确认模型和游戏匹配"
        )

    network = ResNetDeepQNetwork(imageShape, numActions).to(config.device)

    try:
        network.load_state_dict(checkpoint["policyNetworkState"])
    except RuntimeError as exc:
        raise RuntimeError(
            "模型权重与网络结构不匹配，请确认 checkpoint 和游戏/输入形状一致"
        ) from exc

    network.eval()
    return network, imageShape, numActions, checkpoint


def visualizeFrame(frame: np.ndarray, windowName: str, delayMs: int,
                   lines: list[str], config: InferenceConfig) -> bool:
    """显示一帧画面，并叠加文字信息

    返回:
        True  -> 继续
        False -> 用户按下 q / Esc
    """
    display = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    if config.windowScale > 1:
        display = cv2.resize(
            display,
            None,
            fx=config.windowScale,
            fy=config.windowScale,
            interpolation=cv2.INTER_NEAREST,
        )

    if config.showOverlay:
        y = 24
        for line in lines:
            cv2.putText(
                display,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            y += 22

    cv2.imshow(windowName, display)
    key = cv2.waitKey(max(1, delayMs)) & 0xFF

    if key in (ord("q"), 27):
        return False

    # 用户直接关闭窗口时也停止推理
    try:
        if cv2.getWindowProperty(windowName, cv2.WND_PROP_VISIBLE) < 1:
            return False
    except cv2.error:
        return False

    return True


def runInference(config: InferenceConfig) -> None:
    """加载模型并在指定游戏中执行推理演示"""
    environment = AtariEnvironment(config.environmentName, config.observationType)
    windowName = f"DQN Inference - {config.environmentName.split('/')[-1]}"

    try:
        network, imageShape, numActions, checkpoint = loadNetwork(config, environment)

        print("=" * 64)
        print(f"环境: {config.environmentName}")
        print(f"模型: {config.modelPath}")
        print(f"设备: {config.device}")
        if config.device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"输入形状: {imageShape} | 动作数: {numActions} | "
            f"帧堆叠: {config.frameStackSize}×{imageShape[1]}×{imageShape[2]} "
            f"{config.frameColor}"
        )
        print(f"动作含义: {environment.actionMeanings}")
        print(
            f"训练进度: stepsCompleted={checkpoint.get('stepsCompleted', '未知')} | "
            f"episodesCompleted={checkpoint.get('episodesCompleted', '未知')}"
        )
        print(f"推理回合数: {config.numEpisodes} | 显示延迟: {config.delayMs}ms")
        print("=" * 64)

        episodeRewards = []
        frames = deque(maxlen=config.frameStackSize)

        for episode in range(1, config.numEpisodes + 1):
            if episode == 1:
                state, info = environment.reset(seed=config.seed)
            else:
                state, info = environment.reset()

            firstFrame = preprocessFrame(state, config.frameColor)
            frames.clear()
            for _ in range(config.frameStackSize):
                frames.append(firstFrame)
            stackedState = np.concatenate(frames, axis=0)

            totalReward = 0.0
            steps = 0
            actionCounts = Counter()

            while True:
                stateTensor = torch.as_tensor(
                    stackedState, dtype=torch.float32, device=config.device
                ).div_(255.0).unsqueeze(0)

                with torch.inference_mode():
                    qValues = network(stateTensor)

                action = int(qValues.argmax(dim=1).item())
                qValuesNp = qValues.squeeze(0).detach().cpu().numpy()
                actionName = environment.actionMeanings[action]

                nextState, reward, terminated, truncated, info = environment.step(action)

                frames.append(preprocessFrame(nextState, config.frameColor))
                stackedState = np.concatenate(frames, axis=0)

                totalReward += reward
                steps += 1
                actionCounts[actionName] += 1

                if config.render:
                    lines = [
                        f"Episode {episode}/{config.numEpisodes}  Step {steps}",
                        f"Total Reward: {totalReward:.1f}",
                        f"Action: {actionName} ({action})",
                    ]
                    if config.showQValues:
                        qText = "Q: [" + ", ".join(
                            f"{value:.2f}" for value in qValuesNp
                        ) + "]"
                        lines.append(qText)

                    if not visualizeFrame(
                        nextState, windowName, config.delayMs, lines, config
                    ):
                        print("\n用户按 q/Esc，停止推理")
                        return

                if terminated or truncated:
                    break

                if (config.maxStepsPerEpisode is not None
                        and steps >= config.maxStepsPerEpisode):
                    break

            episodeRewards.append(totalReward)
            print(
                f"回合 {episode} | 奖励: {totalReward:7.2f} | 步数: {steps:5d} | "
                f"动作分布: {dict(actionCounts)}"
            )

        if episodeRewards:
            print(
                f"推理完成 | 平均奖励: {float(np.mean(episodeRewards)):.2f} | "
                f"回合数: {len(episodeRewards)}"
            )

    finally:
        environment.env.close()
        if config.render:
            cv2.destroyAllWindows()
            cv2.waitKey(1)


def main(config: InferenceConfig | None = None) -> None:
    if config is None:
        config = InferenceConfig()
    runInference(config)


if __name__ == "__main__":
    main()
