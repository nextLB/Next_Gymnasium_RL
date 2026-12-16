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
    modelPath: str = r"Models/Pong-v5/best_DQN_model_inference.pth"

    # ---------- 环境 ----------
    environmentName: str = "ALE/Pong-v5"
    observationType: str = "rgb"
    seed: int | None = 42

    # ---------- 预处理 ----------
    frameColor: str = "rgb"
    # 缩放目标 (height, width)；None 表示不缩放，保持原始分辨率
    frameSize: tuple[int, int] | None = (84, 84)
    frameStackSize: int = 4

    # ---------- 推理 ----------
    numEpisodes: int = 1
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

    # ---------- 视频保存 ----------
    saveVideo: bool = True                 # 是否在可视化同时录制视频
    # 视频保存路径（.mp4）；相对路径按项目根目录解析，也可以写绝对路径
    videoPath: str = r"Models/Pong-v5/inference.mp4"
    saveGif: bool = True                  # 推理结束时是否把视频转成同名 .gif
    videoFps: int = 30                     # 写入视频的帧率


def preprocessFrame(
    frame: np.ndarray,
    colorMode: str = "rgb",
    frameSize: tuple[int, int] | None = None,
) -> np.ndarray:
    """将 ALE 原始观测转换为 CHW，并可缩放到指定分辨率

    注意：本函数必须与 Train/DQN_main.py 中的同名函数保持一致。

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

    if config.frameSize is not None:
        if len(config.frameSize) != 2:
            raise ValueError(f"frameSize 需要 (height, width)，得到 {config.frameSize}")
        frameH, frameW = int(config.frameSize[0]), int(config.frameSize[1])
        if frameH <= 0 or frameW <= 0:
            raise ValueError(f"frameSize 必须为正整数，得到 {config.frameSize}")
    else:
        frameH, frameW = observationShape[0], observationShape[1]

    expectedImageShape = (
        channelsPerFrame * config.frameStackSize,
        frameH,
        frameW,
    )

    # checkpoint 中记录的预处理参数必须与当前推理配置一致
    for key, currentValue in (
        ("frameColor", config.frameColor),
        ("frameStackSize", config.frameStackSize),
        ("frameSize", config.frameSize),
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


# GIF 体积控制：转换时按目标帧率抽帧（视频本身仍按完整帧率保存）
GIF_TARGET_FPS = 15


def resolveProjectPath(path: str) -> str:
    """相对路径按项目根目录解析，绝对路径原样返回"""
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))


def createVideoWriter(config: InferenceConfig,
                      observationShape: tuple) -> cv2.VideoWriter | None:
    """按配置创建 MP4 视频写入器；不需要录制时返回 None

    参数:
        observationShape: 环境原始观测形状 (H, W, 3)
    """
    if not config.saveVideo:
        return None

    if not config.render:
        print("提示 | render=False 时不显示画面，也不会录制视频")
        return None

    if config.videoFps <= 0:
        raise ValueError(f"videoFps 必须为正整数，得到 {config.videoFps}")

    videoPath = resolveProjectPath(config.videoPath)
    outputDir = os.path.dirname(videoPath)
    if outputDir:
        os.makedirs(outputDir, exist_ok=True)

    frameHeight, frameWidth = int(observationShape[0]), int(observationShape[1])
    scale = config.windowScale if config.windowScale > 1 else 1
    frameSize = (frameWidth * scale, frameHeight * scale)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(videoPath, fourcc, float(config.videoFps), frameSize)

    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频文件: {videoPath}")

    print(
        f"视频保存已开启: {videoPath} | "
        f"{frameSize[0]}x{frameSize[1]} | {config.videoFps}fps"
    )
    return writer


def writeVideoFrame(writer: cv2.VideoWriter | None, display: np.ndarray) -> None:
    """把一帧显示画面（BGR）写入视频；writer 为 None 时忽略"""
    if writer is not None:
        writer.write(display)


def closeVideoWriter(writer: cv2.VideoWriter | None,
                     config: InferenceConfig) -> None:
    """释放视频写入器，并打印视频保存结果"""
    if writer is None:
        return

    writer.release()

    videoPath = resolveProjectPath(config.videoPath)
    if os.path.isfile(videoPath):
        sizeMb = os.path.getsize(videoPath) / 1024**2
        print(f"视频已保存: {videoPath} | {sizeMb:.2f} MiB")


def convertVideoToGif(config: InferenceConfig) -> str | None:
    """把已保存的 MP4 视频整体转换为同名 .gif

    为避免 GIF 过大，按 GIF_TARGET_FPS 抽帧；返回保存的 GIF 路径，
    未开启或视频无效时返回 None。
    """
    if not config.saveGif:
        return None

    videoPath = resolveProjectPath(config.videoPath)
    if not os.path.isfile(videoPath):
        print(f"跳过 GIF 转换：找不到视频文件 {videoPath}")
        return None

    # 延迟导入，未开启 GIF 转换时不依赖 Pillow
    from PIL import Image

    gifPath = os.path.splitext(videoPath)[0] + ".gif"
    fps = max(1, int(config.videoFps))

    # 抽帧步长：videoFps=30、GIF_TARGET_FPS=15 时每 2 帧取 1 帧
    frameStep = max(1, int(round(fps / GIF_TARGET_FPS)))
    frameDurationMs = max(1, int(round(1000.0 * frameStep / fps)))

    capture = cv2.VideoCapture(videoPath)
    images = []
    try:
        frameIndex = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frameIndex % frameStep == 0:
                # OpenCV 读出的是 BGR，Pillow 需要 RGB
                rgbFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                images.append(Image.fromarray(rgbFrame))
            frameIndex += 1
    finally:
        capture.release()

    if not images:
        print(f"跳过 GIF 转换：视频中没有可用帧 {videoPath}")
        return None

    print(f"正在转换 GIF: {gifPath}（{len(images)} 帧）...")
    images[0].save(
        gifPath,
        save_all=True,
        append_images=images[1:],
        duration=frameDurationMs,
        loop=0,
    )

    sizeMb = os.path.getsize(gifPath) / 1024**2
    print(f"GIF 已保存: {gifPath} | {sizeMb:.2f} MiB")
    return gifPath


def visualizeFrame(frame: np.ndarray, windowName: str, delayMs: int,
                   lines: list[str], config: InferenceConfig,
                   videoWriter: cv2.VideoWriter | None = None) -> bool:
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

    # 把最终显示画面写入视频（未开启录制时 writer 为 None，什么也不做）
    writeVideoFrame(videoWriter, display)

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
    videoWriter = None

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

        videoWriter = createVideoWriter(config, environment.observationSpace.shape)

        episodeRewards = []
        frames = deque(maxlen=config.frameStackSize)

        for episode in range(1, config.numEpisodes + 1):
            if episode == 1:
                state, info = environment.reset(seed=config.seed)
            else:
                state, info = environment.reset()

            firstFrame = preprocessFrame(state, config.frameColor, config.frameSize)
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

                frames.append(
                    preprocessFrame(nextState, config.frameColor, config.frameSize)
                )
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
                        nextState, windowName, config.delayMs, lines,
                        config, videoWriter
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
        closeVideoWriter(videoWriter, config)
        if videoWriter is not None:
            try:
                convertVideoToGif(config)
            except Exception as exc:
                print(f"GIF 转换失败: {exc}")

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
