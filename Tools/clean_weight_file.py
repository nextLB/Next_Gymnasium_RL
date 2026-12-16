"""
    权重文件清理工具

    从训练程序保存的完整 checkpoint（包含目标网络、优化器状态等训练专用字段）中，
    提取推理程序真正需要的最小字段，另存为一份体积更小的推理权重文件。

    用法：
        1. 在 CleanWeightConfig 中设置源文件路径 sourcePath、输出路径 outputPath
           和训练算法 algorithm；
        2. 运行: python Tools/clean_weight_file.py

    不同算法（DQN / PPO 等）的 checkpoint 字段结构不同，这里通过 AlgorithmSpec
    按算法分类定义需要保留的字段，后续新增算法时只需在 ALGORITHM_SPECS 中登记。
"""

import os
import sys
import traceback
from dataclasses import dataclass

import torch


# 相对项目根目录的路径解析用到；同时保证从任意工作目录运行都能找到项目内模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# 推理程序（Inference/DQN_main.py 的 loadNetwork）校验时会读取的 config 字段；
# 其余训练超参数（优化器、调度器、评估等）推理用不到，可丢弃
INFERENCE_CONFIG_FIELDS = (
    "environmentName",
    "frameColor",
    "frameStackSize",
    "frameSize",
    "imageShape",
    "numActions",
)


@dataclass
class CleanWeightConfig:
    """权重清理配置参数"""

    # ---------- 路径 ----------
    # 源 checkpoint 路径：相对路径按项目根目录解析，也可以直接写绝对路径，
    # 例如 r"E:\LB\results\DQN_models\best_model.pth"
    sourcePath: str = r"Models/Pong-v5/best_model.pth"
    # 输出的推理权重路径：同样支持相对项目根目录或绝对路径
    outputPath: str = r"Models/Pong-v5/best_model_inference.pth"
    # 输出文件已存在时是否覆盖
    overwrite: bool = True

    # ---------- 算法 ----------
    # 训练算法名称，必须是 ALGORITHM_SPECS 中已登记的算法，例如 "DQN" / "PPO"
    algorithm: str = "DQN"


@dataclass(frozen=True)
class AlgorithmSpec:
    """某一种训练算法的推理字段规范"""

    name: str
    # 推理必需字段：checkpoint 中缺失时直接报错
    requiredFields: tuple[str, ...]
    # 推理可选字段：存在则保留，缺失则忽略
    optionalFields: tuple[str, ...]
    # config 中需要保留的字段；None 表示原样保留整个 config
    configFields: tuple[str, ...] | None = None


# 按算法分类的字段规范：
# - DQN：推理只用策略网络 policyNetworkState；
#   targetNetworkState（目标网络）、optimizerState（Adam 动量）、schedulerState 仅续训需要。
# - PPO：当前项目尚未实现 PPO 训练/推理，这里按旧版 previous_code/PPOAgent.py 的保存格式
#   （networkState + config + 统计字段）预留，后续实现 PPO 推理时按实际需要调整。
ALGORITHM_SPECS: dict[str, AlgorithmSpec] = {
    "DQN": AlgorithmSpec(
        name="DQN",
        requiredFields=("policyNetworkState",),
        optionalFields=("config", "stepsCompleted", "episodesCompleted"),
        configFields=INFERENCE_CONFIG_FIELDS,
    ),
    "PPO": AlgorithmSpec(
        name="PPO",
        requiredFields=("networkState",),
        optionalFields=("config", "stepsCompleted", "episodesCompleted"),
        configFields=INFERENCE_CONFIG_FIELDS,
    ),
}


def resolvePath(path: str) -> str:
    """相对路径按项目根目录解析，绝对路径原样返回"""
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))


def getAlgorithmSpec(algorithmName: str) -> AlgorithmSpec:
    """按算法名称获取字段规范（不区分大小写）"""
    normalized = str(algorithmName).strip().upper()
    spec = ALGORITHM_SPECS.get(normalized)

    if spec is None:
        supported = ", ".join(ALGORITHM_SPECS.keys())
        raise ValueError(f"不支持的算法: {algorithmName}，可选: {supported}")

    return spec


def formatSize(sizeBytes: int) -> str:
    """把字节数格式化为 MiB 字符串"""
    return f"{sizeBytes / 1024**2:.2f} MiB"


def calculateSizeBytes(value, seenStorageIds=None) -> int:
    """递归统计张量占用的字节数（相同底层存储只统计一次）"""
    if seenStorageIds is None:
        seenStorageIds = set()

    if torch.is_tensor(value):
        storageId = value.untyped_storage().data_ptr()
        if storageId in seenStorageIds:
            return 0
        seenStorageIds.add(storageId)
        return value.numel() * value.element_size()

    if isinstance(value, dict):
        return sum(
            calculateSizeBytes(item, seenStorageIds) for item in value.values()
        )

    if isinstance(value, (list, tuple)):
        return sum(
            calculateSizeBytes(item, seenStorageIds) for item in value
        )

    return 0


def filterConfig(configValue, configFields: tuple[str, ...] | None) -> tuple:
    """按字段名筛选 config，返回 (筛选后的 config, 缺失字段列表)

    兼容 checkpoint 中 config 为 dict 或对象两种形式；对象会被转换成 dict，
    以便序列化后仍能被推理程序的 getCheckpointConfigValue 读取。
    """
    if configFields is None:
        return configValue, []

    if isinstance(configValue, dict):
        filtered = {
            key: configValue[key] for key in configFields if key in configValue
        }
    else:
        filtered = {
            key: getattr(configValue, key)
            for key in configFields
            if hasattr(configValue, key)
        }

    missingFields = [key for key in configFields if key not in filtered]
    return filtered, missingFields


def extractInferenceCheckpoint(checkpoint: dict, spec: AlgorithmSpec) -> dict:
    """从完整 checkpoint 中提取推理需要的字段，返回新的字典"""
    missingFields = [
        field for field in spec.requiredFields if field not in checkpoint
    ]
    if missingFields:
        raise KeyError(
            f"{spec.name} checkpoint 缺少推理必需字段: {missingFields}；"
            f"当前 checkpoint 字段: {list(checkpoint.keys())}"
        )

    inferenceCheckpoint = {}

    for field in (*spec.requiredFields, *spec.optionalFields):
        if field not in checkpoint:
            continue

        value = checkpoint[field]

        if field == "config":
            value, missingConfigFields = filterConfig(value, spec.configFields)
            if missingConfigFields:
                print(
                    f"提示 | config 中缺少推理字段: {missingConfigFields}"
                    "（推理程序会跳过对应的一致性校验）"
                )

        inferenceCheckpoint[field] = value

    # 附加元信息，便于识别文件对应的算法；推理程序不会读取该字段
    inferenceCheckpoint["algorithm"] = spec.name

    return inferenceCheckpoint


def cleanWeightFile(config: CleanWeightConfig | None = None) -> str:
    """按配置提取推理权重并保存，返回输出文件路径"""
    if config is None:
        config = CleanWeightConfig()

    sourcePath = resolvePath(config.sourcePath)
    outputPath = resolvePath(config.outputPath)

    if not os.path.isfile(sourcePath):
        raise FileNotFoundError(f"找不到源权重文件: {sourcePath}")

    if os.path.normcase(sourcePath) == os.path.normcase(outputPath):
        raise ValueError(
            "输出路径不能与源文件路径相同，避免覆盖原始训练 checkpoint"
        )

    if os.path.exists(outputPath) and not config.overwrite:
        raise FileExistsError(f"输出文件已存在且 overwrite=False: {outputPath}")

    spec = getAlgorithmSpec(config.algorithm)

    print("=" * 64)
    print(f"源权重文件: {sourcePath}")
    print(f"算法: {spec.name}")

    try:
        checkpoint = torch.load(sourcePath, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"加载权重文件失败: {sourcePath}\n"
            "如果文件是训练中断时保存的，可能写入不完整，请换用完整保存的 checkpoint。"
        ) from exc

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"checkpoint 格式不正确，期望 dict，得到 {type(checkpoint).__name__}"
        )

    inferenceCheckpoint = extractInferenceCheckpoint(checkpoint, spec)
    keptFields = set(inferenceCheckpoint.keys()) - {"algorithm"}

    # 打印源 checkpoint 各字段的保留/丢弃情况
    print("-" * 64)
    print("源 checkpoint 字段分类:")
    for field, value in checkpoint.items():
        status = "保留" if field in keptFields else "丢弃"
        sizeText = formatSize(calculateSizeBytes(value))
        print(f"  {field:<22} {sizeText:>12}  [{status}]")
    print("-" * 64)

    outputDir = os.path.dirname(outputPath)
    if outputDir:
        os.makedirs(outputDir, exist_ok=True)

    torch.save(inferenceCheckpoint, outputPath)

    sourceSize = os.path.getsize(sourcePath)
    outputSize = os.path.getsize(outputPath)
    reduction = (1.0 - outputSize / sourceSize) * 100.0 if sourceSize > 0 else 0.0

    print(f"已保存推理权重文件: {outputPath}")
    print(f"保留字段: {list(inferenceCheckpoint.keys())}")
    print(
        f"文件大小: {formatSize(sourceSize)} -> {formatSize(outputSize)} "
        f"（减少 {reduction:.1f}%）"
    )
    print("=" * 64)

    return outputPath


def main() -> None:
    try:
        cleanWeightFile()
    except KeyboardInterrupt:
        print("\n操作已取消")
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
