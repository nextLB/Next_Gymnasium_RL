"""
    DQN 智能体：网络结构、动作选择与参数更新
"""

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class ResidualBlock(nn.Module):
    def __init__(self, inChannels: int, outChannels: int, stride: int = 1) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(
            inChannels, outChannels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outChannels)
        self.conv2 = nn.Conv2d(
            outChannels, outChannels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(outChannels)

        # 快捷连接：通道数或尺寸不一致时用 1×1 卷积对齐
        self.shortcut = nn.Sequential()
        if stride != 1 or inChannels != outChannels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inChannels, outChannels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(outChannels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        residual = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out += residual
        out = F.relu(out)

        return out


class ResNetDeepQNetwork(nn.Module):
    def __init__(self, inputShape: tuple[int, int, int], numActions: int) -> None:
        """创建 ResNet DQN 网络

        参数:
            inputShape: 输入形状 (C, H, W)。RGB 单帧为 (3, H, W)；
                        灰度单帧为 (1, H, W)；多帧堆叠时 C 为通道总数
            numActions: 动作数量
        """
        super().__init__()

        self.inputShape = inputShape
        self.numActions = numActions

        self.conv1 = nn.Conv2d(inputShape[0], 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        # ResNet 层
        self.layer1 = self._makeLayer(64, 64, numBlocks=2, stride=1)
        self.layer2 = self._makeLayer(64, 128, numBlocks=2, stride=2)
        self.layer3 = self._makeLayer(128, 256, numBlocks=2, stride=2)
        self.layer4 = self._makeLayer(256, 512, numBlocks=2, stride=2)

        # 自适应平均池化到固定尺寸
        self.adaptiveAvgPool = nn.AdaptiveAvgPool2d((1, 1))

        # 全连接层：输出每个动作的 Q 值
        self.fc = nn.Linear(512, numActions)

        self._initializeWeights()

    def _makeLayer(self, inChannels: int, outChannels: int, numBlocks: int,
                   stride: int) -> nn.Sequential:
        """创建 ResNet 层"""
        strides = [stride] + [1] * (numBlocks - 1)
        layers = []

        for currentStride in strides:
            layers.append(ResidualBlock(inChannels, outChannels, currentStride))
            inChannels = outChannels

        return nn.Sequential(*layers)

    def _initializeWeights(self) -> None:
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0.0, 0.01)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，返回每个动作的 Q 值

        参数:
            x: 输入张量，形状为 (batchSize, C, H, W)，float32，范围 [0, 1]

        返回:
            Q 值张量，形状为 (batchSize, numActions)
        """
        x = F.relu(self.bn1(self.conv1(x)))

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.adaptiveAvgPool(x)
        x = x.flatten(1)
        x = self.fc(x)

        return x


class DQNAgent:
    def __init__(self, config) -> None:
        """创建 DQN 智能体

        参数:
            config: 配置对象，需包含以下属性：
                    imageShape、numActions、device、
                    initialEpsilon、finalEpsilon、epsilonDecaySteps、
                    discountFactor、targetUpdateFrequency、max_grad_norm、
                    learningRate、optimizerName、optimizerKwargs、
                    schedulerName、schedulerKwargs、lr_decay_steps
        """
        self.name = "DQNAgent"
        self.config = config

        # 策略网络与目标网络
        self.policyNetwork = ResNetDeepQNetwork(
            self.config.imageShape, self.config.numActions
        ).to(self.config.device)
        self.targetNetwork = ResNetDeepQNetwork(
            self.config.imageShape, self.config.numActions
        ).to(self.config.device)

        # 初始化时让目标网络与策略网络保持一致
        self._updateTargetNetwork()
        self.targetNetwork.eval()
        for parameter in self.targetNetwork.parameters():
            parameter.requires_grad = False

        # 优化器与学习率调度器（类型和参数均由 config 决定）
        self.optimizer = self._createOptimizer()
        self.scheduler = self._createScheduler()

        # 训练状态
        self.stepsCompleted = 0      # 动作选择次数，用于 epsilon 衰减
        self.episodesCompleted = 0
        self.updateCount = 0         # 参数更新次数，用于目标网络同步
        self.lastLoss = 0.0

    def _createOptimizer(self) -> optim.Optimizer:
        """根据 config 创建优化器

        config.optimizerName 对应 torch.optim 中的类名，例如 Adam、AdamW、RMSprop、SGD；
        config.optimizerKwargs 是传给优化器的额外参数，例如 Adam 的 eps、weight_decay。
        """
        optimizerName = self.config.optimizerName
        optimizerClass = getattr(optim, optimizerName, None)

        if (optimizerClass is None or not isinstance(optimizerClass, type)
                or not issubclass(optimizerClass, optim.Optimizer)):
            raise ValueError(f"不支持的优化器: {optimizerName}")

        optimizerKwargs = dict(getattr(self.config, "optimizerKwargs", {}))

        return optimizerClass(
            self.policyNetwork.parameters(),
            lr=self.config.learningRate,
            **optimizerKwargs,
        )

    def _createScheduler(self) -> optim.lr_scheduler.LRScheduler | None:
        """根据 config 创建学习率调度器

        config.schedulerName 对应 torch.optim.lr_scheduler 中的类名，
        例如 StepLR、ExponentialLR、CosineAnnealingLR、ReduceLROnPlateau；
        设为 None 表示不使用调度器。
        config.schedulerKwargs 是传给调度器的额外参数。
        ReduceLROnPlateau 由训练循环调用 stepScheduler(metric) 驱动。
        """
        schedulerName = getattr(self.config, "schedulerName", None)

        if schedulerName is None or str(schedulerName).strip().lower() in ("", "none"):
            return None

        schedulerClass = getattr(optim.lr_scheduler, schedulerName, None)

        if (schedulerClass is None or not isinstance(schedulerClass, type)
                or not issubclass(schedulerClass, optim.lr_scheduler.LRScheduler)):
            raise ValueError(f"不支持的调度器: {schedulerName}")

        schedulerKwargs = dict(getattr(self.config, "schedulerKwargs", {}))

        # StepLR 的 step_size 默认沿用 config.lr_decay_steps，
        # 也可以在 schedulerKwargs 中显式覆盖
        if (schedulerClass is optim.lr_scheduler.StepLR
                and "step_size" not in schedulerKwargs):
            schedulerKwargs["step_size"] = self.config.lr_decay_steps

        return schedulerClass(self.optimizer, **schedulerKwargs)

    def _updateTargetNetwork(self) -> None:
        """将策略网络参数硬同步到目标网络

        说明:
            旧实现先硬拷贝再按 tau 软混合，结果恒等于策略网络参数；
            这里明确改为硬同步。如需软更新，可单独实现。
        """
        self.targetNetwork.load_state_dict(self.policyNetwork.state_dict())

    def selectAction(self, state) -> int:
        """使用 ε-greedy 策略选择动作

        参数:
            state: 单个状态，形状为 (C, H, W) 或 (1, C, H, W)；
                   需已归一化到 [0, 1]，dtype 为 float32

        返回:
            动作编号
        """
        state = torch.as_tensor(state, dtype=torch.float32, device=self.config.device)
        if state.dim() == 3:
            state = state.unsqueeze(0)

        if state.dim() != 4 or state.shape[0] != 1:
            raise ValueError(
                f"selectAction 需要单个状态，当前 shape={tuple(state.shape)}"
            )

        self.stepsCompleted += 1
        epsilon = self._calculateCurrentEpsilon()

        if random.random() > epsilon:
            # 动作选择时固定 BatchNorm 的统计量，避免单样本统计干扰
            self.policyNetwork.eval()
            with torch.no_grad():
                qValues = self.policyNetwork(state)
            return int(qValues.argmax(dim=1).item())

        return random.randrange(self.config.numActions)

    def _calculateCurrentEpsilon(self) -> float:
        """按已执行的动作步数计算当前 epsilon"""
        return float(
            self.config.finalEpsilon
            + (self.config.initialEpsilon - self.config.finalEpsilon)
            * np.exp(-1.0 * self.stepsCompleted / self.config.epsilonDecaySteps)
        )

    def getCurrentEpsilon(self) -> float:
        """获取当前 epsilon 值"""
        return self._calculateCurrentEpsilon()

    def update(self, states, actions, rewards, nextStates, dones) -> float:
        """使用一个 batch 更新网络参数

        参数:
            states:     当前状态，形状为 (batchSize, C, H, W)，float32，范围 [0, 1]
            actions:    动作编号，形状为 (batchSize,)
            rewards:    奖励，形状为 (batchSize,)
            nextStates: 下一状态，形状为 (batchSize, C, H, W)
            dones:      终止标志，形状为 (batchSize,)；对应 terminated，
                        truncated 不应置为 1

        返回:
            当前 batch 的 loss 值
        """
        states = torch.as_tensor(states, dtype=torch.float32, device=self.config.device)
        actions = torch.as_tensor(
            actions, dtype=torch.long, device=self.config.device
        ).reshape(-1)
        rewards = torch.as_tensor(
            rewards, dtype=torch.float32, device=self.config.device
        ).reshape(-1)
        nextStates = torch.as_tensor(
            nextStates, dtype=torch.float32, device=self.config.device
        )
        dones = torch.as_tensor(
            dones, dtype=torch.float32, device=self.config.device
        ).reshape(-1)

        # 参数更新时启用 BatchNorm 的训练模式
        self.policyNetwork.train()

        # Double DQN：policy 网络选动作，target 网络评估 Q 值
        with torch.no_grad():
            nextActions = self.policyNetwork(nextStates).argmax(dim=1, keepdim=True)
            nextQValues = self.targetNetwork(nextStates).gather(1, nextActions).squeeze(1)
            targetQValues = rewards + self.config.discountFactor * nextQValues * (1.0 - dones)

        # 当前状态对应的 Q 值
        currentQValues = self.policyNetwork(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Huber loss
        loss = F.smooth_l1_loss(currentQValues, targetQValues)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.policyNetwork.parameters(), self.config.max_grad_norm
        )
        self.optimizer.step()

        # ReduceLROnPlateau 需要评估指标，由训练循环调用 stepScheduler()；
        # 其他调度器（StepLR 等）仍按更新次数在这里 step。
        if (self.scheduler is not None
                and not isinstance(
                    self.scheduler, optim.lr_scheduler.ReduceLROnPlateau
                )):
            self.scheduler.step()

        self.updateCount += 1

        # 定期硬同步目标网络
        if (self.config.targetUpdateFrequency > 0
                and self.updateCount % self.config.targetUpdateFrequency == 0):
            self._updateTargetNetwork()

        self.lastLoss = loss.item()
        return self.lastLoss

    def stepScheduler(self, metric: float) -> None:
        """用评估指标驱动自适应学习率调度器

        仅对 ReduceLROnPlateau 生效；它根据指标是否还在提升来决定是否降低学习率。
        普通调度器（StepLR 等）仍然在 update() 里按更新次数 step。
        """
        if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(metric)

    def getTrainingStatistics(self) -> dict:
        """获取训练统计信息"""
        return {
            "stepsCompleted": self.stepsCompleted,
            "episodesCompleted": self.episodesCompleted,
            "currentEpsilon": self.getCurrentEpsilon(),
            "updateCount": self.updateCount,
            "lastLoss": self.lastLoss,
            "learningRate": self.optimizer.param_groups[0]["lr"],
        }

    def saveCheckpoint(self, filePath: str) -> None:
        """保存模型检查点"""
        checkpoint = {
            "policyNetworkState": self.policyNetwork.state_dict(),
            "targetNetworkState": self.targetNetwork.state_dict(),
            "optimizerState": self.optimizer.state_dict(),
            "schedulerState": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "stepsCompleted": self.stepsCompleted,
            "episodesCompleted": self.episodesCompleted,
            "updateCount": self.updateCount,
            "lastLoss": self.lastLoss,
            # 保存为普通字典，避免从其他脚本加载时因 __main__ 类路径问题失败
            "config": dict(vars(self.config)) if hasattr(self.config, "__dict__") else self.config,
        }
        torch.save(checkpoint, filePath)

    def loadCheckpoint(self, filePath: str) -> None:
        """加载模型检查点"""
        checkpoint = torch.load(
            filePath, map_location=self.config.device, weights_only=False
        )

        self.policyNetwork.load_state_dict(checkpoint["policyNetworkState"])
        self.targetNetwork.load_state_dict(checkpoint["targetNetworkState"])
        self.optimizer.load_state_dict(checkpoint["optimizerState"])

        if (self.scheduler is not None
                and checkpoint.get("schedulerState") is not None):
            self.scheduler.load_state_dict(checkpoint["schedulerState"])

        self.stepsCompleted = checkpoint.get("stepsCompleted", 0)
        self.episodesCompleted = checkpoint.get("episodesCompleted", 0)
        self.updateCount = checkpoint.get("updateCount", 0)
        self.lastLoss = checkpoint.get("lastLoss", 0.0)

        self.targetNetwork.eval()
