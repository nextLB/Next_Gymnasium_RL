"""
    AtariEnvironment 通用环境类 —— 全游戏遍历测试

    遍历当前 ale-py 注册的所有 ALE 游戏，逐个创建环境、执行随机动作并实时可视化，
    用于检查环境创建、step、显示等环节是否会出现异常。
"""

import traceback

import cv2
import gymnasium as gym

from atari import AtariEnvironment


OBS_TYPE = "rgb"
SEED = 42
MAX_STEPS_PER_GAME = 300   # 每个游戏最多执行多少步；设为 None 表示一直跑到回合结束
DELAY_MS = 20              # 每帧停留时间（毫秒），越小播放越快


def runSingleGame(envId: str) -> tuple[bool, str | None]:
    """对单个游戏执行一次随机动作可视化测试

    返回:
        (用户是否请求退出, 错误信息或 None)
    """
    env = None
    windowName = f"Atari - {envId.split('/')[-1]}"

    try:
        env = AtariEnvironment(envId, OBS_TYPE)
        print(
            f"  actions={env.numActions} | obs={env.observationSpace} | "
            f"meanings={env.actionMeanings}"
        )

        state, info = env.reset(seed=SEED)
        step = 0
        totalReward = 0.0

        while True:
            action = env.actionSpace.sample()
            nextState, reward, terminated, truncated, info = env.step(action)

            step += 1
            totalReward += reward

            # 实时可视化；按 q / Esc 返回 False
            if not env.visualization(nextState, windowName=windowName, delayMs=DELAY_MS):
                print("  -> 用户按 q/Esc，请求退出")
                return True, None

            if terminated or truncated:
                print(
                    f"  -> 回合结束: terminated={terminated}, truncated={truncated}, "
                    f"步数={step}, 总奖励={totalReward:.1f}"
                )
                return False, None

            if MAX_STEPS_PER_GAME is not None and step >= MAX_STEPS_PER_GAME:
                print(
                    f"  -> 达到步数上限 {MAX_STEPS_PER_GAME}, "
                    f"总奖励={totalReward:.1f}"
                )
                return False, None

    except Exception:
        return False, traceback.format_exc()

    finally:
        if env is not None:
            try:
                env.env.close()
            except Exception:
                pass
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def main():
    # 导入 atari 模块时已经执行过 gym.register_envs(ale_py)
    envIds = sorted(
        envId for envId in gym.registry.keys() if envId.startswith("ALE/")
    )

    maxStepsText = "不限" if MAX_STEPS_PER_GAME is None else str(MAX_STEPS_PER_GAME)

    print(f"共发现 {len(envIds)} 个 ALE 环境，开始逐个测试")
    print(
        f"obsType={OBS_TYPE}, 每个游戏最多 {maxStepsText} 步, "
        f"播放延迟 {DELAY_MS}ms, 按 q/Esc 可整体退出\n"
    )

    successCount = 0
    failures = []
    aborted = False

    for index, envId in enumerate(envIds, start=1):
        print(f"[{index:3d}/{len(envIds)}] {envId}")
        aborted, error = runSingleGame(envId)

        if aborted:
            print("用户请求退出，停止遍历")
            break

        if error is None:
            successCount += 1
        else:
            failures.append((envId, error))
            print("  -> 出错:")
            print(error)

        print()

    print("=" * 64)
    print(
        f"遍历完成: 共 {len(envIds)} 个游戏, 成功 {successCount} 个, "
        f"失败 {len(failures)} 个"
        + ("（用户提前退出）" if aborted else "")
    )

    if failures:
        print("\n失败列表:")
        for envId, error in failures:
            lastLine = error.strip().splitlines()[-1] if error.strip() else "未知错误"
            print(f"  - {envId}: {lastLine}")

    print("=" * 64)


if __name__ == "__main__":
    main()
