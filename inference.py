
"""Инференс обученной политики PandaPickCube."""

import argparse
import json
import os
import time

from pathlib import Path
from contextlib import nullcontext

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import mujoco
import numpy as np
import torch

from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner
from config import ENV_NAME, build_runner_cfg


jax.config.update("jax_default_matmul_precision", "highest")

GRASP_Z_THRESHOLD = 0.2
SUCCESS_THRESHOLD = 0.05


def parse_args():
    parser = argparse.ArgumentParser(
        description="Инференс обученной политики PandaPickCube"
    )

    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    # Режимы инференса
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true")
    mode.add_argument("--record", type=str, default=None)

    # Сохранение результатов
    parser.add_argument("--output", type=str, default=None)

    # Дополнительные параметры
    parser.add_argument("--cube_x", type=float, default=None)
    parser.add_argument("--cube_y", type=float, default=None)
    parser.add_argument("--obs_noise", type=float, default=0.0)

    # Оценка всех моделей с исходной функцией награды
    parser.add_argument("--baseline_reward", action="store_true")

    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes должно быть больше нуля")

    return args


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def detect_normalization(checkpoint_path):
    """Определяет наличие нормализации по весам модели."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    actor_keys = checkpoint["actor_state_dict"].keys()
    critic_keys = checkpoint["critic_state_dict"].keys()

    actor_norm = any(
        key.startswith("obs_normalizer.")
        for key in actor_keys
    )

    critic_norm = any(
        key.startswith("obs_normalizer.")
        for key in critic_keys
    )

    return actor_norm, critic_norm


def load_env_config(args):
    """Восстанавливает конфигурацию среды эксперимента."""

    env_cfg = registry.get_default_config(ENV_NAME)

    checkpoint_dir = Path(args.checkpoint).resolve().parent
    config_path = checkpoint_dir / "env_config.json"

    baseline_scales = env_cfg.reward_config.scales.to_dict()

    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            saved_cfg = json.load(f)

        with env_cfg.unlocked():
            env_cfg.update(saved_cfg)

        print(f"Конфигурация среды: {config_path}")

    else:
        print(
            "env_config.json отсутствует. "
            "Используется стандартная конфигурация среды."
        )

    if args.baseline_reward:
        for name, value in baseline_scales.items():
            env_cfg.reward_config.scales[name] = value

        print("Оценка с исходными весами награды.")

    # Адаптация GPU-конфигурации для локального CPU
    apply_mjx_overrides_to_playground_cfg(env_cfg)

    return env_cfg


def build_runner(checkpoint_path, device, env_cfg):
    """Создаёт Runner с архитектурой сохранённой модели."""

    actor_norm, critic_norm = detect_normalization(
        checkpoint_path
    )

    print(f"Нормализация Actor:  {actor_norm}")
    print(f"Нормализация Critic: {critic_norm}")

    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    raw_env = registry.load(
        ENV_NAME,
        config=env_cfg,
    )

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=1,
        seed=1,
        episode_length=env_cfg.episode_length,
        action_repeat=env_cfg.action_repeat,
        device_rank=device_rank,
    )

    brax_env.device = torch.device(device)
    brax_env.cfg = {}

    cfg_dict = build_runner_cfg(
        raw_env.observation_size,
        normalize_obs=actor_norm,
    )

    cfg_dict["actor"]["obs_normalization"] = actor_norm
    cfg_dict["critic"]["obs_normalization"] = critic_norm

    runner = OnPolicyRunner(
        brax_env,
        cfg_dict,
        None,
        device=device,
    )

    runner.load(
        checkpoint_path,
        map_location=device,
    )

    return runner, actor_norm, critic_norm


def _cube_z(state):
    return float(state.data.qpos[..., 11])


def _box_pos(state):
    return np.asarray(
        state.data.qpos[..., 9:12]
    ).reshape(3)


def _target_pos(state):
    return np.asarray(
        state.info["target_pos"]
    ).flatten()


def _pos_err(state):
    return float(
        np.linalg.norm(
            _target_pos(state) - _box_pos(state)
        )
    )


def _override_cube_pos(state, cube_x, cube_y):
    qpos = state.data.qpos

    if cube_x is not None:
        qpos = qpos.at[..., 9].set(cube_x)

    if cube_y is not None:
        qpos = qpos.at[..., 10].set(cube_y)

    data = state.data.replace(qpos=qpos)

    return state.replace(data=data)


def get_action(state, policy, device, obs_noise):
    obs = state.obs

    if isinstance(obs, dict):
        obs = obs["state"]

    obs_torch = wrapper_torch._jax_to_torch(obs)
    obs_torch = obs_torch.to(device)

    if obs_noise > 0:
        obs_torch = (
            obs_torch
            + torch.randn_like(obs_torch) * obs_noise
        )

    with torch.no_grad():
        action = policy({"state": obs_torch})
        action = torch.clip(action, -1.0, 1.0)

    if not torch.isfinite(action).all().item():
        raise RuntimeError(
            "Политика вернула NaN или Inf в действиях"
        )

    return wrapper_torch._torch_to_jax(
        action.flatten()
    )


def rollout_single_episode(
    env,
    policy,
    args,
    env_cfg,
    device,
    ep,
    jit_reset,
    jit_step,
    viewer=None,
    mj_data=None,
):
    """Выполняет один эпизод и рассчитывает метрики."""

    rng = jax.random.PRNGKey(args.seed + ep)
    state = jit_reset(rng)

    if args.cube_x is not None or args.cube_y is not None:
        state = _override_cube_pos(
            state,
            args.cube_x,
            args.cube_y,
        )

    trajectory = [state] if args.record else []

    total_reward = 0.0
    initial_cube_z = _cube_z(state)
    max_cube_z = initial_cube_z
    initial_pos_err = _pos_err(state)
    final_pos_err = initial_pos_err
    min_pos_err = initial_pos_err

    steps = 0

    for step in range(env_cfg.episode_length):

        if viewer is not None and not viewer.is_running():
            return None, []

        action = get_action(
            state,
            policy,
            device,
            args.obs_noise,
        )

        state = jit_step(state, action)

        if args.record:
            trajectory.append(state)

        reward = float(state.reward)
        cube_z = _cube_z(state)
        final_pos_err = _pos_err(state)

        if not np.isfinite(
            [reward, cube_z, final_pos_err]
        ).all():
            raise RuntimeError(
                f"NaN или Inf в состоянии среды: шаг {step}"
            )

        total_reward += reward
        max_cube_z = max(max_cube_z, cube_z)
        min_pos_err = min(min_pos_err, final_pos_err)

        steps = step + 1

        if viewer is not None:
            mj_data.qpos[:] = np.asarray(
                state.data.qpos
            ).flatten()

            mj_data.qvel[:] = np.asarray(
                state.data.qvel
            ).flatten()

            mujoco.mj_forward(
                env.mj_model,
                mj_data,
            )

            viewer.sync()
            time.sleep(env.dt)

        if bool(state.done):
            break

    grasped = max_cube_z > GRASP_Z_THRESHOLD
    success = final_pos_err < SUCCESS_THRESHOLD

    result = {
        "episode": ep + 1,
        "seed": args.seed + ep,
        "reward": total_reward,
        "steps": steps,
        "grasped": bool(grasped),
        "success": bool(success),
        "initial_cube_z": initial_cube_z,
        "max_cube_z": max_cube_z,
        "lift_height": max_cube_z - initial_cube_z,
        "initial_pos_err": initial_pos_err,
        "final_pos_err": final_pos_err,
        "min_pos_err": min_pos_err,
    }

    return result, trajectory


def print_episode(result, total_episodes):
    grasp_mark = "✔" if result["grasped"] else "✘"
    success_mark = "✔" if result["success"] else "✘"

    print(
        f"Эпизод {result['episode']}/{total_episodes}: "
        f"reward = {result['reward']:.2f}, "
        f"захват: {grasp_mark}, "
        f"успех: {success_mark}"
    )

    print(
        f"  Расстояние: "
        f"{result['initial_pos_err']:.3f} -> "
        f"{result['final_pos_err']:.3f} м"
    )

    print(
        f"  Максимальная высота куба: "
        f"{result['max_cube_z']:.4f} м, "
        f"подъём: {result['lift_height']:.4f} м"
    )


def summarize(results):
    n = len(results)

    grasps = sum(r["grasped"] for r in results)
    successes = sum(r["success"] for r in results)

    return {
        "episodes": n,
        "mean_reward": float(
            np.mean([r["reward"] for r in results])
        ),
        "std_reward": float(
            np.std([r["reward"] for r in results])
        ),
        "grasp_count": int(grasps),
        "grasp_rate": grasps / n,
        "grasp_rate_percent": 100 * grasps / n,
        "success_count": int(successes),
        "success_rate": successes / n,
        "success_rate_percent": 100 * successes / n,
        "mean_final_pos_err": float(
            np.mean([r["final_pos_err"] for r in results])
        ),
        "mean_max_cube_z": float(
            np.mean([r["max_cube_z"] for r in results])
        ),
        "mean_lift_height": float(
            np.mean([r["lift_height"] for r in results])
        ),
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = default_torch_device(args.device)

    print("=" * 60)
    print("ИНФЕРЕНС PANDA PICK CUBE")
    print("=" * 60)

    print(f"Чекпоинт: {args.checkpoint}")
    print(f"Устройство: {device}")
    print(f"Эпизодов: {args.episodes}")
    print(f"Seed: {args.seed}")

    env_cfg = load_env_config(args)

    runner, actor_norm, critic_norm = build_runner(
        args.checkpoint,
        device,
        env_cfg,
    )

    policy = runner.get_inference_policy(
        device=device
    )

    env = registry.load(
        ENV_NAME,
        config=env_cfg,
    )

    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)

    results = []
    all_frames = []

    render_every = 2
    fps = 1.0 / env.dt / render_every

    mj_data = None

    if args.record:
        mode = "record"
        viewer_context = nullcontext(None)

    elif args.headless:
        mode = "headless"
        viewer_context = nullcontext(None)

    else:
        import mujoco.viewer as mj_viewer

        mode = "interactive"

        mj_data = mujoco.MjData(env.mj_model)

        viewer_context = mj_viewer.launch_passive(
            env.mj_model,
            mj_data,
        )

        print("VNC: http://localhost:6080/vnc.html")

    print(f"Режим: {mode}")
    print("=" * 60)

    t_start = time.time()

    with viewer_context as viewer:
        for ep in range(args.episodes):

            result, trajectory = rollout_single_episode(
                env=env,
                policy=policy,
                args=args,
                env_cfg=env_cfg,
                device=device,
                ep=ep,
                jit_reset=jit_reset,
                jit_step=jit_step,
                viewer=viewer,
                mj_data=mj_data,
            )

            if result is None:
                print("Viewer закрыт.")
                break

            results.append(result)
            print_episode(result, args.episodes)

            if args.record:
                frames = env.render(
                    trajectory[::render_every],
                    height=480,
                    width=640,
                )

                all_frames.extend(frames)

    elapsed = time.time() - t_start

    if not results:
        print("Нет завершённых эпизодов.")
        return

    summary = summarize(results)

    print("\n" + "=" * 60)
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    print("=" * 60)

    print(
        f"Mean Reward: "
        f"{summary['mean_reward']:.2f}"
    )

    print(
        f"Grasp Rate: "
        f"{summary['grasp_count']}/{summary['episodes']} "
        f"({summary['grasp_rate_percent']:.1f}%)"
    )

    print(
        f"Success Rate: "
        f"{summary['success_count']}/{summary['episodes']} "
        f"({summary['success_rate_percent']:.1f}%)"
    )

    print(
        f"Среднее расстояние до цели: "
        f"{summary['mean_final_pos_err']:.4f} м"
    )

    print(
        f"Средняя максимальная высота куба: "
        f"{summary['mean_max_cube_z']:.4f} м"
    )

    print(
        f"Средняя высота подъёма: "
        f"{summary['mean_lift_height']:.4f} м"
    )

    print(f"Время инференса: {elapsed:.2f} с")

    checkpoint = Path(args.checkpoint)

    suffix = "_baseline_reward" if args.baseline_reward else ""

    output_path = args.output or str(
        checkpoint.parent
        / f"inference_{checkpoint.stem}{suffix}.json"
    )

    report = {
        "checkpoint": str(checkpoint),
        "environment": ENV_NAME,
        "device": device,
        "mode": mode,
        "seed": args.seed,
        "requested_episodes": args.episodes,
        "actor_normalization": actor_norm,
        "critic_normalization": critic_norm,
        "baseline_reward": args.baseline_reward,
        "reward_scales": (
            env_cfg.reward_config.scales.to_dict()
        ),
        "grasp_z_threshold": GRASP_Z_THRESHOLD,
        "success_threshold": SUCCESS_THRESHOLD,
        "cube_x": args.cube_x,
        "cube_y": args.cube_y,
        "obs_noise": args.obs_noise,
        "inference_time_seconds": elapsed,
        "summary": summary,
        "episodes": results,
    }

    save_json(output_path, report)

    print(f"Метрики сохранены: {output_path}")

    if args.record and all_frames:
        import imageio.v3 as iio

        os.makedirs(
            os.path.dirname(args.record) or ".",
            exist_ok=True,
        )

        iio.imwrite(
            args.record,
            np.stack(all_frames),
            fps=fps,
        )

        print(f"Видео сохранено: {args.record}")

    print("=" * 60)


if __name__ == "__main__":
    main()
