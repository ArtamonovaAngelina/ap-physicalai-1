
"""Обучение PandaPickCube с RSL-RL (PPO)."""

import argparse
import json
import os
import time
import platform

from datetime import datetime
from importlib.metadata import version, PackageNotFoundError

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_num_envs,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import torch

from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner
from config import ENV_NAME, build_runner_cfg


jax.config.update("jax_default_matmul_precision", "highest")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Обучение PandaPickCube (PPO)"
    )

    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--max_iters", type=int, default=1001)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--save_interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)

    # Управление компонентами награды
    parser.add_argument("--box_target", type=float, default=None)
    parser.add_argument("--robot_target_qpos", type=float, default=None)
    parser.add_argument("--gripper_box", type=float, default=None)
    parser.add_argument("--no_floor_collision", type=float, default=None)

    # Дополнительный эксперимент
    parser.add_argument("--learning_rate", type=float, default=None)

    # Совместимость со старыми моделями
    parser.add_argument("--no_obs_normalization", action="store_true")

    return parser.parse_args()


def resolve_log_dir(args):
    if args.exp_name:
        exp_name = args.exp_name

    elif args.resume:
        exp_name = os.path.basename(
            os.path.dirname(os.path.abspath(args.resume))
        )

    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"{ENV_NAME}_{timestamp}"

    log_dir = os.path.join("logs", exp_name)
    os.makedirs(log_dir, exist_ok=True)

    return log_dir


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )


def get_library_versions():
    packages = [
        "torch",
        "jax",
        "jaxlib",
        "mujoco",
        "mujoco-mjx",
        "playground",
        "rsl-rl-lib",
        "numpy",
        "brax",
        "tensordict",
    ]

    versions = {}

    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    return versions


def main():
    args = parse_args()

    device = default_torch_device(args.device)
    num_envs = default_num_envs(args.num_envs)

    device_rank = rslrl_brax_wrapper_jax_device_rank(device)
    log_dir = resolve_log_dir(args)

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Конфигурация среды
    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)

    # Изменяем только явно переданные веса награды
    reward_overrides = {
        "box_target": args.box_target,
        "robot_target_qpos": args.robot_target_qpos,
        "gripper_box": args.gripper_box,
        "no_floor_collision": args.no_floor_collision,
    }

    for name, value in reward_overrides.items():
        if value is not None:
            env_cfg.reward_config.scales[name] = value

    reward_scales = env_cfg.reward_config.scales.to_dict()

    print("=" * 60)
    print("ПАРАМЕТРЫ ЭКСПЕРИМЕНТА")
    print("=" * 60)

    print(f"Среда:              {ENV_NAME}")
    print(f"Устройство:         {device}")
    print(f"Параллельных сред:  {num_envs}")
    print(f"Итерации:           {args.max_iters}")
    print(f"Seed:               {args.seed}")
    print(f"Нормализация:       {not args.no_obs_normalization}")
    print(f"Логи:               {log_dir}")

    print("\nВеса награды:")

    for name, value in reward_scales.items():
        print(f"  {name}: {value}")

    print("=" * 60)

    # Создание среды
    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )

    brax_env.device = torch.device(device)
    brax_env.cfg = {}

    # Конфигурация PPO
    cfg_dict = build_runner_cfg(
        raw_env.observation_size,
        normalize_obs=not args.no_obs_normalization,
    )

    cfg_dict["seed"] = args.seed
    cfg_dict["max_iterations"] = args.max_iters
    cfg_dict["save_interval"] = args.save_interval

    if args.learning_rate is not None:
        cfg_dict["algorithm"]["learning_rate"] = args.learning_rate

    # Сохранение конфигурации PPO
    save_json(
        os.path.join(log_dir, "config.json"),
        cfg_dict,
    )

    # Сохранение полной конфигурации среды
    save_json(
        os.path.join(log_dir, "env_config.json"),
        env_cfg.to_dict(),
    )

    # Информация об эксперименте
    experiment_info = {
        "experiment_name": os.path.basename(log_dir),
        "environment": ENV_NAME,
        "device": device,
        "num_envs": num_envs,
        "max_iters": args.max_iters,
        "seed": args.seed,
        "save_interval": args.save_interval,
        "normalize_obs": not args.no_obs_normalization,
        "reward_scales": reward_scales,
        "learning_rate": cfg_dict["algorithm"]["learning_rate"],
        "num_steps_per_env": cfg_dict["num_steps_per_env"],
        "episode_length": env_cfg.episode_length,
        "resume": args.resume,
        "python_version": platform.python_version(),
        "library_versions": get_library_versions(),
        "start_time": datetime.now().isoformat(),
        "status": "initializing",
    }

    info_path = os.path.join(log_dir, "experiment_info.json")
    save_json(info_path, experiment_info)

    # Создание PPO Runner
    runner = OnPolicyRunner(
        brax_env,
        cfg_dict,
        log_dir,
        device=device,
    )

    if args.resume:
        print(f"Загрузка чекпоинта: {args.resume}")
        runner.load(args.resume, map_location=device)

    print("\n" + "=" * 60)
    print("НАЧИНАЮ ОБУЧЕНИЕ")
    print("=" * 60 + "\n")

    experiment_info["status"] = "running"
    save_json(info_path, experiment_info)

    t_start = time.time()

    try:
        runner.learn(
            num_learning_iterations=args.max_iters,
            init_at_random_ep_len=False,
        )

        experiment_info["status"] = "completed"

    except KeyboardInterrupt:
        experiment_info["status"] = "interrupted"
        print("\nОбучение остановлено пользователем.")
        raise

    except Exception as error:
        experiment_info["status"] = "failed"
        experiment_info["error"] = str(error)
        raise

    finally:
        elapsed = time.time() - t_start

        experiment_info["training_time_seconds"] = elapsed
        experiment_info["training_time_minutes"] = elapsed / 60
        experiment_info["end_time"] = datetime.now().isoformat()

        save_json(info_path, experiment_info)

        print("\n" + "=" * 60)
        print(f"Статус: {experiment_info['status']}")
        print(f"Время обучения: {elapsed:.0f} с")
        print(f"Время обучения: {elapsed / 60:.2f} мин")
        print(f"Результаты: {log_dir}")
        print("=" * 60)


if __name__ == "__main__":
    main()
