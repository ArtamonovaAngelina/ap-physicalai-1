# Практика №2 — Reinforcement Learning

Обучение манипулятора Panda захвату и перемещению куба в среде PandaPickCube с использованием PPO.

## Результаты экспериментов

| Эксперимент | Среды | Итерации | Mean Reward | Success Rate | Grasp Rate | Время, мин |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 4096 | 1001 | 1541.21 | 100% | 100% | 71.79 |
| Scale | 2048 | 51 | 476.79 | 0% | 0% | 4.00 |
| Box target = 40 | 32 | 10 | 166.51 | 0% | 0% | 1.07 |
| Qpos = 30 | 32 | 10 | 3085.22 | 0% | 0% | 1.74 |

Каждая модель проверена на 10 эпизодах.

## Выводы

- Baseline успешно выполняет задачу во всех эпизодах.
- Scale остановлен досрочно, модель не успела обучиться.
- Увеличение box_target до 40 при коротком обучении не обеспечило успешный захват.
- Увеличение robot_target_qpos до 30 обеспечило высокую награду, но не выполнение задачи.
- Высокий Mean Reward не гарантирует высокий Success Rate.

Из-за ограниченных вычислительных ресурсов эксперименты проведены с разным количеством итераций и сред. Строго сравнить влияние отдельных параметров невозможно.

## Запуск

Обучение:

    python3 train.py --exp_name baseline
    python3 train.py --num_envs 2048 --exp_name scale
    python3 train.py --num_envs 32 --max_iters 10 --box_target 40 --exp_name box_target
    python3 train.py --num_envs 32 --max_iters 10 --robot_target_qpos 30 --exp_name qpos

Инференс:

    python3 inference.py --checkpoint logs/p2_baseline/model_1000.pt --episodes 10 --headless

TensorBoard:

    tensorboard --logdir logs --bind_all

## Видео

[Демонстрация работы Baseline](logs/p2_baseline/demo.mp4)

Конфигурации, чекпоинты, метрики и TensorBoard-логи находятся в папке logs.
