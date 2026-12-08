"""Графики обучения (замена скриншотов TensorBoard) для экспериментов уроков 3–7.

Запуск в контейнере из корня репозитория:
    python3 experiments/plot_curves.py
Читает logs/<эксперимент>/events.out.tfevents.*, сохраняет PNG в results/plots/
и итоговые значения в results/curves_final.csv.
"""
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

EXPERIMENTS = ["baseline", "max_iters_500", "box_target_strong", "qpos_strong", "gripper_box_0"]
TAGS = {
    "Training/mean_reward": "mean_reward",
    "Training/mean_episode_length": "mean_episode_length",
    "Loss/value": "value_loss",
    "Loss/surrogate": "surrogate_loss",
    "Loss/entropy": "entropy",
    "Model/mean_policy_std": "policy_std",
    "Episode/gripper_box": "ep_gripper_box",
    "Episode/box_target": "ep_box_target",
    "Episode/robot_target_qpos": "ep_robot_target_qpos",
    "Episode/no_floor_collision": "ep_no_floor_collision",
}
OUT = "results/plots"


def load(exp):
    files = sorted(glob.glob(f"logs/{exp}/events.out.tfevents.*"))
    acc = EventAccumulator(files[-1], size_guidance={"scalars": 0})
    acc.Reload()
    data = {}
    for tag in acc.Tags()["scalars"]:
        ev = acc.Scalars(tag)
        data[tag] = ([e.step for e in ev], [e.value for e in ev])
    return data


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = {e: load(e) for e in EXPERIMENTS if glob.glob(f"logs/{e}/events.out.tfevents.*")}
    print("Доступные теги:", sorted(next(iter(runs.values())).keys()))

    rows = []
    for exp, data in runs.items():
        row = {"experiment": exp}
        for tag, name in TAGS.items():
            if tag in data:
                row[name] = round(data[tag][1][-1], 4)
        rows.append(row)
        # Отдельный график каждого эксперимента: награда + длина эпизода + value loss
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, tag in zip(axes, ["Training/mean_reward", "Episode/gripper_box", "Episode/box_target"]):
            if tag in data:
                ax.plot(*data[tag])
            ax.set_title(f"{exp}: {tag}")
            ax.set_xlabel("iteration")
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"{OUT}/{exp}.png", dpi=110)
        plt.close(fig)

    # Сравнение всех экспериментов
    for tag in ["Training/mean_reward", "Episode/gripper_box", "Episode/box_target", "Episode/robot_target_qpos", "Loss/value", "Model/mean_policy_std"]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for exp, data in runs.items():
            if tag in data:
                ax.plot(*data[tag], label=exp)
        ax.set_title(f"Сравнение экспериментов: {tag}")
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
        ax.legend()
        if tag == "Training/mean_reward":
            ax.set_yscale("log")
        fig.tight_layout()
        fig.savefig(f"{OUT}/compare_{tag.split('/')[-1]}.png", dpi=110)
        plt.close(fig)

    keys = ["experiment"] + list(TAGS.values())
    with open("results/curves_final.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
