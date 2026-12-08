"""Проверка окружения контейнера: версии пакетов и доступность GPU."""
import importlib.metadata as m

import jax
import mujoco
import torch

print("torch", torch.__version__, "cuda:", torch.cuda.is_available())
print("jax", jax.__version__, jax.devices())
print("mujoco", mujoco.__version__)
print("rsl-rl-lib", m.version("rsl-rl-lib"))
print("playground", m.version("playground"))
