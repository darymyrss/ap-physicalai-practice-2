# Практика 2. Настройка обучения PandaPickCube

Яндекс Практикум, программа «Физический ИИ», спринт «Архитектура решений», тема «Практика 2».
Проект — клон Practice_1 (`ap-physicalai-1`, последний коммит авторов курса `70ea0fe0`): робот Franka Emika Panda учится задаче PandaPickCube (MuJoCo Playground) алгоритмом PPO из RSL-RL.

> ⏳ Эксперименты уроков 3–7 сейчас идут (GPU-контейнер, RTX 3050 Laptop 4 ГБ). Таблицы результатов будут заполнены после завершения всех пяти обучений.

## Структура

| Путь | Что это |
|---|---|
| `train.py` | Обучение (RSL-RL PPO). Добавлена только защита от NaN-награды для RSL-RL 6.x — одинаково для всех запусков |
| `inference.py` | Инференс: SR на 10 эпизодах (`--episodes 10`), запись видео (`--record`) |
| `config.py`, `device_utils.py` | Конфиг RSL-RL и выбор устройства (без изменений) |
| `experiments/run_all.sh` | Очередь экспериментов: правка одной строки в `train.py` → обучение → инференс на 10 эпизодах с видео |
| `experiments/hypothesis_lesson7.md` | Гипотеза самостоятельного эксперимента (урок 7), записана до запуска |
| `experiments/check_env.py` | Проверка окружения в контейнере |
| `environment/`, `scripts/` | Docker-окружение курса (без изменений) |

## Окружение

GPU-образ `mujoco-vnc` по `environment/Dockerfile`, Docker Desktop (WSL 2), Windows 11, NVIDIA GeForce RTX 3050 Laptop GPU (4 ГБ).
Версии в контейнере: PyTorch 2.14.1 (cu130), JAX 0.6.2 (CUDA), MuJoCo 3.5.0, MuJoCo Playground 0.1.0, RSL-RL 6.0.0.

```bash
docker build -t mujoco-vnc -f environment/Dockerfile .
docker run -d --name mujoco-sim --ipc=host -p 5900:5900 -p 6080:6080 --gpus all \
    -e NVIDIA_DRIVER_CAPABILITIES=all -v <путь к репозиторию>:/workspace mujoco-vnc
docker exec -w /workspace mujoco-sim bash experiments/run_all.sh
```

---

## Урок 1. Зачем инженеру Physical AI настраивать обучение

**Три группы параметров обучения:**

| Группа | Что определяет | Компонент RL-цикла | Примеры (по умолчанию) |
|---|---|---|---|
| Гиперпараметры алгоритма | Как PPO обновляет веса политики | Алгоритм обучения | `learning_rate` = 1e-3, `max_iters` = 1001, `num_learning_epochs` = 4, `clip_param` = 0.2 |
| Параметры среды | Сколько данных за итерацию | Среда | `num_envs` = 4096 (GPU), `num_steps_per_env` = 40, `episode_length` = 150 |
| Параметры задачи / награды | Какой сигнал получает алгоритм | Среда / задача | `gripper_box` = 4.0, `box_target` = 8.0, `no_floor_collision` = 0.25, `robot_target_qpos` = 0.3 |

**Почему поведение задаётся конфигурацией, а не правилами в коде.** В data-centric архитектуре нет правил «если куб рядом — сжать гриппер»: действие выдаёт нейросеть, а её поведение определяется весами, которые получаются в обучении по конфигурации: `конфигурация → обучение → веса → поведение`.

**Метод обучения — reinforcement learning (PPO из RSL-RL).** Признаки в проекте: `from rsl_rl.runners import OnPolicyRunner`; в PPO-конфиге `class_name = "PPO"`, `clip_param`, `gamma`, `lam`, `entropy_coef`; сети `actor` и `critic` в `config.py`; данные идут из параллельных сред (`RSLRLBraxWrapper(num_actors=num_envs)`), датасета демонстраций нет; награда считается в `pick.py` (`_get_reward`).

**Data pipeline.** Изменение конфигурации и перезапуск `train.py` — настройка этапа «Обучение модели». В чистом RL сбор данных встроен в этот этап; результат проверяется на этапе «Обновление поведения» через `inference.py`.

## Урок 2. Параметры обучения и файлы конфигурации

| Параметр | Файл / способ доступа | Имя ключа / флага | Значение по умолчанию |
|---|---|---|---|
| `num_envs` | `train.py`, argparse; значение выбирает `default_num_envs()` в `device_utils.py` | `--num_envs` | 4096 на CUDA, 64 на CPU/MPS |
| `learning_rate` | PPO-конфиг playground `manipulation_params.rsl_rl_config("PandaPickCube")`; в `train.py` — `cfg_dict` | `cfg_dict["algorithm"]["learning_rate"]` | 1e-3 (`schedule = "adaptive"`) |
| `max_iters` | `train.py`, argparse | `--max_iters` | 1001 |
| `gripper_box` | конфиг среды playground, `pick.py`, `default_config()`; в `train.py` — `env_cfg` | `env_cfg.reward_config.scales.gripper_box` | 4.0 |

| Параметр | Компонент RL-цикла |
|---|---|
| `num_envs` | Среда: сколько копий среды собирают опыт за итерацию |
| `learning_rate`, `max_iters` | Алгоритм обучения: как и сколько раз PPO обновляет политику |
| `gripper_box` (и другие веса `reward_config.scales`) | Среда / задача: какой сигнал награды возвращает среда |

**Передача `num_envs` и `max_iters`** — флагами CLI: `python3 train.py --num_envs 2048 --max_iters 500 --exp_name <имя>`.

**Переопределение веса награды** — в `train.py` присваиванием до `registry.load(...)`:

```python
env_cfg = registry.get_default_config(ENV_NAME)
env_cfg.reward_config.scales.gripper_box = 8.0
raw_env = registry.load(ENV_NAME, config=env_cfg)
```

## Уроки 3–7. Эксперименты

| Урок | Эксперимент | Изменения в коде | Команда запуска |
|---|---|---|---|
| 3 | baseline | — | `python3 train.py --exp_name baseline` |
| 4 | max_iters_500 | — | `python3 train.py --max_iters 500 --exp_name max_iters_500` |
| 5 (A) | box_target_strong | `env_cfg.reward_config.scales.box_target = 40.0` | `python3 train.py --exp_name box_target_strong` |
| 5 (B) | qpos_strong | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `python3 train.py --exp_name qpos_strong` |
| 7 | gripper_box_0 | `env_cfg.reward_config.scales.gripper_box = 0.0` | `python3 train.py --exp_name gripper_box_0` |

SR для каждого запуска: `python3 inference.py --checkpoint logs/<exp_name>/model_<последний>.pt --episodes 10` — доля эпизодов, где куб в конце эпизода ближе 0,05 м к цели.

Результаты (mean_reward, SR, время, поведение, кривые обучения, сводная таблица урока 6 и вывод урока 7) — появятся после завершения обучений.
