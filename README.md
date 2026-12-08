# Практика 2. Настройка обучения PandaPickCube

Яндекс Практикум, программа «Физический ИИ», спринт «Архитектура решений», тема «Практика 2».
Проект — клон Practice_1 (`ap-physicalai-1`, последний коммит авторов курса `70ea0fe0`): робот Franka Emika Panda учится задаче PandaPickCube (MuJoCo Playground) алгоритмом PPO из RSL-RL.

Все пять обучений уроков 3–7 проведены полностью (4096 сред, GPU), для каждого посчитан SR на 10 эпизодах и записано видео. Сводка — в разделе [Урок 6](#урок-6-сводная-таблица-и-выводы), вывод по гипотезе — в разделе [Урок 7](#урок-7-самостоятельный-эксперимент-gripper_box--0).

| Эксперимент | Что изменено | mean_reward | SR | Время |
|---|---|---|---|---|
| baseline | — | 1382.6 | **10/10** | 104.4 мин |
| max_iters_500 | `--max_iters 500` | 1267.5 | **7/10** | 52.0 мин |
| box_target_strong | `box_target` 8 → 40 | 1034.8 | **0/10** | 105.4 мин |
| qpos_strong | `robot_target_qpos` 0.3 → 30 | 4537.3 | **0/10** | 84.3 мин |
| gripper_box_0 | `gripper_box` 4 → 0 | 82.2 | **0/10** | 84.4 мин |

## Структура

| Путь | Что это |
|---|---|
| `train.py` | Обучение (RSL-RL PPO). Добавлена только защита от NaN-награды для RSL-RL 6.x — одинаково для всех запусков |
| `inference.py` | Инференс: SR на 10 эпизодах (`--episodes 10`), запись видео (`--record`) |
| `config.py`, `device_utils.py` | Конфиг RSL-RL и выбор устройства (без изменений) |
| `experiments/run_all.sh` | Очередь экспериментов: правка одной строки в `train.py` → обучение → инференс на 10 эпизодах с видео |
| `experiments/hypothesis_lesson7.md` | Гипотеза самостоятельного эксперимента (урок 7), записана до запуска |
| `experiments/check_env.py` | Проверка окружения в контейнере |
| `experiments/plot_curves.py` | Графики обучения из tfevents (то же, что вкладка Scalars в TensorBoard) |
| `results/<эксперимент>/` | Артефакты каждого запуска: `config.json`, `train_used.py` (train.py с правкой этого запуска), `train_stdout.log`, `inference.log` (10 эпизодов), `video.mp4`, финальный чекпоинт `model_*.pt`, `events.out.tfevents.*` |
| `results/plots/` | Кривые обучения: по каждому эксперименту и сравнительные `compare_*.png` |
| `results/frames/` | Кадры первого эпизода инференса (5 моментов за 3 с) |
| `results/curves_final.csv` | Финальные значения метрик TensorBoard по всем экспериментам |
| `results/run_all.log`, `results/gpu_temp.csv` | Общий лог очереди и журнал температуры GPU (макс. 87 °C, без пауз) |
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

Все запуски: 4096 параллельных сред, `seed = 1`, GPU NVIDIA RTX 3050 Laptop (4 ГБ). `mean_reward` — значение `Training/mean_reward` на последней итерации (оно же `Mean reward` в последнем блоке `train_stdout.log`). «Награда на инференсе» — средняя награда 10 эпизодов из `inference.py`, который всегда считает её **с весами по умолчанию**, поэтому её можно сравнивать между экспериментами с разной функцией награды.

### Урок 3. Baseline

| Метрика | Значение |
|---|---|
| mean_reward (итерация 1000) | 1382.6 (максимум 1441.1 на итерации 992) |
| SR | **10/10**, захватов 10/10, среднее расстояние куб–цель 0.009 м |
| Награда на инференсе | 1527.4 |
| Время обучения | 6265 с (104.4 мин) |
| Длина эпизода | 150 (все эпизоды доходят до конца, без досрочных завершений) |

**Кривая** ([results/plots/baseline.png](results/plots/baseline.png)): быстрый рост до ~500 за первые 100 итераций, плато ~700 до итерации 250, затем второй скачок до ~1250 к итерации 400 — в этот момент агент начинает не только подходить к кубу, но и поднимать его к цели (растёт `Episode/box_target`). После итерации 600 кривая выходит на плато ~1380.

**Поведение** ([results/frames/baseline.jpg](results/frames/baseline.jpg), [видео](results/baseline/video.mp4)): рука опускается к кубу, захватывает его и переносит в красную целевую точку над столом, затем удерживает там до конца эпизода.

![baseline](results/frames/baseline.jpg)

### Урок 4. Изменение масштаба обучения: max_iters 1001 → 500

| Метрика | baseline | max_iters_500 | Δ |
|---|---|---|---|
| mean_reward | 1382.6 | 1267.5 | −115.1 (−8.3 %) |
| SR | 10/10 | 7/10 | −3 |
| Награда на инференсе | 1527.4 | 1220.8 | −306.6 |
| Время обучения | 104.4 мин | 52.0 мин | −52.4 мин (в 2 раза быстрее) |

**Поведение:** куб захватывается во всех 10 эпизодах, но точность хуже: в 3 эпизодах куб остановился в 0.05–0.12 м от цели (успех не засчитан), в успешных — 0.011–0.027 м против 0.004–0.015 м у baseline.

**Вывод.** Обучение остановлено на середине второго подъёма кривой (у baseline кривая вышла на плато только после ~600 итераций), поэтому политика уже умеет захватывать куб, но ещё не доучилась точному переносу. mean_reward и SR изменились в одну сторону — метрики согласованы. Двукратная экономия времени стоила 3 из 10 успешных эпизодов.

![max_iters_500](results/frames/max_iters_500.jpg)

### Урок 5. Изменение весов награды

| Метрика | baseline | A: box_target_strong (`box_target` 8 → 40) | B: qpos_strong (`robot_target_qpos` 0.3 → 30) |
|---|---|---|---|
| mean_reward | 1382.6 | 1034.8 (−25.2 %) | **4537.3 (+228 %)** |
| SR | 10/10 | **0/10** (захватов 0/10) | **0/10** (захватов 0/10) |
| Награда на инференсе (веса по умолчанию) | 1527.4 | 690.0 | 106.9 |
| Расстояние куб–цель в конце | 0.004–0.015 м | 0.23–0.44 м | 0.23–0.44 м (куб не сдвинут) |
| Время обучения | 104.4 мин | 105.4 мин | 84.3 мин |
| Финальные компоненты (`Episode/…`): gripper_box / box_target / robot_target_qpos | 0.90 / 0.74 / 0.37 | 0.91 / 0.08 / 0.30 | 0.04 / 0.00 / **1.00** |

**A. box_target_strong** — увеличен вес основной компоненты.
Поведение ([кадры](results/frames/box_target_strong.jpg), [видео](results/box_target_strong/video.mp4)): рука быстро опускается к кубу и упирается в него гриппером у самого стола, но не сжимает и не поднимает его — так и стоит до конца эпизода. По `Episode/gripper_box` = 0.91 агент находится рядом с кубом, а `Episode/box_target` упал с 0.74 до 0.08. Кривая mean_reward растёт вместе с baseline до итерации ~250, но второго скачка (подъём к цели) не происходит — плато ~1000. Стандартное отклонение политики к концу 13.7 против 4.8 у baseline: политика осталась очень шумной. Вероятное объяснение: при ×5 весе награда за редкие удачные касания очень резко отличается от остальных эпизодов, оценки преимущества становятся шумными, и агент закрепился в безопасной стратегии «держаться у куба», не освоив захват. Метрики согласованы: обе ниже baseline, но mean_reward снизился умеренно, а SR — до нуля.

![box_target_strong](results/frames/box_target_strong.jpg)

**B. qpos_strong** — увеличен вес вспомогательной компоненты.
Поведение ([кадры](results/frames/qpos_strong.jpg), [видео](results/qpos_strong/video.mp4)): рука почти не двигается из стартовой позы, гриппер к кубу не тянется, куб остаётся на месте. Кривая mean_reward уже к итерации 100 поднялась до ~4300 и выходит на плато ~4540: при весе 30 удержание стартовой позы (`Episode/robot_target_qpos` = 1.00) даёт за эпизод ~30 × 150 ≈ 4500, что в 3 раза больше, чем вся награда baseline за успешный перенос. **Метрики противоречат друг другу**: mean_reward рекордный, SR = 0. Это reward hacking — агент оптимизирует то, за что платят, а не задачу.

![qpos_strong](results/frames/qpos_strong.jpg)

## Урок 6. Сводная таблица и выводы

| Эксперимент | Тип изменения | mean_reward | Δ mean_reward | SR | Δ SR | Награда на инференсе | Время | Согласованность метрик |
|---|---|---|---|---|---|---|---|---|
| baseline | — | 1382.6 | — | 10/10 | — | 1527.4 | 104.4 мин | — |
| max_iters_500 | Масштаб обучения | 1267.5 | −115.1 | 7/10 | −3 | 1220.8 | 52.0 мин | Согласованы (обе ↓) |
| box_target_strong | Вес основной компоненты награды | 1034.8 | −347.8 | 0/10 | −10 | 690.0 | 105.4 мин | Согласованы (обе ↓) |
| qpos_strong | Вес вспомогательной компоненты награды | 4537.3 | **+3154.7** | 0/10 | −10 | 106.9 | 84.3 мин | **Противоречат** (mean_reward ↑, SR ↓) |
| gripper_box_0 (урок 7) | Вес основной компоненты награды | 82.2 | −1300.4 | 0/10 | −10 | 106.8 | 84.4 мин | Согласованы (обе ↓) |

Сравнительные графики: [mean_reward](results/plots/compare_mean_reward.png), [gripper_box](results/plots/compare_gripper_box.png), [box_target](results/plots/compare_box_target.png), [robot_target_qpos](results/plots/compare_robot_target_qpos.png), [value loss](results/plots/compare_value.png), [std политики](results/plots/compare_mean_policy_std.png).

![compare mean_reward](results/plots/compare_mean_reward.png)

**Выводы.**
1. Изменение масштаба обучения (`max_iters`) меняет только то, насколько политика успела доучиться: функция награды та же, поэтому mean_reward и SR падают вместе, и mean_reward здесь можно использовать как прокси качества.
2. Изменение веса основной компоненты (`box_target` ×5) не улучшило, а сломало обучение захвату: «больше награды за цель» не значит «быстрее научится» — важен баланс компонент и стабильность сигнала.
3. Изменение веса вспомогательной компоненты (`robot_target_qpos` ×100) дало максимальный mean_reward и нулевой SR: агент нашёл способ набирать награду без выполнения задачи.
4. Как только меняется функция награды, mean_reward разных запусков измеряется «в разных единицах» и перестаёт быть сравнимым; честно сравнивать можно только SR (и награду на инференсе, пересчитанную с одинаковыми весами).
5. **Выбор метрики:** основная метрика качества — **SR**, потому что она проверяет саму задачу (куб ближе 0.05 м к цели) и не зависит от весов награды; mean_reward — вспомогательная метрика для контроля сходимости внутри одного запуска и для сравнения запусков с одинаковой функцией награды.

## Урок 7. Самостоятельный эксперимент: gripper_box → 0

Гипотеза записана до запуска: [experiments/hypothesis_lesson7.md](experiments/hypothesis_lesson7.md).

| | Гипотеза | Результат |
|---|---|---|
| Изменение | `env_cfg.reward_config.scales.gripper_box = 0.0` (было 4.0) | — |
| mean_reward | Заметно ниже baseline | **82.2** против 1382.6 (−94 %) ✔ |
| SR | Сильно ниже, 0–2/10 | **0/10**, захватов 0/10 ✔ |
| Поведение | Локальный оптимум «стоять у стартовой позы», как в qpos_strong, но с низким mean_reward | Рука остаётся в стартовой позе, к кубу не тянется ([кадры](results/frames/gripper_box_0.jpg), [видео](results/gripper_box_0/video.mp4)). Награда на инференсе 106.8 — почти совпадает с qpos_strong (106.9): поведение по сути одинаковое ✔ |
| Согласованность метрик | Обе ниже baseline | Обе ниже baseline ✔ |

**Вывод.** Гипотеза подтвердилась и по mean_reward, и по SR, метрики согласованы. Кривая mean_reward за ~60 итераций выходит на плато ~82 и дальше не меняется: `Episode/box_target` = 0 за всё обучение, то есть ни в одной из 4096 сред агент так и не получил сигнал за перенос куба. Причина в устройстве награды: `box_target` включается только после касания куба (< 0.012 м), а без `gripper_box` нет ничего, что вело бы гриппер к кубу; оставшиеся `robot_target_qpos` и `no_floor_collision` поощряют стоять в стартовой позе и не трогать пол — это и выучил агент. Альтернатива из гипотезы («случайных касаний при 4096 средах хватит») не подтвердилась: разреженного сигнала `box_target` недостаточно, `gripper_box` — необходимая «направляющая» компонента для фазы подхода. Вместе с опытом B это показывает, что одно и то же поведение «стоять на месте» может давать и рекордный (qpos_strong), и минимальный (gripper_box_0) mean_reward — значение зависит от весов, а SR в обоих случаях честно показывает 0.

![gripper_box_0](results/frames/gripper_box_0.jpg)

## Как воспроизвести

```bash
# все пять экспериментов подряд (обучение + инференс 10 эпизодов + видео), ~8 часов на RTX 3050 Laptop
docker exec -w /workspace mujoco-sim bash experiments/run_all.sh
# графики из tfevents
docker exec -w /workspace mujoco-sim python3 experiments/plot_curves.py
# TensorBoard
docker exec -w /workspace mujoco-sim tensorboard --logdir logs --host 0.0.0.0
# SR отдельного чекпоинта
docker exec -w /workspace mujoco-sim python3 inference.py --checkpoint results/baseline/model_1000.pt --episodes 10
```
