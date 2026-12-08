#!/usr/bin/env bash
# Очередь экспериментов Практики 2 (уроки 3, 4, 5, 7).
# Каждый эксперимент: (при необходимости) одна строка в train.py перед registry.load(...),
# обучение `python3 train.py ...`, затем инференс на 10 эпизодах с записью видео (SR).
# Запуск внутри контейнера: bash experiments/run_all.sh [имя_эксперимента ...]
set -uo pipefail
cd /workspace
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# имя | строка изменения в train.py ("-" = без правок) | флаги train.py
EXPERIMENTS=(
  "baseline|-|"
  "max_iters_500|-|--max_iters 500"
  "box_target_strong|env_cfg.reward_config.scales.box_target = 40.0|"
  "qpos_strong|env_cfg.reward_config.scales.robot_target_qpos = 30.0|"
  "gripper_box_0|env_cfg.reward_config.scales.gripper_box = 0.0|"
)

want=("$@")
cp train.py /tmp/train.py.orig

for spec in "${EXPERIMENTS[@]}"; do
  IFS='|' read -r name change flags <<< "$spec"
  if [ ${#want[@]} -gt 0 ] && [[ ! " ${want[*]} " =~ " ${name} " ]]; then continue; fi
  if [ -f "logs/$name/DONE" ]; then echo "== $name уже выполнен, пропускаю"; continue; fi
  echo "================ $name ================"
  mkdir -p "logs/$name"
  cp /tmp/train.py.orig train.py
  if [ "$change" != "-" ]; then
    # вставляем строку перед registry.load(...) с тем же отступом
    sed -i "s|^\(\s*\)raw_env = registry.load(ENV_NAME, config=env_cfg)|\1${change}\n\1raw_env = registry.load(ENV_NAME, config=env_cfg)|" train.py
    grep -n "reward_config.scales" train.py
  fi
  cp train.py "logs/$name/train_used.py"
  date -Is > "logs/$name/started_at.txt"
  python3 train.py --exp_name "$name" $flags 2>&1 | tee "logs/$name/train_stdout.log"
  rc=${PIPESTATUS[0]}
  cp /tmp/train.py.orig train.py
  if [ "$rc" -ne 0 ]; then echo "!! $name: train.py завершился с кодом $rc"; continue; fi
  last=$(ls logs/$name/model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
  echo "== инференс $name: model_$last.pt"
  python3 inference.py --checkpoint "logs/$name/model_$last.pt" --episodes 10 \
      --record "logs/$name/video.mp4" 2>&1 | tee "logs/$name/inference.log"
  date -Is > "logs/$name/DONE"
done
cp /tmp/train.py.orig train.py
echo "ВСЕ ЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ"
