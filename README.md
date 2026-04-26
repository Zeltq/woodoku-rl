# woodoku-rl

Reinforcement learning агент для игры [Woodoku](https://play.google.com/store/apps/details?id=com.tripledot.woodoku).  
Обучение через MaskablePPO (sb3-contrib), деплой — бот, который видит экран и кликает мышью.

---

## Как работает

```
Обучение:  WoodokuEnv (gymnasium) → MaskablePPO + VecNormalize → чекпоинт .zip
Деплой:    скриншот экрана → CV детектор доски/фигур → MLSolver (модель) → клики мышью
```

Агент управляет тремя слотами с фигурами, выбирая порядок размещения самостоятельно.  
Reward: **+1 за каждое успешное размещение**, 0 при game over.  
Незаконные ходы заблокированы маскировкой действий (action masking).

---

## Установка

### Требования
- Python 3.11+
- CUDA опционально (обучение идёт и на CPU, но медленнее)
- Для бота: Windows или WSL (скриншот и клики через PowerShell/pyautogui)

### В WSL с venv

```bash
# клонируй репо и перейди в него
git clone <repo-url> woodoku-rl
cd woodoku-rl

# создай venv (Python должен быть 3.11+)
python3 -m venv venv
source venv/bin/activate

# установи пакет с dev-зависимостями
pip install -e ".[dev]"
```

> **Примечание про WSL и PyTorch с CUDA.**  
> По умолчанию `pip install torch` ставит CPU-версию.  
> Для обучения на GPU из WSL2 установи torch с нужным CUDA-тегом отдельно, **до** `pip install -e .`:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu124
> ```

---

## Обучение модели

```bash
# активируй venv
source venv/bin/activate

# быстрый smoke-тест (32 768 шагов, ~1 мин)
python -m woodoku.tools.train_agent \
    --total-timesteps 32768 \
    --n-envs 4 \
    --eval-episodes 5

# полный запуск (2M шагов, ~30–60 мин на GPU)
python -m woodoku.tools.train_agent \
    --total-timesteps 2000000 \
    --n-envs 32 \
    --seed 0 \
    --log-dir runs/ppo_v1 \
    --eval-episodes 50
```

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--total-timesteps` | `2000000` | Суммарное кол-во шагов обучения |
| `--n-envs` | `32` | Параллельных сред (DummyVecEnv) |
| `--seed` | `0` | Случайный seed |
| `--log-dir` | `None` | Папка для TensorBoard логов |
| `--learning-rate` | `1e-4` | Learning rate PPO |
| `--n-epochs` | `4` | Кол-во эпох PPO на каждый rollout |
| `--eval-episodes` | `50` | Кол-во эпизодов в финальном eval |

После обучения в папке `checkpoints/` появятся:
- `ppo_woodoku_seed0.zip` — модель
- `ppo_woodoku_seed0_vecnorm.pkl` — статистика нормализации наград

### Мониторинг в TensorBoard

```bash
tensorboard --logdir runs/
```

Признаки здорового обучения:
- `clip_fraction` держится **0.02–0.05**
- `explained_variance` **растёт** и держится **выше 0.1**
- `value_loss` стабильно падает
- `mean_steps` в eval **> 30** после 500k шагов

---

## Запуск бота (игра с моделью)

Бот работает на **Windows** или из **WSL** — скриншот и клики реализованы через PowerShell, поэтому GUI не нужен.

### Подготовка
1. Открой Woodoku на экране (телефон через AirPlay / эмулятор / BlueStacks и т.п.)
2. Убедись, что игровое поле полностью видно на основном мониторе
3. Обученная модель лежит в `checkpoints/ppo_woodoku_seed0.zip`

### Запуск

```bash
source venv/bin/activate

# боевой режим: бот видит экран и кликает
python -m woodoku.tools.run_bot --model checkpoints/ppo_woodoku_seed0.zip

# dry-run: только детектирует и печатает ходы, не кликает
python -m woodoku.tools.run_bot --model checkpoints/ppo_woodoku_seed0.zip --dry
```

Остановить: **Ctrl+C** или переместить мышь в левый верхний угол экрана (аварийная остановка pyautogui).

Логи каждого хода пишутся в `woodoku_bot.log` в корне проекта.

---

## Тесты

```bash
pytest
# с покрытием
pytest --cov=woodoku --cov-report=term-missing
```

---

## Структура проекта

```
src/woodoku/
  core/          — чистые функции игровой логики (правила, фигуры, типы)
  env/           — Gymnasium-среда (WoodokuEnv, action masking, piece generator)
  agent/         — обучение и оценка (MaskablePPO, feature extractor, eval)
  solver/        — MLSolver: адаптер модели для бота
  bot/           — главный игровой цикл и логгер
  recognition/   — CV-детектор доски и фигур (OpenCV)
  capture/       — скриншот экрана (mss / WSL PowerShell)
  automation/    — управление мышью (pyautogui / WSL PowerShell)
  tools/         — CLI точки входа (train_agent.py, run_bot.py)
```
