# DeepSeek-V3 Agent Pipelines Documentation

## Оглавление
1. [Введение](#введение)
2. [Обзор пайплайнов](#обзор-пайплайнов)
3. [Pipeline 1: Инициализация системы](#pipeline-1-инициализация-системы)
4. [Pipeline 2: Интерактивный режим диалога](#pipeline-2-интерактивный-режим-диалога)
5. [Pipeline 3: Пакетная обработка запросов](#pipeline-3-пакетная-обработка-запросов)
6. [Pipeline 4: Генерация токенов](#pipeline-4-генерация-токенов)
7. [Pipeline 5: Токенизация и форматирование](#pipeline-5-токенизация-и-форматирование)

---

## Введение

Этот документ описывает все возможные пайплайны (последовательности обработки) в inference-движке DeepSeek-V3. Пайплайн определяет, какие функции вызываются, в каком порядке, какие данные передаются между ними, и как промты обрабатываются на каждом этапе.

**Ключевые компоненты системы:**
- `inference/generate.py` - основной файл с логикой генерации
- `inference/model.py` - архитектура модели Transformer
- `tokenizer` - токенизатор из Hugging Face для обработки промтов
- `distributed` - PyTorch распределенная обработка для multi-node inference

---

## Обзор пайплайнов

DeepSeek-V3 поддерживает следующие основные пайплайны:

### 1. **Инициализация системы** (System Initialization Pipeline)
- Загрузка модели и токенизатора
- Инициализация distributed окружения
- Подготовка к генерации

### 2. **Интерактивный режим диалога** (Interactive Chat Pipeline)
- Цикл запрос-ответ с пользователем
- Поддержка истории диалога
- Команды управления (`/exit`, `/clear`)

### 3. **Пакетная обработка** (Batch Processing Pipeline)
- Обработка множества запросов из файла
- Параллельная генерация для batch

### 4. **Генерация токенов** (Token Generation Pipeline)
- Ядро системы - автореgressивная генерация
- Семплирование с temperature
- Остановка по EOS токену

### 5. **Токенизация и форматирование** (Tokenization & Formatting Pipeline)
- Применение chat template
- Преобразование текста в токены
- Декодирование токенов обратно в текст

---

## Pipeline 1: Инициализация системы

**Назначение:** Подготовка всех компонентов системы к генерации текста.

**Входные данные:** Параметры командной строки (пути к моделям, конфигурация)

**Выходные данные:** Готовая к работе модель и токенизатор

**Код:** `inference/generate.py:81-120`

### ASCII схема пайплайна

```
┌─────────────────────────────────────────────────────────────────┐
│                    SYSTEM INITIALIZATION PIPELINE               │
└─────────────────────────────────────────────────────────────────┘

Вход: CLI Arguments
  ├── --ckpt-path: /path/to/checkpoint
  ├── --config: configs/config_671B.json
  ├── --interactive / --input-file
  ├── --max-new-tokens: 200
  └── --temperature: 0.2

   ↓

[1] Получение параметров окружения
   ├── WORLD_SIZE (количество GPU процессов)
   ├── RANK (ID текущего процесса)
   └── LOCAL_RANK (локальный ID GPU)
         │
         ↓
   if WORLD_SIZE > 1:
      ├── Инициализация NCCL
      └── dist.init_process_group("nccl")

   ↓

[2] Настройка процесса
   ├── Подавить print для rank != 0
   ├── torch.cuda.set_device(local_rank)
   ├── torch.set_default_dtype(torch.bfloat16)  # FP16 режим
   ├── torch.set_num_threads(8)
   └── torch.manual_seed(965)  # Фиксированный seed

   ↓

[3] Загрузка конфигурации модели
   ├── Чтение config.json
   ├── Создание ModelArgs объекта
   └── Параметры:
       ├── n_layers: 61
       ├── n_heads: 128
       ├── vocab_size: 102400
       ├── max_seq_len: 128000
       └── и т.д.

   ↓

[4] Создание модели Transformer
   ├── model = Transformer(args)
   ├── Размещение на GPU (with torch.device("cuda"))
   └── Архитектура:
       ├── 61 Transformer слоя
       ├── MLA (Multi-head Latent Attention)
       ├── MoE (Mixture of Experts) - 256 экспертов
       └── 671B параметров (37B активных)

   ↓

[5] Загрузка токенизатора
   ├── tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
   └── Загружается:
       ├── tokenizer_config.json (включая chat_template)
       ├── tokenizer.json (правила токенизации)
       ├── special_tokens_map.json
       └── vocab (словарь токенов)

   ↓

[6] Warm-up генерация (тестовый прогон)
   ├── Тестовый промт: "DeepSeek"
   ├── Генерация 2 токенов
   └── Цель: проверка корректности модели до загрузки весов

   ↓

[7] Загрузка весов модели
   ├── Файл: model{rank}-mp{world_size}.safetensors
   ├── load_model(model, checkpoint_path)
   └── FP8 веса с блочным квантованием 128×128

   ↓

[8] Выбор режима работы
   ├── if interactive == True  →  Pipeline 2
   └── else  →  Pipeline 3

   ↓

Выход: Готовая система
  ├── model: Загруженная модель на GPU
  ├── tokenizer: Готовый токенизатор
  └── distributed: Настроенная распределенная система (если multi-node)
```

### Детальное описание шагов

#### Шаг 1: Получение параметров окружения

**Код:** `inference/generate.py:100-104`

```python
world_size = int(os.getenv("WORLD_SIZE", "1"))  # Всего процессов
rank = int(os.getenv("RANK", "0"))              # ID текущего процесса
local_rank = int(os.getenv("LOCAL_RANK", "0"))  # Локальный GPU ID

if world_size > 1:
    dist.init_process_group("nccl")  # Инициализация распределенной группы
```

**Назначение:**
- Определение, работает ли система в single-node или multi-node режиме
- Инициализация NCCL (NVIDIA Collective Communications Library) для синхронизации между GPU

#### Шаг 2: Настройка процесса

**Код:** `inference/generate.py:105-111`

```python
if rank != 0:
    print = lambda *_, **__: None  # Подавление вывода для не-главных процессов

torch.cuda.set_device(local_rank)       # Выбор GPU
torch.set_default_dtype(torch.bfloat16) # BF16 precision
torch.set_num_threads(8)                # Потоки CPU
torch.manual_seed(965)                  # Seed для воспроизводимости
```

**Назначение:**
- Обеспечение детерминированности генерации
- Оптимизация производительности через BF16
- Предотвращение дублирования вывода от разных процессов

#### Шаг 3-4: Загрузка модели

**Код:** `inference/generate.py:112-116`

```python
with open(config) as f:
    args = ModelArgs(**json.load(f))

with torch.device("cuda"):
    model = Transformer(args)
```

**Данные из конфигурации** (`configs/config_671B.json`):
- `dim`: 7168 (размерность скрытых состояний)
- `n_layers`: 61 (количество слоев)
- `n_heads`: 128 (количество голов внимания)
- `n_routed_experts`: 256 (количество экспертов в MoE)
- `vocab_size`: 102400 (размер словаря)

#### Шаг 5: Загрузка токенизатора

**Код:** `inference/generate.py:117`

```python
tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
```

**Что загружается:**
- **Chat template** - шаблон форматирования диалогов (содержит системные промты!)
- **Vocab** - словарь токенов (102400 токенов)
- **Special tokens** - специальные токены (BOS, EOS, PAD и т.д.)

#### Шаг 6: Warm-up генерация

**Код:** `inference/generate.py:118`

```python
tokenizer.decode(generate(model, [tokenizer.encode("DeepSeek")], 2, -1, 1.)[0])
```

**Назначение:**
- Проверка корректности модели
- Инициализация CUDA kernels
- Выявление проблем до загрузки тяжелых весов

#### Шаг 7: Загрузка весов

**Код:** `inference/generate.py:119`

```python
load_model(model, os.path.join(ckpt_path, f"model{rank}-mp{world_size}.safetensors"))
```

**Особенности:**
- Веса разделены по процессам (model parallelism)
- Формат SafeTensors для безопасной загрузки
- FP8 квантование (блоки 128×128)

### Передаваемые данные на следующий этап

После завершения инициализации, следующим пайплайнам передаются:

1. **model** - загруженная модель Transformer
2. **tokenizer** - токенизатор с chat_template
3. **max_new_tokens** - максимум токенов для генерации
4. **temperature** - параметр температуры
5. **world_size, rank** - параметры распределенной системы

---
