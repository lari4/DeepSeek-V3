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

## Pipeline 2: Интерактивный режим диалога

**Назначение:** Обеспечивает диалоговое взаимодействие с пользователем с сохранением контекста.

**Входные данные:** Готовая система из Pipeline 1

**Выходные данные:** Интерактивная сессия с ответами модели

**Код:** `inference/generate.py:121-144`

### ASCII схема пайплайна

```
┌─────────────────────────────────────────────────────────────────┐
│                 INTERACTIVE CHAT MODE PIPELINE                  │
└─────────────────────────────────────────────────────────────────┘

Вход: Инициализированная система (из Pipeline 1)
  ├── model: Готовая модель
  ├── tokenizer: Токенизатор с chat_template
  ├── max_new_tokens: 200
  ├── temperature: 0.7
  └── eos_token_id: <ID токена конца последовательности>

   ↓

[1] Инициализация истории диалога
   └── messages = []  # Пустой список сообщений

   ↓

[2] Начало бесконечного цикла (while True)
   │
   ↓

[3] Получение ввода пользователя
   │
   ├─── Single-node режим (world_size == 1):
   │    └── prompt = input(">>> ")
   │
   └─── Multi-node режим (world_size > 1):
        ├── if rank == 0:
        │   ├── prompt = input(">>> ")
        │   └── dist.broadcast_object_list([prompt], 0)  # Отправка всем
        └── else:
            ├── objects = [None]
            ├── dist.broadcast_object_list(objects, 0)   # Получение
            └── prompt = objects[0]

   ↓

[4] Обработка специальных команд
   │
   ├─── if prompt == "/exit":
   │    └── break  →  [Выход из цикла] → Завершение
   │
   ├─── elif prompt == "/clear":
   │    ├── messages.clear()  # Очистка истории
   │    └── continue  →  [Вернуться к шагу 2]
   │
   └─── else: обычный промт
        └── [Продолжить к шагу 5]

   ↓

[5] Добавление сообщения пользователя в историю
   ├── messages.append({
   │       "role": "user",
   │       "content": prompt
   │   })
   │
   └── messages = [
       {"role": "user", "content": "Привет!"},
       {"role": "assistant", "content": "Здравствуйте!"},
       {"role": "user", "content": prompt}  ← новое сообщение
   ]

   ↓

[6] Применение Chat Template
   ├── tokenizer.apply_chat_template(messages, add_generation_prompt=True)
   │
   └── Внутри токенизатора:
       ├── Форматирование всей истории диалога
       ├── Добавление системных промтов (из chat_template)
       ├── Добавление специальных токенов (BOS, разделители и т.д.)
       └── Преобразование в последовательность token IDs

   ↓

[7] Вызов Pipeline 4 (Token Generation)
   ├── generate(
   │       model,
   │       [prompt_tokens],      ← токенизированная история
   │       max_new_tokens,       ← макс. длина ответа
   │       tokenizer.eos_token_id,  ← токен окончания
   │       temperature          ← параметр семплирования
   │   )
   │
   └── completion_tokens = [1234, 5678, 9012, ...]  ← сгенерированные токены

   ↓

[8] Декодирование токенов в текст
   ├── tokenizer.decode(completion_tokens[0], skip_special_tokens=True)
   │
   └── completion = "Ваш ответ от модели здесь..."

   ↓

[9] Вывод ответа пользователю
   └── print(completion)

   ↓

[10] Сохранение ответа в историю
   ├── messages.append({
   │       "role": "assistant",
   │       "content": completion
   │   })
   │
   └── messages = [
       {"role": "user", "content": "Привет!"},
       {"role": "assistant", "content": "Здравствуйте!"},
       {"role": "user", "content": prompt},
       {"role": "assistant", "content": completion}  ← новый ответ
   ]

   ↓

[11] Возврат к началу цикла
   └── → [Вернуться к шагу 2]

──────────────────────────────────────────────────────────────────

Цикл продолжается до команды /exit
```

### Детальное описание шагов

#### Шаг 1: Инициализация истории

**Код:** `inference/generate.py:122`

```python
messages = []
```

**Назначение:**
- Создание пустого массива для хранения всей истории диалога
- Каждый элемент - словарь `{"role": "user/assistant", "content": "текст"}`

#### Шаг 3: Получение ввода с синхронизацией

**Код (single-node):** `inference/generate.py:124-125`

```python
if world_size == 1:
    prompt = input(">>> ")
```

**Код (multi-node):** `inference/generate.py:126-133`

```python
elif rank == 0:
    prompt = input(">>> ")
    objects = [prompt]
    dist.broadcast_object_list(objects, 0)  # Отправка другим процессам
else:
    objects = [None]
    dist.broadcast_object_list(objects, 0)  # Получение от rank 0
    prompt = objects[0]
```

**Назначение:**
- В multi-node режиме только процесс с rank=0 читает ввод
- Ввод затем синхронизируется со всеми другими процессами
- Гарантирует, что все процессы обрабатывают один и тот же промт

#### Шаг 4: Обработка команд

**Команда /exit** - `inference/generate.py:134-135`

```python
if prompt == "/exit":
    break  # Выход из цикла, завершение программы
```

**Команда /clear** - `inference/generate.py:136-138`

```python
elif prompt == "/clear":
    messages.clear()  # Удаление всей истории
    continue          # Возврат к началу цикла
```

**Влияние на промты:**
- `/clear` полностью сбрасывает контекст диалога
- Следующий запрос будет обработан как новая сессия без истории

#### Шаг 5: Добавление в историю

**Код:** `inference/generate.py:139`

```python
messages.append({"role": "user", "content": prompt})
```

**Пример состояния messages:**

```python
# После 2 обменов:
messages = [
    {"role": "user", "content": "Что такое Python?"},
    {"role": "assistant", "content": "Python - это язык программирования..."},
    {"role": "user", "content": "А Django?"},  # ← Новый запрос
]
```

#### Шаг 6: Применение Chat Template (КЛЮЧЕВОЙ ЭТАП!)

**Код:** `inference/generate.py:140`

```python
prompt_tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
```

**Что происходит внутри:**

1. **Форматирование истории** - все сообщения объединяются по шаблону
2. **Добавление системных промтов** - из `tokenizer_config.json`
3. **Вставка специальных токенов** - BOS, разделители ролей и т.д.
4. **Добавление generation prompt** - специальный промт для начала генерации ответа

**Концептуальный пример (упрощенно):**

```
Вход: messages = [
    {"role": "user", "content": "Привет"},
    {"role": "assistant", "content": "Здравствуйте!"},
    {"role": "user", "content": "Как дела?"}
]

↓ apply_chat_template ↓

Форматированный промт (концептуально):
<BOS>
<System>Ты полезный AI-ассистент DeepSeek-V3.</System>
<User>Привет</User>
<Assistant>Здравствуйте!</Assistant>
<User>Как дела?</User>
<Assistant>  ← начало генерации здесь

↓ токенизация ↓

prompt_tokens = [1, 234, 5678, 910, 1234, ...]
```

**Важно:** Фактический формат определяется в `chat_template` токенизатора!

#### Шаг 7: Генерация ответа

**Код:** `inference/generate.py:141`

```python
completion_tokens = generate(
    model,
    [prompt_tokens],           # История + форматирование
    max_new_tokens,            # Лимит длины (напр., 200)
    tokenizer.eos_token_id,    # Токен остановки
    temperature                # Контроль случайности (напр., 0.7)
)
```

**Вызывает:** Pipeline 4 (Token Generation) - см. следующий раздел

**Результат:** `completion_tokens` - список сгенерированных token IDs

#### Шаг 8-9: Декодирование и вывод

**Код:** `inference/generate.py:142-143`

```python
completion = tokenizer.decode(completion_tokens[0], skip_special_tokens=True)
print(completion)
```

**Назначение:**
- Преобразование token IDs обратно в читаемый текст
- `skip_special_tokens=True` удаляет служебные токены из вывода
- Вывод только на процессе rank=0 (другие процессы имеют подавленный print)

#### Шаг 10: Сохранение ответа

**Код:** `inference/generate.py:144`

```python
messages.append({"role": "assistant", "content": completion})
```

**Назначение:**
- Добавление ответа модели в историю
- Следующий запрос пользователя будет иметь доступ к этому контексту

### Передача данных между запросами

**В пределах одной сессии:**

```python
Запрос 1:
  ├── User: "Привет"
  ├── messages = [{"role": "user", "content": "Привет"}]
  ├── → генерация → "Здравствуйте!"
  └── messages = [..., {"role": "assistant", "content": "Здравствуйте!"}]

Запрос 2 (ИСПОЛЬЗУЕТ КОНТЕКСТ ИЗ ЗАПРОСА 1!):
  ├── User: "Как дела?"
  ├── messages = [
  │       {"role": "user", "content": "Привет"},
  │       {"role": "assistant", "content": "Здравствуйте!"},
  │       {"role": "user", "content": "Как дела?"}  ← новое
  │   ]
  ├── → вся история передается в chat_template
  ├── → генерация с учетом предыдущего контекста
  └── → "У меня все хорошо! Чем могу помочь?"
```

**После команды /clear:**

```python
messages.clear()  # Полная очистка

Запрос 3 (БЕЗ КОНТЕКСТА):
  ├── User: "Расскажи о Python"
  ├── messages = [{"role": "user", "content": "Расскажи о Python"}]
  └── → генерация БЕЗ учета предыдущих сообщений
```

### Особенности распределенной обработки

**Синхронизация:**
- Промт синхронизируется между всеми процессами
- Каждый процесс обрабатывает свою часть модели (model parallelism)
- Только rank=0 выводит результат

**Преимущества:**
- Возможность запуска модели на нескольких машинах
- Эффективное использование памяти GPU

---

## Pipeline 3: Пакетная обработка запросов

**Назначение:** Обработка множества независимых запросов из файла без истории диалога.

**Входные данные:** Готовая система из Pipeline 1 + файл с промтами

**Выходные данные:** Ответы модели для каждого промта

**Код:** `inference/generate.py:145-155`

### ASCII схема пайплайна

```
┌─────────────────────────────────────────────────────────────────┐
│                   BATCH PROCESSING PIPELINE                     │
└─────────────────────────────────────────────────────────────────┘

Вход: Инициализированная система + input_file
  ├── model: Готовая модель
  ├── tokenizer: Токенизатор с chat_template
  ├── input_file: путь к файлу с промтами
  ├── max_new_tokens: 200
  └── temperature: 0.2

   ↓

[1] Чтение файла с промтами
   ├── with open(input_file) as f:
   │       prompts = [line.strip() for line in f.readlines()]
   │
   └── prompts = [
       "Что такое Python?",
       "Объясни квантовую физику",
       "Напиши функцию сортировки"
   ]

   ↓

[2] Проверка размера batch
   ├── assert len(prompts) <= args.max_batch_size
   └── Ограничение: не больше max_batch_size промтов
       (зависит от конфигурации модели)

   ↓

[3] Токенизация всех промтов (ПАРАЛЛЕЛЬНАЯ ОБРАБОТКА)
   ├── prompt_tokens = [
   │       tokenizer.apply_chat_template(
   │           [{"role": "user", "content": prompt}],
   │           add_generation_prompt=True
   │       )
   │       for prompt in prompts
   │   ]
   │
   └── Для каждого промта:
       ├── Создание одиночного сообщения (без истории!)
       ├── Применение chat_template
       ├── Добавление generation_prompt
       └── Преобразование в token IDs

   Результат:
   prompt_tokens = [
       [1, 234, 567, ...],     # Токены для "Что такое Python?"
       [1, 890, 123, ...],     # Токены для "Объясни квантовую физику"
       [1, 456, 789, ...]      # Токены для "Напиши функцию сортировки"
   ]

   ↓

[4] Вызов Pipeline 4 (BATCH GENERATION)
   ├── generate(
   │       model,
   │       prompt_tokens,              ← список всех токенизированных промтов
   │       max_new_tokens,
   │       tokenizer.eos_token_id,
   │       temperature
   │   )
   │
   └── Генерация для всех промтов ОДНОВРЕМЕННО (batched)

   completion_tokens = [
       [1234, 5678, ...],   # Токены ответа на промт 1
       [9012, 3456, ...],   # Токены ответа на промт 2
       [7890, 1234, ...]    # Токены ответа на промт 3
   ]

   ↓

[5] Декодирование всех ответов
   ├── tokenizer.batch_decode(completion_tokens, skip_special_tokens=True)
   │
   └── completions = [
       "Python - это высокоуровневый язык программирования...",
       "Квантовая физика изучает поведение материи...",
       "def sort_array(arr):\n    return sorted(arr)"
   ]

   ↓

[6] Вывод результатов
   └── for prompt, completion in zip(prompts, completions):
           print("Prompt:", prompt)
           print("Completion:", completion)
           print()

   Вывод:
   ┌─────────────────────────────────────────┐
   │ Prompt: Что такое Python?               │
   │ Completion: Python - это...             │
   │                                         │
   │ Prompt: Объясни квантовую физику        │
   │ Completion: Квантовая физика...         │
   │                                         │
   │ Prompt: Напиши функцию сортировки       │
   │ Completion: def sort_array...           │
   └─────────────────────────────────────────┘

   ↓

Выход: Все ответы выведены
```

### Детальное описание шагов

#### Шаг 1: Чтение файла с промтами

**Код:** `inference/generate.py:146-147`

```python
with open(input_file) as f:
    prompts = [line.strip() for line in f.readlines()]
```

**Формат файла:**
```
Что такое Python?
Объясни квантовую физику
Напиши функцию сортировки
```

**Особенности:**
- Каждая строка = отдельный промт
- `.strip()` удаляет лишние пробелы и переносы строк
- Пустые строки становятся пустыми промтами

#### Шаг 2: Проверка размера batch

**Код:** `inference/generate.py:148`

```python
assert len(prompts) <= args.max_batch_size, \
    f"Number of prompts exceeds maximum batch size ({args.max_batch_size})"
```

**Назначение:**
- Предотвращение переполнения памяти GPU
- `max_batch_size` определяется в конфигурации модели
- Типичное значение зависит от доступной памяти GPU

#### Шаг 3: Токенизация всех промтов (КЛЮЧЕВОЕ ОТЛИЧИЕ ОТ INTERACTIVE MODE!)

**Код:** `inference/generate.py:149`

```python
prompt_tokens = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True
    )
    for prompt in prompts
]
```

**Ключевые отличия от интерактивного режима:**

| Аспект | Интерактивный режим | Пакетный режим |
|--------|---------------------|----------------|
| **История** | Полная история диалога | Каждый промт независим |
| **Сообщений в промте** | Множество (user + assistant) | Одно (только user) |
| **Контекст** | Сохраняется между запросами | Отсутствует |
| **Структура** | `messages = [...]` (много сообщений) | `[{"role": "user", ...}]` (одно) |

**Пример обработки:**

```python
# Промт 1: "Что такое Python?"
[{"role": "user", "content": "Что такое Python?"}]
↓ apply_chat_template ↓
<BOS><System>...</System><User>Что такое Python?</User><Assistant>
↓ tokenization ↓
[1, 234, 567, 890, ...]

# Промт 2: "Объясни квантовую физику"
[{"role": "user", "content": "Объясни квантовую физику"}]
↓ apply_chat_template ↓
<BOS><System>...</System><User>Объясни квантовую физику</User><Assistant>
↓ tokenization ↓
[1, 345, 678, 901, ...]

# И так далее для всех промтов...
```

**Важно:** Каждый промт форматируется независимо, БЕЗ знания о других промтах!

#### Шаг 4: Batch генерация

**Код:** `inference/generate.py:150`

```python
completion_tokens = generate(
    model,
    prompt_tokens,              # Список списков токенов
    max_new_tokens,
    tokenizer.eos_token_id,
    temperature
)
```

**Преимущества batch обработки:**
- Все промты обрабатываются параллельно на GPU
- Эффективное использование вычислительных ресурсов
- Быстрее, чем последовательная обработка

**Технические детали:**
```python
# prompt_tokens = [
#     [1, 234, 567],      # Промт 1 (3 токена)
#     [1, 890, 123, 456], # Промт 2 (4 токена)
#     [1, 789]            # Промт 3 (2 токена)
# ]
#
# Внутри generate():
# - Промты pad-ятся до одинаковой длины
# - Обрабатываются одновременно в одном forward pass
# - Генерация происходит параллельно для всех
```

#### Шаг 5: Batch декодирование

**Код:** `inference/generate.py:151`

```python
completions = tokenizer.batch_decode(completion_tokens, skip_special_tokens=True)
```

**Назначение:**
- Эффективное преобразование всех токенов в текст за один вызов
- `batch_decode` быстрее, чем множественные вызовы `decode`

#### Шаг 6: Вывод результатов

**Код:** `inference/generate.py:152-155`

```python
for prompt, completion in zip(prompts, completions):
    print("Prompt:", prompt)
    print("Completion:", completion)
    print()
```

**Формат вывода:**
```
Prompt: Что такое Python?
Completion: Python - это высокоуровневый язык программирования, известный своей простотой и читаемостью...

Prompt: Объясни квантовую физику
Completion: Квантовая физика - это раздел физики, изучающий поведение материи и энергии на атомном и субатомном уровнях...

Prompt: Напиши функцию сортировки
Completion: Вот функция для сортировки массива:

def sort_array(arr):
    return sorted(arr)
```

### Сравнение с интерактивным режимом

| Характеристика | Pipeline 2 (Interactive) | Pipeline 3 (Batch) |
|----------------|--------------------------|---------------------|
| **Ввод** | Пользователь (клавиатура) | Файл |
| **Количество запросов** | Неограниченно (цикл) | Фиксированное (из файла) |
| **История** | Сохраняется | Отсутствует |
| **Контекст** | Каждый ответ учитывает предыдущие | Каждый промт независим |
| **Обработка** | Последовательная | Параллельная (batch) |
| **Команды** | Поддерживает `/exit`, `/clear` | Не поддерживает |
| **Случай использования** | Диалоги, отладка | Массовая обработка данных |

### Передаваемые данные в Pipeline 4

**От Pipeline 3 к Pipeline 4:**

```python
# Множество промтов
prompt_tokens = [
    [1, 234, 567, ...],    # Промт 1
    [1, 890, 123, ...],    # Промт 2
    ...
]

# Параметры генерации (те же, что в интерактивном режиме)
max_new_tokens = 200
temperature = 0.2
eos_token_id = tokenizer.eos_token_id

# Модель (та же самая)
model = Transformer(...)
```

**Ключевое отличие:** В пакетном режиме в Pipeline 4 передается список промтов, а не один промт.

---

## Pipeline 4: Генерация токенов

**Назначение:** Ядро системы - автореgressивная генерация токенов с использованием модели Transformer.

**Входные данные:** Токенизированные промты + параметры генерации

**Выходные данные:** Сгенерированные токены (ответы модели)

**Код:** `inference/generate.py:30-78`

### ASCII схема пайплайна

```
┌─────────────────────────────────────────────────────────────────┐
│                   TOKEN GENERATION PIPELINE                     │
│                   (Autoregressive Decoding)                     │
└─────────────────────────────────────────────────────────────────┘

Вход:
  ├── model: Transformer модель (671B параметров, 37B активных)
  ├── prompt_tokens: [[1, 234, 567, ...], [...]] (batch промтов)
  ├── max_new_tokens: 200 (макс. токенов для генерации)
  ├── eos_id: tokenizer.eos_token_id (токен остановки)
  └── temperature: 0.7 (контроль случайности)

   ↓

[1] Вычисление длин промтов и общей длины
   ├── prompt_lens = [len(t) for t in prompt_tokens]
   │   → [15, 20, 18, ...]  # Длина каждого промта
   │
   ├── max(prompt_lens) <= model.max_seq_len ?
   │   └── Проверка: промты не превышают лимит контекста (128K)
   │
   └── total_len = min(model.max_seq_len, max_new_tokens + max(prompt_lens))
       → Финальная длина = промт + генерируемые токены

   ↓

[2] Инициализация batch матрицы токенов
   ├── tokens = torch.full((batch_size, total_len), -1, device="cuda")
   │   → Матрица заполнена -1 (padding)
   │
   ├── Копирование промтов в начало каждой строки:
   │   for i, t in enumerate(prompt_tokens):
   │       tokens[i, :len(t)] = torch.tensor(t)
   │
   └── Пример (упрощенно):
       tokens = [
           [1, 234, 567, -1, -1, -1, ...],  # Промт 1 (3 токена) + padding
           [1, 890, 123, 456, -1, -1, ...], # Промт 2 (4 токена) + padding
           [1, 789, -1, -1, -1, -1, ...]    # Промт 3 (2 токена) + padding
       ]

   ↓

[3] Инициализация состояния генерации
   ├── prev_pos = 0  # Позиция предыдущего токена
   ├── finished = [False, False, False, ...]  # Завершилась ли генерация для каждой строки
   └── prompt_mask = tokens != -1  # Маска: True где есть промт, False где padding

   ↓

[4] НАЧАЛО АВТОРЕGRESSИВНОГО ЦИКЛА
    for cur_pos in range(min(prompt_lens), total_len):
   │
   ├─┐ cur_pos указывает на текущую позицию для генерации
   │ │
   │ ↓
   │
   │ [4.1] Forward pass модели
   │ ├── logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)
   │ │
   │ │   Вход в модель:
   │ │   ├── tokens[:, prev_pos:cur_pos] - токены от предыдущей позиции до текущей
   │ │   └── prev_pos - указывает позицию для attention cache (KV cache)
   │ │
   │ │   Внутри model.forward():
   │ │   ┌───────────────────────────────────────────────┐
   │ │   │ [Проход через 61 Transformer слой]            │
   │ │   │                                               │
   │ │   │ Для каждого слоя:                             │
   │ │   │   ├── Multi-head Latent Attention (MLA)       │
   │ │   │   │   └── Использует KV cache для эффективности│
   │ │   │   │                                           │
   │ │   │   ├── Mixture of Experts (MoE)                │
   │ │   │   │   ├── Роутинг к 8 из 256 экспертов       │
   │ │   │   │   └── 37B активных из 671B параметров    │
   │ │   │   │                                           │
   │ │   │   └── Normalization & Residual connections   │
   │ │   │                                               │
   │ │   │ Выход: логиты для следующего токена           │
   │ │   │   shape: (batch_size, vocab_size)            │
   │ │   │   → вероятности для 102400 токенов           │
   │ │   └───────────────────────────────────────────────┘
   │ │
   │ └── logits = [[0.2, -1.5, 0.8, ...],  # Логиты для batch строки 1
   │              [0.5, -0.3, 1.2, ...],  # Логиты для batch строки 2
   │              ...]
   │
   │ ↓
   │
   │ [4.2] Семплирование следующего токена
   │ │
   │ ├── if temperature > 0:
   │ │   └── next_token = sample(logits, temperature)
   │ │       │
   │ │       │ Внутри sample():
   │ │       ├── logits = logits / temperature  # Масштабирование
   │ │       │   → temperature ↑ = более случайно
   │ │       │   → temperature ↓ = более детерминировано
   │ │       │
   │ │       ├── probs = torch.softmax(logits, dim=-1)  # Вероятности
   │ │       │
   │ │       └── return probs.div_(...).argmax(...)  # Gumbel sampling
   │ │
   │ └── else (temperature == 0):
   │     └── next_token = logits.argmax(dim=-1)  # Жадный выбор
   │         → Всегда выбирается наиболее вероятный токен
   │
   │ next_token = [234, 567, 890, ...]  # По одному токену для каждой строки batch
   │
   │ ↓
   │
   │ [4.3] Обработка prompt mask (не перезаписываем промт!)
   │ └── next_token = where(prompt_mask[:, cur_pos], tokens[:, cur_pos], next_token)
   │     → Если cur_pos внутри промта: используем токен из промта
   │     → Иначе: используем сгенерированный токен
   │
   │ ↓
   │
   │ [4.4] Сохранение токена в матрицу
   │ └── tokens[:, cur_pos] = next_token
   │
   │ ↓
   │
   │ [4.5] Проверка условий остановки
   │ ├── finished |= (next_token == eos_id) & (~prompt_mask[:, cur_pos])
   │ │   → Отмечаем строки, где сгенерирован EOS токен (но не внутри промта)
   │ │
   │ ├── prev_pos = cur_pos  # Обновление для следующей итерации
   │ │
   │ └── if finished.all():
   │         break  # Все строки завершили генерацию
   │
   └─┘ КОНЕЦ ИТЕРАЦИИ (переход к следующему cur_pos)

   ↓

[5] КОНЕЦ АВТОРЕGRESSИВНОГО ЦИКЛА

   ↓

[6] Извлечение и обрезка completion tokens
   ├── completion_tokens = []
   │
   └── for i, toks in enumerate(tokens.tolist()):
           ├── toks = toks[prompt_lens[i]:prompt_lens[i]+max_new_tokens]
           │   → Извлечение только сгенерированной части (без промта)
           │
           ├── if eos_id in toks:
           │       toks = toks[:toks.index(eos_id)]
           │   → Обрезка до EOS токена (если есть)
           │
           └── completion_tokens.append(toks)

   Пример результата:
   completion_tokens = [
       [234, 567, 890, 123],           # Ответ на промт 1
       [345, 678, 901, 234, 567],      # Ответ на промт 2
       [456, 789, 012]                 # Ответ на промт 3
   ]

   ↓

Выход: completion_tokens (список списков token IDs)
```

### Детальное описание ключевых компонентов

#### 1. Инициализация tokens матрицы

**Код:** `inference/generate.py:51-59`

```python
prompt_lens = [len(t) for t in prompt_tokens]
total_len = min(model.max_seq_len, max_new_tokens + max(prompt_lens))

# Создание матрицы: (batch_size × total_len), заполненной -1
tokens = torch.full((len(prompt_tokens), total_len), -1, dtype=torch.long, device="cuda")

# Копирование промтов
for i, t in enumerate(prompt_tokens):
    tokens[i, :len(t)] = torch.tensor(t, dtype=torch.long, device="cuda")

# Маска промтов
prompt_mask = tokens != -1
```

**Назначение:**
- `-1` используется как padding (не влияет на генерацию)
- `prompt_mask` отмечает, где находится оригинальный промт
- Позволяет обрабатывать промты разной длины в одном batch

#### 2. Автореgressивная генерация

**Код:** `inference/generate.py:60-71`

```python
prev_pos = 0
finished = torch.tensor([False] * len(prompt_tokens), device="cuda")

for cur_pos in range(min(prompt_lens), total_len):
    # Forward pass модели
    logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)

    # Семплирование
    if temperature > 0:
        next_token = sample(logits, temperature)
    else:
        next_token = logits.argmax(dim=-1)

    # Не перезаписываем промт
    next_token = torch.where(prompt_mask[:, cur_pos], tokens[:, cur_pos], next_token)
    tokens[:, cur_pos] = next_token

    # Проверка EOS
    finished |= torch.logical_and(~prompt_mask[:, cur_pos], next_token == eos_id)
    prev_pos = cur_pos

    if finished.all():
        break
```

**Как работает автореgressия:**

```
Итерация 1 (cur_pos = len(prompt)):
├── Вход в модель: весь промт
├── Выход: логиты для первого токена ответа
└── Генерация: token_1

Итерация 2 (cur_pos = len(prompt) + 1):
├── Вход в модель: новый токен (используется KV cache для промта)
├── Выход: логиты для второго токена ответа
└── Генерация: token_2

Итерация 3 (cur_pos = len(prompt) + 2):
├── Вход в модель: token_2 (KV cache для всего предыдущего)
├── Выход: логиты для третьего токена ответа
└── Генерация: token_3

... продолжается до EOS или max_new_tokens
```

#### 3. Семплирование с temperature

**Код:** `inference/generate.py:14-27`

```python
def sample(logits, temperature: float = 1.0):
    logits = logits / max(temperature, 1e-5)  # Масштабирование
    probs = torch.softmax(logits, dim=-1)     # Преобразование в вероятности
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)
```

**Влияние temperature:**

```python
# Оригинальные логиты: [2.0, 1.0, 0.5]

# temperature = 0.2 (низкая случайность):
logits / 0.2 = [10.0, 5.0, 2.5]
softmax = [0.97, 0.03, 0.00]  # Почти детерминированно

# temperature = 1.0 (стандартная случайность):
logits / 1.0 = [2.0, 1.0, 0.5]
softmax = [0.66, 0.24, 0.10]  # Сбалансированно

# temperature = 2.0 (высокая случайность):
logits / 2.0 = [1.0, 0.5, 0.25]
softmax = [0.46, 0.31, 0.23]  # Более равномерно
```

#### 4. Model Forward Pass (Внутри Transformer)

**Код:** `inference/model.py` (упрощенно)

```python
class Transformer:
    def forward(self, tokens, prev_pos):
        # Embedding
        h = self.tok_embeddings(tokens)

        # 61 Transformer слоёв
        for layer in self.layers:
            # Multi-head Latent Attention (MLA)
            h = layer.attention(h, prev_pos)  # Использует KV cache

            # Mixture of Experts (MoE)
            h = layer.feed_forward_moe(h)     # 8 из 256 экспертов активны

        # Output projection
        logits = self.output(self.norm(h))[:, -1, :]  # Только последний токен

        return logits  # shape: (batch_size, vocab_size)
```

**Оптимизации:**
- **KV Cache**: сохраняет ключи и значения attention для уже обработанных токенов
- **MoE Routing**: динамически выбирает 8 экспертов из 256 для каждого токена
- **FP8 Quantization**: веса хранятся в FP8 для экономии памяти

#### 5. Извлечение completion tokens

**Код:** `inference/generate.py:72-78`

```python
completion_tokens = []
for i, toks in enumerate(tokens.tolist()):
    # Извлечение только сгенерированной части
    toks = toks[prompt_lens[i]:prompt_lens[i]+max_new_tokens]

    # Обрезка до EOS
    if eos_id in toks:
        toks = toks[:toks.index(eos_id)]

    completion_tokens.append(toks)

return completion_tokens
```

**Пример:**
```python
# tokens = [[1, 234, 567, 890, 123, 456, ...]]  # Весь sequence
# prompt_lens[0] = 3  # Первые 3 токена - промт

# Извлечение:
completion = tokens[0][3:3+200]  # Только сгенерированные токены
# → [890, 123, 456, ...]

# Если есть EOS (например, токен 2):
# [890, 123, 2, 789, 012, ...]
#           ↑ EOS
# Результат: [890, 123]  # Обрезано до EOS
```

### Возвращаемые данные

Pipeline 4 возвращает в Pipeline 2 или 3:

```python
completion_tokens = [
    [234, 567, 890, ...],  # Ответ для промта 1
    [345, 678, 901, ...],  # Ответ для промта 2
    ...
]
```

Эти токены затем декодируются обратно в текст с помощью `tokenizer.decode()`.

---

## Заключение

Система DeepSeek-V3 состоит из следующих взаимосвязанных пайплайнов:

1. **Pipeline 1 (Инициализация)**: Загрузка модели, токенизатора, настройка distributed окружения
2. **Pipeline 2 (Интерактивный режим)**: Диалог с сохранением истории, команды `/exit` и `/clear`
3. **Pipeline 3 (Пакетная обработка)**: Независимая обработка множества промтов из файла
4. **Pipeline 4 (Генерация токенов)**: Автореgressивная генерация с использованием Transformer модели

**Ключевые моменты:**

- **Промты форматируются** через `tokenizer.apply_chat_template()`, который добавляет системные инструкции
- **История диалога** поддерживается только в интерактивном режиме (Pipeline 2)
- **Генерация токенов** происходит автореgressивно: один токен за раз, используя предыдущие токены как контекст
- **Temperature** контролирует случайность: 0.0 = детерминированно, >1.0 = более творчески
- **Distributed processing** позволяет запускать модель на множестве GPU/машин

Все промты в конечном итоге проходят через Pipeline 4, который является ядром системы генерации.
