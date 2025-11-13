# DeepSeek-V3 Prompts & Message Formatting Documentation

## Оглавление
1. [Введение](#введение)
2. [Структура сообщений](#структура-сообщений)
3. [Система Chat Template](#система-chat-template)
4. [Параметры генерации](#параметры-генерации)
5. [Команды интерактивного режима](#команды-интерактивного-режима)

---

## Введение

DeepSeek-V3 - это inference-движок для модели с 671B параметров (37B активных). Система не содержит жестко заданных промтов, вместо этого используется гибкая система форматирования сообщений через токенизатор.

**Важно:** Фактические системные промты и инструкции определяются в токенизаторе модели, который загружается отдельно из Hugging Face. Эта документация описывает, как промты обрабатываются в inference-движке.

---

## Структура сообщений

### Базовая структура

Все сообщения в DeepSeek-V3 следуют единому формату JSON:

```python
{
    "role": "user",      # или "assistant"
    "content": "текст сообщения"
}
```

### Роли сообщений

#### 1. **user** - Сообщения пользователя

**Назначение:** Представляет входные данные от пользователя, вопросы или команды.

**Использование в коде:** `inference/generate.py:139`

```python
messages.append({"role": "user", "content": prompt})
```

**Пример:**
```python
{
    "role": "user",
    "content": "Объясни, что такое квантовая запутанность"
}
```

#### 2. **assistant** - Ответы модели

**Назначение:** Представляет ответы, сгенерированные моделью.

**Использование в коде:** `inference/generate.py:144`

```python
messages.append({"role": "assistant", "content": completion})
```

**Пример:**
```python
{
    "role": "assistant",
    "content": "Квантовая запутанность - это физическое явление..."
}
```

### История диалога

В интерактивном режиме поддерживается история диалога в виде списка сообщений:

**Код:** `inference/generate.py:122-144`

```python
messages = []  # Инициализация пустой истории

# При каждом запросе пользователя:
messages.append({"role": "user", "content": prompt})

# После генерации ответа:
messages.append({"role": "assistant", "content": completion})
```

**Пример диалога:**
```python
messages = [
    {"role": "user", "content": "Привет! Как дела?"},
    {"role": "assistant", "content": "Здравствуйте! Я готов помочь вам. Чем могу быть полезен?"},
    {"role": "user", "content": "Расскажи о Python"},
    {"role": "assistant", "content": "Python - это высокоуровневый язык программирования..."}
]
```

---

## Система Chat Template

### Что такое Chat Template?

Chat Template - это механизм токенизатора, который преобразует структурированные сообщения в формат, понятный модели. Это ключевая часть системы промтов DeepSeek-V3.

### Метод apply_chat_template

**Назначение:** Преобразует список сообщений в последовательность токенов, добавляя необходимые системные промты и форматирование.

**Сигнатура:**
```python
tokenizer.apply_chat_template(
    messages: List[Dict[str, str]],
    add_generation_prompt: bool = True
) -> List[int]
```

**Параметры:**
- `messages` - список словарей с сообщениями в формате `{"role": "...", "content": "..."}`
- `add_generation_prompt` - добавляет ли специальный промт для начала генерации ответа

**Возвращает:** Список токенов (token IDs), готовых для подачи в модель.

### Использование в интерактивном режиме

**Код:** `inference/generate.py:140`

```python
prompt_tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
```

**Назначение:**
- Применяется к полной истории диалога
- Добавляет специальный промт для генерации следующего ответа модели
- Сохраняет контекст всех предыдущих сообщений

**Пример использования:**
```python
# История диалога
messages = [
    {"role": "user", "content": "Привет!"},
    {"role": "assistant", "content": "Здравствуйте!"},
    {"role": "user", "content": "Как твои дела?"}
]

# Преобразование в токены
prompt_tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
# Результат: [1234, 5678, 9012, ...] - последовательность токенов
```

### Использование в пакетном режиме

**Код:** `inference/generate.py:149`

```python
prompt_tokens = [
    tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    for prompt in prompts
]
```

**Назначение:**
- Обрабатывает множество независимых запросов
- Каждый запрос представляет собой один вопрос без истории диалога
- Оптимизировано для batch-обработки

**Пример использования:**
```python
# Список промтов для обработки
prompts = [
    "Что такое Python?",
    "Объясни квантовую физику",
    "Напиши функцию сортировки"
]

# Преобразование каждого в токены
prompt_tokens = [
    tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    for prompt in prompts
]
```

### Где определяется Chat Template?

**Важно:** Сам шаблон форматирования (как именно структурируются сообщения, какие системные промты добавляются) определяется в файлах токенизатора, которые загружаются из Hugging Face:

**Код:** `inference/generate.py:117`

```python
tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
```

**Что загружается:**
- `tokenizer_config.json` - конфигурация токенизатора, включая chat_template
- `tokenizer.json` - правила токенизации
- Специальные токены для начала/конца сообщений
- Системные промты и инструкции

---

## Параметры генерации

Параметры генерации контролируют, как модель создает ответы на промты. Эти параметры не являются частью самих промтов, но критически важны для поведения модели.

### 1. temperature (Температура)

**Назначение:** Контролирует случайность и креативность генерации.

**Тип:** `float`

**Диапазон:** `0.0` - `∞` (практически 0.0 - 2.0)

**Использование в коде:** `inference/generate.py:36, 62-64`

```python
def generate(
    model: Transformer,
    prompt_tokens: List[List[int]],
    max_new_tokens: int,
    eos_id: int,
    temperature: float = 1.0  # Параметр по умолчанию
) -> List[List[int]]:
    # ...
    if temperature > 0:
        next_token = sample(logits, temperature)
    else:
        next_token = logits.argmax(dim=-1)  # Жадный выбор
```

**Функция семплирования:** `inference/generate.py:14-27`

```python
def sample(logits, temperature: float = 1.0):
    """
    Samples a token from the logits using temperature scaling.
    """
    logits = logits / max(temperature, 1e-5)  # Масштабирование логитов
    probs = torch.softmax(logits, dim=-1)     # Преобразование в вероятности
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)
```

**Влияние на генерацию:**

- **temperature = 0.0**: Детерминированная генерация (всегда выбирается наиболее вероятный токен)
  - Подходит для: фактических ответов, кода, математики
  - Пример: "2 + 2 = 4" (всегда одинаковый ответ)

- **temperature = 0.2** (значение по умолчанию в CLI): Низкая случайность
  - Подходит для: точных ответов с минимальной вариативностью
  - Пример использования в README

- **temperature = 0.7**: Средняя случайность
  - Подходит для: сбалансированных диалогов
  - Пример в README для интерактивного режима

- **temperature = 1.0**: Стандартная случайность
  - Подходит для: общих задач

- **temperature > 1.0**: Высокая случайность
  - Подходит для: творческих задач, генерации идей
  - Внимание: может снижать связность текста

**Примеры командной строки:**

```bash
# Низкая температура для точных ответов
torchrun ... generate.py ... --temperature 0.2

# Средняя температура для диалога
torchrun ... generate.py ... --temperature 0.7

# Детерминированная генерация
torchrun ... generate.py ... --temperature 0.0
```

### 2. max_new_tokens (Максимум новых токенов)

**Назначение:** Ограничивает длину генерируемого ответа.

**Тип:** `int`

**Диапазон:** `1` - `model.max_seq_len - prompt_length`

**Использование в коде:** `inference/generate.py:34, 53`

```python
def generate(
    model: Transformer,
    prompt_tokens: List[List[int]],
    max_new_tokens: int,  # Максимум токенов для генерации
    eos_id: int,
    temperature: float = 1.0
) -> List[List[int]]:
    prompt_lens = [len(t) for t in prompt_tokens]
    total_len = min(model.max_seq_len, max_new_tokens + max(prompt_lens))
```

**Влияние на генерацию:**

- **Короткие значения (10-50)**: Краткие ответы
  - Подходит для: коротких вопросов, простых ответов
  - Пример: "Столица Франции - Париж."

- **Средние значения (100-200)**: Стандартные ответы (значение по умолчанию)
  - Подходит для: большинства задач
  - Пример: параграф текста

- **Длинные значения (500-2000)**: Развернутые ответы
  - Подходит для: эссе, длинного кода, детальных объяснений

**Важно:**
- Генерация может остановиться раньше, если модель создаст токен конца последовательности (`eos_token`)
- Ограничивается `model.max_seq_len` (максимальная длина контекста модели - 128K токенов)

**Код обработки:** `inference/generate.py:68-77`

```python
# Остановка при достижении EOS токена
finished |= torch.logical_and(~prompt_mask[:, cur_pos], next_token == eos_id)
prev_pos = cur_pos
if finished.all():
    break

# Обрезка результата до max_new_tokens
completion_tokens = []
for i, toks in enumerate(tokens.tolist()):
    toks = toks[prompt_lens[i]:prompt_lens[i]+max_new_tokens]
    if eos_id in toks:
        toks = toks[:toks.index(eos_id)]  # Обрезка до EOS
    completion_tokens.append(toks)
```

**Примеры командной строки:**

```bash
# Короткие ответы
torchrun ... generate.py ... --max-new-tokens 50

# Стандартные ответы (по умолчанию)
torchrun ... generate.py ... --max-new-tokens 200

# Длинные ответы
torchrun ... generate.py ... --max-new-tokens 1000
```

### 3. eos_token_id (End of Sequence Token)

**Назначение:** Специальный токен, обозначающий конец генерации.

**Тип:** `int`

**Использование в коде:** `inference/generate.py:141, 150`

```python
# Получение EOS токена из токенизатора
completion_tokens = generate(
    model,
    [prompt_tokens],
    max_new_tokens,
    tokenizer.eos_token_id,  # EOS токен из токенизатора
    temperature
)
```

**Влияние на генерацию:**
- Когда модель генерирует этот токен, генерация немедленно останавливается
- Позволяет модели самой решать, когда ответ завершен
- Работает независимо от `max_new_tokens`

### Значения по умолчанию

**Определены в:** `inference/generate.py:176-182`

```python
parser = ArgumentParser()
parser.add_argument("--max-new-tokens", type=int, default=200)
parser.add_argument("--temperature", type=float, default=0.2)
```

**Значения по умолчанию:**
- `max_new_tokens`: **200**
- `temperature`: **0.2**

---

## Команды интерактивного режима

В интерактивном режиме пользователь может вводить специальные команды для управления системой. Эти команды являются своего рода "мета-промтами" для управления состоянием диалога.

### Активация интерактивного режима

**Командная строка:**
```bash
torchrun --nnodes 2 --nproc-per-node 8 --node-rank $RANK --master-addr $ADDR \
    generate.py \
    --ckpt-path /path/to/DeepSeek-V3-Demo \
    --config configs/config_671B.json \
    --interactive \  # Флаг для активации интерактивного режима
    --temperature 0.7 \
    --max-new-tokens 200
```

### 1. /exit - Выход из программы

**Назначение:** Завершает работу интерактивного режима.

**Использование в коде:** `inference/generate.py:134-135`

```python
if prompt == "/exit":
    break
```

**Использование:**
```
>>> /exit
# Программа завершается
```

**Поведение:**
- Немедленно завершает цикл интерактивного режима
- Не сохраняет историю диалога
- Корректно завершает работу distributed процессов

### 2. /clear - Очистка истории диалога

**Назначение:** Удаляет всю историю диалога, начиная новый контекст.

**Использование в коде:** `inference/generate.py:136-138`

```python
elif prompt == "/clear":
    messages.clear()
    continue
```

**Использование:**
```
>>> Привет! Как дела?
Здравствуйте! Я готов помочь вам.

>>> Расскажи о Python
Python - это высокоуровневый язык программирования...

>>> /clear
# История очищена

>>> Привет!
# Модель не помнит предыдущие сообщения
Здравствуйте! Чем могу помочь?
```

**Поведение:**
- Полностью очищает массив `messages = []`
- Следующий запрос будет обработан без контекста предыдущих сообщений
- Полезно для:
  - Начала новой темы
  - Освобождения памяти при длинном диалоге
  - Сброса контекста при переходе к несвязанным задачам

**Когда использовать:**
- Когда диалог становится слишком длинным (приближается к лимиту контекста)
- При переходе к совершенно другой теме
- Если модель "запуталась" в контексте

### 3. Обычный ввод - Запрос к модели

**Назначение:** Любой текст, не являющийся командой, обрабатывается как промт для модели.

**Использование в коде:** `inference/generate.py:139-144`

```python
messages.append({"role": "user", "content": prompt})
prompt_tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
completion_tokens = generate(model, [prompt_tokens], max_new_tokens, tokenizer.eos_token_id, temperature)
completion = tokenizer.decode(completion_tokens[0], skip_special_tokens=True)
print(completion)
messages.append({"role": "assistant", "content": completion})
```

**Пример сессии:**
```
>>> Что такое квантовая запутанность?
Квантовая запутанность - это физическое явление...

>>> Можешь привести пример?
Конечно! Представьте две частицы...

>>> /clear

>>> Напиши функцию для сортировки массива
Вот функция для сортировки массива:
```python
def sort_array(arr):
    return sorted(arr)
```

>>> /exit
```

### Примечания по командам

**Важные особенности:**

1. **Команды регистрозависимы**: `/EXIT` не сработает, только `/exit`
2. **Команды проверяются до обработки промтов**: Код сначала проверяет специальные команды
3. **Нет других встроенных команд**: Только `/exit` и `/clear` предопределены
4. **Распределенная обработка**: В multi-node режиме команды корректно синхронизируются между процессами

**Код синхронизации в multi-node режиме:** `inference/generate.py:124-133`

```python
if world_size == 1:
    prompt = input(">>> ")
elif rank == 0:
    prompt = input(">>> ")
    objects = [prompt]
    dist.broadcast_object_list(objects, 0)  # Отправка команды всем процессам
else:
    objects = [None]
    dist.broadcast_object_list(objects, 0)  # Получение команды от rank 0
    prompt = objects[0]
```

---

## Заключение

DeepSeek-V3 использует гибкую систему обработки промтов через токенизатор, где:

1. **Структура сообщений** стандартизирована как JSON с полями `role` и `content`
2. **Chat Template** автоматически форматирует промты для модели
3. **Параметры генерации** контролируют поведение модели
4. **Команды интерактивного режима** обеспечивают управление состоянием диалога

Фактические системные промты и инструкции определяются в файлах токенизатора, загружаемых из Hugging Face, что позволяет гибко адаптировать поведение модели без изменения кода inference-движка.

### Дополнительные ресурсы

- **Технический отчет**: https://arxiv.org/pdf/2412.19437
- **Hugging Face модели**: https://huggingface.co/deepseek-ai
- **Chat API**: https://platform.deepseek.com/
- **Веб-интерфейс**: https://chat.deepseek.com/
