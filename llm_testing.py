"""
Тестирование различных LLM моделей для проверки лабораторных работ
Создано для демонстрации работы с разными промптами и параметрами моделей
"""

import asyncio
import os
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from openai import OpenAI
from file_utils import extract_docx, extract_pdf, extract_txt

# Загрузка переменных окружения
load_dotenv()

OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_KEY:
    print("Добавьте OPENROUTER_API_KEY в .env файл!")
    exit(1)

# OpenRouter клиент
openrouter = OpenAI(
    api_key=OPENROUTER_KEY,
    base_url="https://openrouter.ai/api/v1"
)

# ========================================
# КОНФИГУРАЦИЯ ТЕСТИРУЕМЫХ МОДЕЛЕЙ
# ========================================

# Список бесплатных моделей для тестирования
FREE_MODELS = [
    {
        "name": "Qwen 2.5 72B Instruct",
        "id": "qwen/qwen-2.5-72b-instruct",
        "description": "Крупная модель от Alibaba с хорошим пониманием контекста",
        "max_tokens": 2000
    },
    {
        "name": "Llama 3.3 70B Instruct", 
        "id": "meta-llama/llama-3.3-70b-instruct",
        "description": "Последняя модель от Meta с улучшенными возможностями рассуждения",
        "max_tokens": 1800
    },
    {
        "name": "DeepSeek Coder 6.7B",
        "id": "deepseek/deepseek-coder-6.7b-instruct",
        "description": "Специализированная модель для анализа кода от DeepSeek",
        "max_tokens": 1500
    }
]

# ========================================
# РАЗЛИЧНЫЕ ПРОМПТЫ ДЛЯ ТЕСТИРОВАНИЯ
# ========================================

def get_prompt_variant(variant: str, content: str) -> str:
    """
    Возвращает различные варианты промптов для тестирования
    
    Args:
        variant: Тип промпта ('detailed', 'concise', 'code_focused', 'creative')
        content: Содержимое лабораторной работы
    """
    
    if variant == "detailed":
        # ДЕТАЛЬНЫЙ ПРОМПТ - максимально подробная оценка
        return f"""
Ты - опытный преподаватель информатики. Проведи детальный анализ этой лабораторной работы студента.

СТРУКТУРА АНАЛИЗА:
1. ОБЩАЯ ОЦЕНКА РАБОТЫ
   - Название и цель работы
   - Соответствие заданию
   - Общее впечатление

2. ДЕТАЛЬНАЯ ОЦЕНКА ПО КРИТЕРИЯМ (100 баллов):
   a) Качество кода и алгоритмов (0-30 баллов)
      - Правильность реализации
      - Эффективность алгоритмов
      - Обработка ошибок
   
   b) Полнота решения (0-25 баллов)
      - Выполнение всех требований
      - Тестирование и проверка
      - Граничные случаи
   
   c) Документация и комментарии (0-25 баллов)
      - Описание алгоритмов
      - Комментарии в коде
      - Инструкции по запуску
   
   d) Оформление и структура (0-20 баллов)
      - Читаемость кода
      - Организация файлов
      - Соблюдение стандартов

3. КОНСТРУКТИВНАЯ ОБРАТНАЯ СВЯЗЬ:
   - Сильные стороны работы
   - Конкретные недостатки
   - Рекомендации по улучшению
   - Итоговая оценка

СОДЕРЖИМОЕ РАБОТЫ:
{content}

Будь максимально подробным и конструктивным в своей оценке.
"""

    elif variant == "concise":
        # КРАТКИЙ ПРОМПТ - сжатая оценка
        return f"""
Проверь эту лабораторную работу. Дай краткую оценку по 4 критериям (100 баллов):

1. Код (30 баллов): правильность, эффективность
2. Реализация (30 баллов): полнота, тестирование  
3. Документация (20 баллов): комментарии, описание
4. Оформление (20 баллов): структура, читаемость

РАБОТА:
{content}

Формат ответа:
- Краткое описание работы
- Оценка по критериям
- Главные недостатки
- Итоговая оценка/100
"""

    elif variant == "code_focused":
        # ПРОМПТ С ФОКУСОМ НА КОД - для специализированных моделей
        return f"""
Ты - эксперт по анализу кода. Оцени эту лабораторную работу с точки зрения качества программирования.

ФОКУС НА:
- Архитектура и дизайн кода
- Производительность алгоритмов  
- Безопасность и обработка ошибок
- Соответствие принципам чистого кода
- Тестируемость и модульность

РАБОТА:
{content}

Дай оценку по 100-балльной шкале с акцентом на техническое качество кода.
"""

    elif variant == "creative":
        # КРЕАТИВНЫЙ ПРОМПТ - нестандартный подход
        return f"""
Представь, что ты - наставник студента в IT-компании. Эта лабораторная работа - его первый проект на code review.

Создай review в стиле профессиональной разработки:
- Похвали за хорошие решения
- Укажи на проблемы как на возможности роста
- Дай практические советы для улучшения
- Оцени потенциал студента (1-10)
- Предложи следующие шаги для развития

РАБОТА:
{content}

Будь дружелюбным, но профессиональным наставником.
"""

    else:
        raise ValueError(f"Неизвестный вариант промпта: {variant}")

# ========================================
# ПАРАМЕТРЫ МОДЕЛЕЙ ДЛЯ ТЕСТИРОВАНИЯ
# ========================================

def get_model_parameters(variant: str) -> Dict:
    """
    Возвращает различные наборы параметров для тестирования
    
    Args:
        variant: Тип параметров ('conservative', 'balanced', 'creative')
    """
    
    if variant == "conservative":
        # КОНСЕРВАТИВНЫЕ ПАРАМЕТРЫ - детерминированный ответ
        return {
            "temperature": 0.1,
            "max_tokens": 1500,
            "top_p": 0.9,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0
        }
    
    elif variant == "balanced":
        # СБАЛАНСИРОВАННЫЕ ПАРАМЕТРЫ - стандартные настройки
        return {
            "temperature": 0.3,
            "max_tokens": 1800,
            "top_p": 0.95,
            "frequency_penalty": 0.1,
            "presence_penalty": 0.1
        }
    
    elif variant == "creative":
        # КРЕАТИВНЫЕ ПАРАМЕТРЫ - более разнообразный ответ
        return {
            "temperature": 0.7,
            "max_tokens": 2000,
            "top_p": 0.9,
            "frequency_penalty": 0.2,
            "presence_penalty": 0.2
        }
    
    else:
        raise ValueError(f"Неизвестный вариант параметров: {variant}")

# ========================================
# ОСНОВНАЯ ФУНКЦИЯ ТЕСТИРОВАНИЯ
# ========================================

async def test_model_with_config(
    model: Dict, 
    prompt_variant: str, 
    params_variant: str, 
    content: str
) -> Dict:
    """
    Тестирует модель с определенной конфигурацией
    
    Args:
        model: Конфигурация модели
        prompt_variant: Вариант промпта
        params_variant: Вариант параметров
        content: Содержимое для анализа
    
    Returns:
        Словарь с результатами тестирования
    """
    
    print(f"🧪 Тестирую {model['name']} с промптом '{prompt_variant}' и параметрами '{params_variant}'")
    
    # Получаем промпт и параметры
    prompt = get_prompt_variant(prompt_variant, content)
    params = get_model_parameters(params_variant)
    
    # Адаптируем max_tokens под модель
    params["max_tokens"] = min(params["max_tokens"], model["max_tokens"])
    
    start_time = datetime.now()
    
    try:
        response = openrouter.chat.completions.create(
            model=model["id"],
            messages=[
                {"role": "user", "content": prompt}
            ],
            **params
        )
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        result = {
            "model_name": model["name"],
            "model_id": model["id"],
            "prompt_variant": prompt_variant,
            "params_variant": params_variant,
            "response": response.choices[0].message.content,
            "duration": duration,
            "success": True,
            "tokens_used": response.usage.total_tokens if response.usage else "unknown",
            "parameters": params
        }
        
        print(f"✅ Успешно! Время: {duration:.1f}с, Токенов: {result['tokens_used']}")
        return result
        
    except Exception as e:
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        result = {
            "model_name": model["name"],
            "model_id": model["id"],
            "prompt_variant": prompt_variant,
            "params_variant": params_variant,
            "response": f"Ошибка: {str(e)}",
            "duration": duration,
            "success": False,
            "tokens_used": 0,
            "parameters": params
        }
        
        print(f"❌ Ошибка: {str(e)}")
        return result

async def run_comprehensive_test(sample_content: str) -> List[Dict]:
    """
    Запускает полное тестирование всех моделей с разными конфигурациями
    
    Args:
        sample_content: Пример содержимого лабораторной работы
    
    Returns:
        Список результатов всех тестов
    """
    
    print("🚀 Начинаю комплексное тестирование LLM моделей...")
    print("=" * 60)
    
    all_results = []
    
    # Тестируем каждую модель с разными конфигурациями
    for model in FREE_MODELS:
        print(f"\n📊 Тестирую модель: {model['name']}")
        print(f"📝 Описание: {model['description']}")
        
        # Тестируем с разными промптами и параметрами
        test_configs = [
            ("detailed", "balanced"),      # Детальный промпт + сбалансированные параметры
            ("concise", "conservative"),   # Краткий промпт + консервативные параметры  
            ("code_focused", "balanced"),  # Фокус на код + сбалансированные параметры
        ]
        
        for prompt_var, params_var in test_configs:
            result = await test_model_with_config(
                model, prompt_var, params_var, sample_content
            )
            all_results.append(result)
            
            # Небольшая пауза между запросами
            await asyncio.sleep(1)
    
    print("\n" + "=" * 60)
    print("✅ Тестирование завершено!")
    return all_results

def save_test_results(results: List[Dict], filename: str = "test_results.txt"):
    """
    Сохраняет результаты тестирования в файл
    
    Args:
        results: Список результатов тестирования
        filename: Имя файла для сохранения
    """
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("ТЕСТИРОВАНИЕ LLM МОДЕЛЕЙ ДЛЯ ПРОВЕРКИ ЛАБОРАТОРНЫХ РАБОТ\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Дата проведения: {datetime.now().strftime('%d.%m.%Y %H:%M')}\n")
        f.write(f"Количество тестов: {len(results)}\n")
        f.write(f"Успешных тестов: {sum(1 for r in results if r['success'])}\n")
        f.write(f"Неудачных тестов: {sum(1 for r in results if not r['success'])}\n\n")
        
        # Группируем результаты по моделям
        models = {}
        for result in results:
            model_name = result['model_name']
            if model_name not in models:
                models[model_name] = []
            models[model_name].append(result)
        
        # Выводим результаты по моделям
        for model_name, model_results in models.items():
            f.write(f"\n🤖 МОДЕЛЬ: {model_name}\n")
            f.write("-" * 60 + "\n")
            
            successful_results = [r for r in model_results if r['success']]
            failed_results = [r for r in model_results if not r['success']]
            
            f.write(f"Успешных тестов: {len(successful_results)}/{len(model_results)}\n")
            if failed_results:
                f.write(f"Неудачных тестов: {len(failed_results)}\n")
                for failed in failed_results:
                    f.write(f"  ❌ {failed['prompt_variant']}+{failed['params_variant']}: {failed['response']}\n")
            
            # Показываем успешные результаты
            for i, result in enumerate(successful_results, 1):
                f.write(f"\n📋 ТЕСТ {i}: {result['prompt_variant']} + {result['params_variant']}\n")
                f.write(f"⏱️  Время выполнения: {result['duration']:.1f} секунд\n")
                f.write(f"🎯 Токенов использовано: {result['tokens_used']}\n")
                f.write(f"📊 Параметры: temp={result['parameters']['temperature']}, max_tokens={result['parameters']['max_tokens']}\n")
                f.write(f"📝 Ответ модели:\n{result['response']}\n")
                f.write("-" * 40 + "\n")
    
    print(f"💾 Результаты сохранены в файл: {filename}")

# ========================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# ========================================

async def main():
    """
    Основная функция для запуска тестирования
    """
    
    # Пример содержимого лабораторной работы для тестирования
    sample_lab_work = """
    ЛАБОРАТОРНАЯ РАБОТА №3
    "Реализация алгоритма сортировки пузырьком"
    
    ЦЕЛЬ: Изучить и реализовать алгоритм сортировки пузырьком на языке Python.
    
    ЗАДАНИЕ:
    1. Реализовать функцию bubble_sort(arr)
    2. Добавить подсчет количества сравнений и обменов
    3. Протестировать на массивах разного размера
    4. Сравнить с встроенной сортировкой
    
    КОД:
    def bubble_sort(arr):
        n = len(arr)
        comparisons = 0
        swaps = 0
        
        for i in range(n):
            for j in range(0, n-i-1):
                comparisons += 1
                if arr[j] > arr[j+1]:
                    arr[j], arr[j+1] = arr[j+1], arr[j]
                    swaps += 1
        
        return arr, comparisons, swaps
    
    # Тестирование
    test_array = [64, 34, 25, 12, 22, 11, 90]
    sorted_array, comps, swps = bubble_sort(test_array.copy())
    print(f"Отсортированный массив: {sorted_array}")
    print(f"Сравнений: {comps}, Обменов: {swps}")
    
    # Сравнение со встроенной сортировкой
    import time
    start = time.time()
    builtin_sorted = sorted(test_array)
    builtin_time = time.time() - start
    print(f"Встроенная сортировка: {builtin_sorted}, время: {builtin_time:.6f}с")
    
    ВЫВОДЫ:
    Алгоритм пузырьковой сортировки имеет временную сложность O(n²).
    Для больших массивов встроенная сортировка значительно быстрее.
    """
    
    # Запускаем тестирование
    results = await run_comprehensive_test(sample_lab_work)
    
    # Сохраняем результаты
    save_test_results(results)
    
    # Выводим краткую статистику
    print("\n📊 КРАТКАЯ СТАТИСТИКА:")
    print("=" * 40)
    for result in results:
        if result['success']:
            print(f"✅ {result['model_name']} ({result['prompt_variant']}+{result['params_variant']}): "
                  f"{result['duration']:.1f}с, {result['tokens_used']} токенов")
        else:
            print(f"❌ {result['model_name']} ({result['prompt_variant']}+{result['params_variant']}): ОШИБКА")

if __name__ == "__main__":
    asyncio.run(main())
