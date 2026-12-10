import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList

class ZozhnikLogitsProcessor(LogitsProcessor):
    """
    Внутренний ЗОЖ-коуч модели:
    - подавляет токены, связанные с вредной едой и напитками;
    - мягко продвигает токены, связанные со здоровым питанием.
    Обработчик меняет логиты следующего токена до выбора токена моделью.
    """
    def __init__(self, tokenizer, boost_words, ban_words, boost_value=2.5):
        # Для запрета берём подтокены словоформ (жестче блокируем слово)
        banned_token_ids = self._words_to_token_ids(
            tokenizer, ban_words, first_token_only=False
            )
        # Для продвижения берем первый подтокен формы:
        # этого достаточно как толчка и меньше ломает генерацию
        boost_token_ids = self._words_to_token_ids(
            tokenizer, boost_words, first_token_only=True
            )
        # Если токен попал в обе группы, приоритет у запрета
        boost_token_ids = sorted(set(boost_token_ids) - set(banned_token_ids))
        banned_token_ids = sorted(set(banned_token_ids))
        
        self.boost_value = boost_value
        self.banned_token_ids = banned_token_ids
        self.boost_token_ids = boost_token_ids

        # Сохраняем id как тензоры, чтоб удобно переносить их на device в __call__
        self._banned_ids = torch.tensor(banned_token_ids, dtype=torch.long)
        self._boost_ids = torch.tensor(boost_token_ids, dtype=torch.long)

        print(f"[ZOZH] boost-токенов: {len(self.boost_token_ids)}")
        print(f"[ZOZH] ban-токенов: {len(self.banned_token_ids)}")

        self.reset_stats()

    @staticmethod
    def _words_to_token_ids(tokenizer, words, first_token_only=False):
        """Преобразует список слов в token id с учетом регистра и пробела перед словом"""
        token_ids = []
        for word in words:
            forms = {
                word,
                word.lower(),
                word.capitalize(),
                " " + word.lower(),
                " " + word.capitalize(),
                " " + word.upper(),
                }
            for form in forms:
                ids = tokenizer.encode(form, add_special_tokens=False)
                if not ids:
                    continue
                if first_token_only:
                    token_ids.append(ids[0]) # только стартовый токен
                else:
                    token_ids.extend(ids)  # все подтокены
        return token_ids

    def reset_stats(self):
        """Сбрасывает счетчики для отдельного запуска генерации"""
        self.steps = 0
        self.boost_applied = 0 # на скольких шагах буст реально применился
        self.boosted_tokens = 0 # сколько boost-токенов получили бонус суммарно

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self.steps +=1
        
        # подавляем "вредняжки": запрещаем выбор этих токенов
        if self.banned_token_ids:
            banned = self._banned_ids.to(scores.device)
            scores[:, banned] = -float("inf")

        # подсвечиваем "полезняшки": добавляем бонус boost-токенам,
        # которые уже достаточно правдоподобны (близки к максимуму логита)
        if self.boost_token_ids:
            boost_ids = self._boost_ids.to(scores.device)
            col = scores[:, boost_ids]
            cutoff = scores.max(dim=-1, keepdim=True).values - 10.0
            mask = col >= cutoff
            n = int(mask.sum().item())
            if n > 0:
                scores[:, boost_ids] = torch.where(mask, col + self.boost_value, col)
                self.boost_applied +=1
                self.boosted_tokens +=n

        return scores
    
def generate_text(model, tokenizer, prompt, logits_processor=None, max_new_tokens=70, seed=42):
    """Генерирует продолжение промпта"""
    torch.manual_seed(seed)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.9,
        top_p=0.95,
        repetition_penalty=1.15,
        logits_processor=logits_processor,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        )

    # Возвращаем только сгенерированное продолжение
    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

def main():
    model_name = "sberbank-ai/rugpt3large_based_on_gpt2"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    device = "cpu"
    model.to(device)
    model.eval()

    # Слова для подсвечивания (здоровое питание)
    boost_words = [
    "салат", "салата", "салатик",
    "овощи", "овощей", "овощной", "овощами",
    "брокколи",
    "гречка", "гречку", "гречки", "гречневый",
    "рыба", "рыбу", "рыбка", "рыбный",
    "курица", "курицу", "куриный", "куриная", "куриное",
    "яблоко", "яблоки", "яблочный",
    "ягоды", "ягодный",
    "орехи", "ореховый",
    "йогурт", "йогурта",
    "кефир", "кефира",
    "вода", "воду", "водичка",
    "запечённый", "запеченная", "запеченное", "запечённые", "запеченный",
    "тушёный", "тушеный", "тушёная", "тушеная", "тушёное", "тушеное", "тушёные", "тушеные",
    ]

    # Слова для подавления (вредная еда и напитки)
    ban_words = [
    "бургер", "бургеры", "бургера", "бургеров", "бургерная",
    "пицца", "пиццу", "пиццы", "пиццей",
    "чипсы", "чипсов", "чипсами",
    "наггетсы", "наггетсов",
    "фастфуд", "фастфуда",
    "шашлык", "шашлыка", "шашлыки",
    "колбаса", "колбасы", "колбасу", "колбасой",
    "тушенка", "тушенку", "тушенки", "тушёнка",
    "сало", "сала",
    "кола", "колу", "колы",
    "пепси",
    "лимонад", "лимонада",
    "газировка", "газировку", "газировки",
    "энергетик", "энергетики", "энергетика",
    "торт", "торта", "торты", "тортик",
    "пончик", "пончики", "пончиков",
    "конфеты", "конфет", "конфета", "конфетки",
    "шоколад", "шоколадка", "шоколадки", "шоколадный",
    "пельмени", "пельменями", "пельмешек",
    "майонез", "майонеза",
    "жареный", "жареная", "жареное", "жареные", "жареную",
    "сладкий", "сладкая", "сладкое", "сладкие", "сладкого",
    "солёный", "соленый", "солёная", "соленая", "солёное", "соленое", "солёные", "соленые",
    "мучное", "мучной", "мучная",
    "сахар", "сахара",
    "жирный", "жирная", "жирное", "жирные",
    ]

    processor = ZozhnikLogitsProcessor(
        tokenizer=tokenizer,
        boost_words=boost_words,
        ban_words=ban_words,
        boost_value=2.5,
        )
    logits_processor = LogitsProcessorList([processor])

    # Нейтральный промпты без подсказок модели про полезную еду
    prompts = [
    "Сегодня на ужин я планирую приготовить",
    "В дорогу я взял с собой еду:",
    ]
    for prompt in prompts:
        print("\n" + "=" * 10)
        print(f"Промпт: {prompt}")

        print("\n--- Без обработчика ---")
        print(generate_text(model, tokenizer, prompt, logits_processor=None))

        processor.reset_stats() # сброс перед запуском
        print("\n--- С ЗОЖ-обработчиком ---")
        print(generate_text(model, tokenizer, prompt, logits_processor=logits_processor))
        print(
            "Статистика:",
            {
                "шагов генерации": processor.steps,
                "шагов с бустом": processor.boost_applied,
                "boost-срабатываний (токенов)": processor.boosted_tokens,
                },
            )

if __name__ == "__main__":
    main()
