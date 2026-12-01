import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cpu")

# Загрузка модели
model_name = "sberbank-ai/rugpt3large_based_on_gpt2" 
print(f"Загрузка модели '{model_name}'...")

tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
model.eval()

# Целевые слова
target1 = "шпагой"
target2 = "жарко"

# Промпт
prompt = "Был очень знойный день. Солнце пекло нещадно. Однако Д'Артаньян продолжал размахивать на дуэли своей"

# Функция генерации
def generate(
    model, tok, text,
    do_sample=True, max_length=100, repetition_penalty=5.0,
    top_k=5, top_p=0.95, temperature=1,
    num_beams=1,
    no_repeat_ngram_size=3
):
    input_ids = tok.encode(text, return_tensors="pt").to(device)
    print("Источник функции generate:", model.generate.__globals__['__file__'])
    
    out = model.generate(
        input_ids,
        max_length=max_length,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
        top_k=top_k, top_p=top_p, temperature=temperature,
        num_beams=num_beams,
        no_repeat_ngram_size=no_repeat_ngram_size
    )
    return list(map(tok.decode, out))

# Функция проверки порядка слов и словоформ
def check_result(text, t1, t2):
    pos1 = text.find(t1)
    if pos1 == -1:
        return False, "Первое слово не найдено"
    
    pos2 = text.find(t2, pos1 + len(t1))
    if pos2 == -1:
        return False, "Второе слово не найдено или идёт в неправильном порядке"
    
    return True, f"Оба слова найдены: '{t1}' (позиция {pos1}), '{t2}' (позиция {pos2})"

generated = generate(
    model, tokenizer, prompt,
    do_sample=True,
    max_length=151,
    repetition_penalty=1.5,
    top_k=50,
    top_p=0.92,
    temperature=0.8,
    num_beams=1,
    no_repeat_ngram_size=3
)
        
text = generated[0]

print(f"Промпт: '{prompt}'\n")
print("Сгенерированный текст:")
print(text)
print(f"\n{'-'*15}")

success, message = check_result(text, target1, target2)
if success:
    print(f"Успех! {message}")
else:
    print (f"Ошибка! {message}")
