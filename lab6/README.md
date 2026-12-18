# Практическая работа №6 — клиент для локальной языковой модели с инструментом fetchURL

Локальный запуск vLLM + Java-клиент (LangChain4j) с tool calling.

## 1. Запуск vLLM (Docker)

В WSL из папки `lab6`:

```bash
bash start-vllm.sh
```

Скрипт удаляет предыдущий контейнер `vllm`, запускает новый в фоновом режиме и ждёт, пока API ответит на `/health`. Логи:

```bash
docker logs -f vllm
```

## 2. Проверка API через curl

```bash
bash check-api.sh
```

Скрипт отправляет `request.json` на `http://localhost:8000/v1/chat/completions` и выводит ответ модели.

## 3. Запуск Java-агента

Из папки `lab6` в WSL:

```bash
bash run-agent.sh
```

Скрипт собирает проект и запускает агента в контейнере `maven:3.9-eclipse-temurin-17` с `--network host`, поэтому локальный Maven не нужен.

Если Maven установлен локально, можно запустить напрямую:

```bash
mvn compile exec:java
```

> В `Main.java` HTTP-клиент явно настроен на HTTP/1.1 (`JdkHttpClient` + `HttpClient.Version.HTTP_1_1`). Без этого LangChain4j 1.0.1 отправляет `Upgrade: h2c`, который vLLM не поддерживает, и запрос падает с `400 ... Field required (body)`.

## 4. Тесты

1. Без тула: What is 2 + 2? Answer briefly.

2. HTML-страница: Fetch https://example.com and describe it.

3. Бинарный файл: Fetch https://httpbin.org/image/png and tell me what is inside.


