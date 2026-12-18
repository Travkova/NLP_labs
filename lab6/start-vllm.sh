#!/usr/bin/env bash
# Запуск локального vLLM в CPU-режиме (OpenAI-совместимый API на :8000)
set -e

docker rm -f vllm 2>/dev/null || true

docker run -d --rm --name vllm \
  --shm-size=1g \
  -p 8000:8000 \
  -v hf-cache:/root/.cache/huggingface \
  -e VLLM_CPU_KVCACHE_SPACE=1 \
  vllm/vllm-openai-cpu:latest \
  Qwen/Qwen2.5-0.5B-Instruct \
  --max-model-len 1024 \
  --max-num-seqs 1 \
  --enforce-eager \
  --enable-auto-tool-choice \
  --tool-call-parser hermes

echo "vLLM запущен. Ожидание готовности API..."
for i in $(seq 1 120); do
  if curl -sf http://localhost:8000/health >/dev/null 2>&1; then
    echo "API готов: http://localhost:8000/v1"
    echo "Логи: docker logs -f vllm"
    exit 0
  fi
  sleep 5
done

echo "Таймаут ожидания vLLM. Последние строки лога:" >&2
docker logs --tail 50 vllm >&2
exit 1
