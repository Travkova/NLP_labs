#!/usr/bin/env bash
# Проверка OpenAI-совместимого API локального vLLM
set -e

cd "$(dirname "$0")"

curl -sS http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d @request.json
echo
