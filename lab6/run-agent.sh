#!/usr/bin/env bash
# Сборка и запуск Java-агента LangChain4j через Docker (без локального Maven)
set -e

cd "$(dirname "$0")"

docker run --rm --network host \
  -v "$PWD":/app -w /app \
  maven:3.9-eclipse-temurin-17 \
  mvn compile exec:java
