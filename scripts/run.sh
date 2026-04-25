#!/usr/bin/env bash
set -euo pipefail

GEN_MODEL="${OLLAMA_GEN_MODEL:-mistral:7b}"
EMBED_MODEL="${OLLAMA_EMBED_MODEL:-mxbai-embed-large}"
NLI_MODEL="${OLLAMA_NLI_MODEL:-phi3:medium}"

echo "Starting Docker services..."
docker compose up --build -d db ollama api frontend

echo "Waiting for Ollama container to be ready..."
for i in $(seq 1 30); do
  if docker compose exec -T ollama ollama list >/dev/null 2>&1; then
    echo "Ollama ready."
    break
  fi
  echo "  Ollama not ready yet ($i/30)..."
  sleep 2
done

echo "Pulling Ollama models in Docker: $GEN_MODEL, $EMBED_MODEL, $NLI_MODEL"
docker compose exec -T ollama ollama pull "$GEN_MODEL"
docker compose exec -T ollama ollama pull "$EMBED_MODEL"
docker compose exec -T ollama ollama pull "$NLI_MODEL"

echo "Waiting for DB to be ready..."
for i in $(seq 1 20); do
  if docker compose exec db pg_isready -U app -d hallu >/dev/null 2>&1; then
    echo "DB ready."
    break
  fi
  echo "  DB not ready yet ($i/20)..."
  sleep 3
done

docker compose exec api python scripts/seed.py && echo "Seed complete." || echo "Seed failed — check 'docker compose logs api'"

echo "Running in Docker. Use 'docker compose down' to stop."
