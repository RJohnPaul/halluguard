#!/usr/bin/env bash
set -euo pipefail

cleanup() {
  if [[ -n "${OLLAMA_PID:-}" ]]; then
    kill "$OLLAMA_PID" 2>/dev/null || true
  fi
}

trap cleanup EXIT INT TERM

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is not installed. Install it first: https://ollama.com/download"
  exit 1
fi

ollama serve >/tmp/ollama.log 2>&1 &
OLLAMA_PID=$!

sleep 2

GEN_MODEL="${OLLAMA_GEN_MODEL:-mistral:7b}"
EMBED_MODEL="${OLLAMA_EMBED_MODEL:-mxbai-embed-large}"
NLI_MODEL="${OLLAMA_NLI_MODEL:-phi3:medium}"

echo "Pulling Ollama models: $GEN_MODEL, $EMBED_MODEL, $NLI_MODEL"
ollama pull "$GEN_MODEL"
ollama pull "$EMBED_MODEL"
ollama pull "$NLI_MODEL"

docker compose up --build -d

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

echo "Running. Press Ctrl+C to stop and clean up."

while true; do
  sleep 1
  if ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
    echo "Ollama stopped unexpectedly."
    exit 1
  fi
  if ! docker compose ps --status running >/dev/null 2>&1; then
    echo "Docker stack stopped."
    exit 1
  fi
done
