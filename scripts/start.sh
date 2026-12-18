#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FRONTEND_DIR="$ROOT_DIR/frontend"
API_HOST="${PITCHVISION_HOST:-127.0.0.1}"
API_PORT="${PITCHVISION_PORT:-8000}"
WEB_HOST="${NEXT_HOST:-127.0.0.1}"
WEB_PORT="${NEXT_PORT:-3000}"
API_PID=""
export NEXT_PUBLIC_API_URL="${NEXT_PUBLIC_API_URL:-http://${API_HOST}:${API_PORT}}"
export PITCHVISION_CORS_ORIGINS="${PITCHVISION_CORS_ORIGINS:-http://${WEB_HOST}:${WEB_PORT},http://localhost:${WEB_PORT}}"

cleanup() {
  if [[ -n "$API_PID" ]] && kill -0 "$API_PID" 2>/dev/null; then
    kill "$API_PID" 2>/dev/null || true
    wait "$API_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # Use the project environment when available, without requiring global installs.
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi

if ! command -v pitchvision >/dev/null 2>&1; then
  echo "Erro: comando 'pitchvision' não encontrado. Instale o projeto com: pip install -e '.[api]'" >&2
  exit 1
fi
if ! command -v npm >/dev/null 2>&1; then
  echo "Erro: npm não encontrado. Instale Node.js e npm para iniciar o frontend." >&2
  exit 1
fi
if [[ ! -d "$FRONTEND_DIR/node_modules" ]]; then
  echo "Erro: dependências do frontend não encontradas. Execute 'npm install' em frontend/." >&2
  exit 1
fi

cd "$ROOT_DIR"
if command -v curl >/dev/null 2>&1 && curl --silent --fail "http://${API_HOST}:${API_PORT}/api/health" | grep -q '"status"[[:space:]]*:[[:space:]]*"ok"'; then
  echo "API já está ativa em http://${API_HOST}:${API_PORT}"
else
  echo "Iniciando API em http://${API_HOST}:${API_PORT}"
  pitchvision serve --host "$API_HOST" --port "$API_PORT" &
  API_PID=$!

  # Wait for the API before opening the frontend; fail early if it exits on startup.
  for attempt in {1..30}; do
    if ! kill -0 "$API_PID" 2>/dev/null; then
      wait "$API_PID" || true
      echo "Erro: a API não iniciou. Verifique se a porta ${API_PORT} está livre." >&2
      exit 1
    fi
    if command -v curl >/dev/null 2>&1 && curl --silent --fail "http://${API_HOST}:${API_PORT}/api/health" | grep -q '"status"[[:space:]]*:[[:space:]]*"ok"'; then
      break
    fi
    sleep 1
  done

  if command -v curl >/dev/null 2>&1 && ! curl --silent --fail "http://${API_HOST}:${API_PORT}/api/health" | grep -q '"status"[[:space:]]*:[[:space:]]*"ok"'; then
    echo "Erro: a API não respondeu ao health check em 30 segundos." >&2
    exit 1
  fi
fi

echo "Iniciando frontend em http://${WEB_HOST}:${WEB_PORT}"
cd "$FRONTEND_DIR"
npm run dev -- --hostname "$WEB_HOST" --port "$WEB_PORT"
