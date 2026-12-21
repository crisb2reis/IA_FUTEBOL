#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FRONTEND_DIR="$ROOT_DIR/frontend"
API_HOST="${PITCHVISION_HOST:-127.0.0.1}"
WEB_HOST="${NEXT_HOST:-127.0.0.1}"
# When a port is not set explicitly, a busy default is replaced by the next free one.
API_PORT_EXPLICIT="${PITCHVISION_PORT:-}"
WEB_PORT_EXPLICIT="${NEXT_PORT:-}"
API_PORT="${PITCHVISION_PORT:-8000}"
WEB_PORT="${NEXT_PORT:-3000}"
API_PID=""

# True when something accepts TCP connections on host:port.
port_busy() {
  (exec 3<>"/dev/tcp/$1/$2") 2>/dev/null
}

# True when the PitchVision API answers its health check on host:port.
api_healthy() {
  command -v curl >/dev/null 2>&1 \
    && curl --silent --max-time 2 "http://$1:$2/api/health" | grep -q '"status"[[:space:]]*:[[:space:]]*"ok"'
}

# Prints the first free port from $3 up to $3+10, or nothing when none is free.
next_free_port() {
  local port
  for port in $(seq "$3" $(( $3 + 10 ))); do
    if ! port_busy "$1" "$port"; then
      echo "$port"
      return 0
    fi
  done
  return 1
}

# Describes the process listening on host:port, when lsof is available.
describe_port_owner() {
  if command -v lsof >/dev/null 2>&1; then
    lsof -iTCP:"$1" -sTCP:LISTEN -P -n 2>/dev/null | tail -n +2 | head -n 3 | sed 's/^/    /' || true
  fi
}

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

# --- Escolha das portas -------------------------------------------------------
# A healthy PitchVision API on the port is reused as is.
# Otherwise a busy port is an error only when it was set explicitly; by default the next free port is used.
if api_healthy "$API_HOST" "$API_PORT"; then
  API_REUSE=1
else
  API_REUSE=0
  if port_busy "$API_HOST" "$API_PORT"; then
    if [[ -n "$API_PORT_EXPLICIT" ]]; then
      echo "Erro: a porta da API ${API_PORT} já está em uso por outro processo:" >&2
      describe_port_owner "$API_PORT" >&2
      echo "Escolha outra porta, por exemplo: PITCHVISION_PORT=8010 ./scripts/start.sh" >&2
      exit 1
    fi
    API_PORT="$(next_free_port "$API_HOST" "$API_PORT" "$((API_PORT + 1))")" || {
      echo "Erro: nenhuma porta livre para a API entre $((API_PORT + 1)) e $((API_PORT + 11))." >&2
      exit 1
    }
    echo "Porta 8000 ocupada por outro processo; a API usará a porta ${API_PORT}."
  fi
fi

if port_busy "$WEB_HOST" "$WEB_PORT"; then
  if [[ -n "$WEB_PORT_EXPLICIT" ]]; then
    echo "Erro: a porta do frontend ${WEB_PORT} já está em uso por outro processo:" >&2
    describe_port_owner "$WEB_PORT" >&2
    echo "Escolha outra porta, por exemplo: NEXT_PORT=3010 ./scripts/start.sh" >&2
    exit 1
  fi
  WEB_PORT="$(next_free_port "$WEB_HOST" "$WEB_PORT" "$((WEB_PORT + 1))")" || {
    echo "Erro: nenhuma porta livre para o frontend entre $((WEB_PORT + 1)) e $((WEB_PORT + 11))." >&2
    exit 1
  }
  echo "Porta do frontend ocupada; o frontend usará a porta ${WEB_PORT}."
fi

# The frontend and the API need each other's final addresses, so these are set after the choice.
export NEXT_PUBLIC_API_URL="${NEXT_PUBLIC_API_URL:-http://${API_HOST}:${API_PORT}}"
export PITCHVISION_CORS_ORIGINS="${PITCHVISION_CORS_ORIGINS:-http://${WEB_HOST}:${WEB_PORT},http://localhost:${WEB_PORT}}"

cd "$ROOT_DIR"
if [[ "$API_REUSE" -eq 1 ]]; then
  echo "API já está ativa em http://${API_HOST}:${API_PORT}"
else
  echo "Iniciando API em http://${API_HOST}:${API_PORT}"
  pitchvision serve --host "$API_HOST" --port "$API_PORT" &
  API_PID=$!

  # Wait for the API before opening the frontend; fail early if it exits on startup.
  for attempt in {1..30}; do
    if ! kill -0 "$API_PID" 2>/dev/null; then
      wait "$API_PID" || true
      echo "Erro: a API não iniciou na porta ${API_PORT}. Veja a mensagem do uvicorn acima." >&2
      exit 1
    fi
    if api_healthy "$API_HOST" "$API_PORT"; then
      break
    fi
    sleep 1
  done

  if ! api_healthy "$API_HOST" "$API_PORT"; then
    echo "Erro: a API não respondeu ao health check em 30 segundos." >&2
    exit 1
  fi
fi

echo "Iniciando frontend em http://${WEB_HOST}:${WEB_PORT}"
cd "$FRONTEND_DIR"
npm run dev -- --hostname "$WEB_HOST" --port "$WEB_PORT"
