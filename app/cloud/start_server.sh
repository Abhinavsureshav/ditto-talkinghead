#!/usr/bin/env bash
# Launch the Ditto FastAPI GPU backend and a Cloudflare Quick Tunnel (429-retry safe).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

pkill -f "uvicorn app.server.main:app" || true
pkill -f "cloudflared tunnel" || true
sleep 1

if [ -f "${REPO_ROOT}/app/cloud/env_vars.sh" ]; then
    set -a
    # shellcheck source=/dev/null
    source "${REPO_ROOT}/app/cloud/env_vars.sh"
    set +a
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
PY="${DITTO_PYTHON:-/opt/ditto_env/bin/python}"
PORT="${DITTO_PORT:-8000}"

setsid -f "${PY}" -m uvicorn app.server.main:app --host 127.0.0.1 --port "${PORT}" </dev/null >/tmp/ditto_server.log 2>&1

DITTO_PORT="${PORT}" "${PY}" - <<'PY'
import json, os, time, urllib.request
from pathlib import Path

url = f"http://127.0.0.1:{os.environ['DITTO_PORT']}/health"
for _ in range(60):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            d = json.loads(r.read().decode())
            if d.get("sdk_ready"):
                print("Server ready:", json.dumps(d))
                raise SystemExit(0)
    except Exception:
        pass
    time.sleep(1)

print(Path("/tmp/ditto_server.log").read_text(errors="replace"))
raise SystemExit("Uvicorn server failed to initialize")
PY

for attempt in 1 2 3; do
    rm -f /tmp/cloudflared.log
    setsid -f /usr/local/bin/cloudflared tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate </dev/null >/tmp/cloudflared.log 2>&1
    for _ in $(seq 1 20); do
        URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /tmp/cloudflared.log 2>/dev/null | head -n1 || true)
        if [ -n "${URL}" ]; then
            echo ""
            echo "========================================================"
            echo "CLOUD BACKEND URL : ${URL}"
            echo "OPEN LOCAL UI     : http://127.0.0.1:8080/?backend=${URL}"
            echo "DIRECT REMOTE UI  : ${URL}"
            echo "========================================================"
            exit 0
        fi
        if grep -q "429" /tmp/cloudflared.log 2>/dev/null; then
            echo "Attempt ${attempt} hit 429 rate limit, retrying in 5s..."
            pkill -f "cloudflared tunnel" || true
            sleep 5
            break
        fi
        sleep 1
    done
done

cat /tmp/cloudflared.log || true
exit 1
