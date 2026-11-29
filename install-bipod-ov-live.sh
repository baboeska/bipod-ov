#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/bipod-live}"
DATA_DIR="${DATA_DIR:-/var/lib/bipod-live}"
SERVICE_USER="${SERVICE_USER:-bipod}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "==> Installing Bipod Live v4.1 to ${APP_DIR}"

if [[ $EUID -ne 0 ]]; then
  echo "Please run as root (e.g. sudo ./install-bipod-live.sh)" >&2
  exit 1
fi

if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
  useradd --system --home-dir "${DATA_DIR}" --shell /usr/sbin/nologin "${SERVICE_USER}"
  echo "==> Created system user: ${SERVICE_USER}"
fi

# Add service user to video group if available (for local /dev/video* cameras)
if getent group video >/dev/null 2>&1; then
  usermod -aG video "${SERVICE_USER}" || true
fi

mkdir -p "${APP_DIR}" "${APP_DIR}/models" "${DATA_DIR}/Bipod_Events"

cp -f bipod-live.py "${APP_DIR}/bipod-ov-live.py"
cp -f test-bipod-live.py "${APP_DIR}/test-bipod-ov-live.py"
chmod 0755 "${APP_DIR}/bipod-live.py" "${APP_DIR}/test-bipod-live.py"

if [[ ! -f "${APP_DIR}/bipod-live-config.yaml" ]]; then
  cp -f bipod-live-config.yaml "${APP_DIR}/bipod-ov-live-config.yaml"
  sed -i "s|output_dir: .*|output_dir: "${DATA_DIR}/Bipod_Events"|" "${APP_DIR}/bipod-ov-live-config.yaml"
  echo "==> Installed default config at ${APP_DIR}/bipod-ov-live-config.yaml"
else
  echo "==> Existing ${APP_DIR}/bipod-ov-live-config.yaml preserved"
fi

if [[ ! -d "${APP_DIR}/venv" ]]; then
  "${PYTHON_BIN}" -m venv "${APP_DIR}/venv"
fi

"${APP_DIR}/venv/bin/pip" install --upgrade pip wheel
"${APP_DIR}/venv/bin/pip" install   "ultralytics>=8.3.0"   "openvino>=2024.0.0"   "supervision>=0.23.0"   "trackers"   "opencv-python-headless>=4.9.0"   "numpy>=1.26.0"   "PyYAML>=6.0"   "psutil>=5.9.0"

chown -R "${SERVICE_USER}:${SERVICE_USER}" "${APP_DIR}" "${DATA_DIR}"
chmod 0750 "${APP_DIR}" "${DATA_DIR}"

if command -v systemctl >/dev/null 2>&1 && [[ -d /etc/systemd/system ]]; then
  cp -f bipod-live.service /etc/systemd/system/bipod-ov-live.service
  systemctl daemon-reload
  echo "==> Installed systemd unit: bipod-live.service"
fi

echo "==> Running built-in self-test..."
sudo -u "${SERVICE_USER}" "${APP_DIR}/venv/bin/python" "${APP_DIR}/bipod-ov-live.py" --self-test

echo ""
echo "Installation complete!"
echo "Next steps:"
echo "  1. Place your YOLO/OpenVINO model in ${APP_DIR}/models/"
echo "  2. Edit ${APP_DIR}/bipod-live-config.yaml"
echo "  3. Validate: sudo -u ${SERVICE_USER} ${APP_DIR}/venv/bin/python ${APP_DIR}/bipod-ov-live.py -c ${APP_DIR}/bipod-ov-live-config.yaml --check-config"
echo "  4. Enable & start: sudo systemctl enable --now bipod-ov-live.service"
