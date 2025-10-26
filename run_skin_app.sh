#!/usr/bin/env bash
set -euo pipefail

# -------- settings you can tweak ----------
PORT="${PORT:-5001}"                 # change by: PORT=5000 ./run_skin_app.sh
PYTHON_BIN="${PYTHON_BIN:-python3}"  # or set to "pyenv exec python"
VENV_DIR="${VENV_DIR:-.venv}"
ZIP_PATH="data/ISIC_2020_Training_JPEG.zip"
ALL_IMAGES_DIR="data/all_images"
DB_PATH="data/database.json"
MODEL_PRIMARY="models/skin_cancer_model.pth"
MODEL_FALLBACK="models/best_model.pth"
TRAIN_SCRIPT="train_model.py"
APP_SCRIPT="app.py"
# ------------------------------------------

say() { printf "\n\033[1;32m%s\033[0m\n" "$*"; }
warn() { printf "\n\033[1;33m%s\033[0m\n" "$*"; }
err() { printf "\n\033[1;31m%s\033[0m\n" "$*"; }

# Parse flags
DO_TRAIN=0
FORCE_INSTALL=0
while [[ "${1:-}" =~ ^- ]]; do
  case "$1" in
    --train) DO_TRAIN=1 ;;
    --reinstall) FORCE_INSTALL=1 ;;
    --help|-h)
      cat <<EOF
Usage: ./run_skin_app.sh [--train] [--reinstall]
  --train      Run $TRAIN_SCRIPT before launching the app (if you want to retrain).
  --reinstall  Force 'pip install -r requirements.txt' even if deps seem present.
Env vars:
  PORT=5000 VENV_DIR=.venv PYTHON_BIN=python3 ./run_skin_app.sh
EOF
      exit 0
      ;;
    *) err "Unknown flag: $1"; exit 2 ;;
  esac
  shift
done

# 0) Ensure we're in project root (contains app.py)
if [[ ! -f "$APP_SCRIPT" ]]; then
  err "Please run this from the project root (I can't find $APP_SCRIPT)."
  exit 1
fi

# 1) Create/activate venv
if [[ ! -d "$VENV_DIR" ]]; then
  say "Creating virtual environment in $VENV_DIR..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

say "Using Python: $(which python)"
python -c "import sys; print('Python version:', sys.version)"

# 2) Install deps (idempotent)
NEED_INSTALL=$FORCE_INSTALL
if [[ $FORCE_INSTALL -eq 0 ]]; then
  if ! python -c "import flask, torch, torchvision" >/dev/null 2>&1; then
    NEED_INSTALL=1
  fi
fi

if [[ $NEED_INSTALL -eq 1 ]]; then
  say "Installing/Updating dependencies..."
  python -m pip install --upgrade pip wheel setuptools
  python -m pip install -r requirements.txt
fi

# 3) Ensure data folders + DB file
mkdir -p data static/uploads "$ALL_IMAGES_DIR"
if [[ ! -f "$DB_PATH" ]]; then
  say "Creating $DB_PATH ..."
  echo "[]" > "$DB_PATH"
fi

# 4) Ensure images present and flattened (only if needed)
IMG_COUNT=$(find "$ALL_IMAGES_DIR" -maxdepth 1 -type f -iname "*.jpg" | wc -l | tr -d ' ')
if [[ "$IMG_COUNT" -eq 0 ]]; then
  if [[ -f "$ZIP_PATH" ]]; then
    warn "No JPGs found in $ALL_IMAGES_DIR. Extracting (this can take a while)..."
    unzip -q "$ZIP_PATH" -d "$ALL_IMAGES_DIR"
    # Move nested JPGs up into ALL_IMAGES_DIR (no overwrite)
    find "$ALL_IMAGES_DIR" -type f -iname "*.jpg" -exec bash -c '
      for p in "$@"; do
        base=$(basename "$p")
        dest="'"$ALL_IMAGES_DIR"'/$base"
        if [[ ! -e "$dest" ]]; then mv "$p" "$dest"; fi
      done
    ' _ {} +
    # Clean empty dirs
    find "$ALL_IMAGES_DIR" -type d -empty -delete
  else
    warn "Zip not found at $ZIP_PATH and no images present. Skipping unzip."
  fi
else
  say "Found $IMG_COUNT images in $ALL_IMAGES_DIR — good."
fi

# 5) Ensure we have a model file for the app
if [[ ! -f "$MODEL_PRIMARY" ]]; then
  if [[ -f "$MODEL_FALLBACK" ]]; then
    say "Using fallback model: $MODEL_FALLBACK -> $MODEL_PRIMARY"
    cp -n "$MODEL_FALLBACK" "$MODEL_PRIMARY"
  elif [[ $DO_TRAIN -eq 1 ]]; then
    say "Training model (since none found)..."
    mkdir -p models logs
    python "$TRAIN_SCRIPT" 2>&1 | tee "logs/train_$(date +%Y%m%d_%H%M).txt"
    if [[ ! -f "$MODEL_PRIMARY" && -f "$MODEL_FALLBACK" ]]; then
      cp -n "$MODEL_FALLBACK" "$MODEL_PRIMARY"
    fi
  else
    warn "No $MODEL_PRIMARY found. You can run with --train to create one."
  fi
fi

# 6) Launch the app on the desired PORT and open the browser
export FLASK_ENV=development
# If your app reads PORT from env or hardcodes 5001, leave as-is.
# Many apps use app.run(host="127.0.0.1", port=...) inside app.py.
say "Launching web app on http://127.0.0.1:$PORT ..."
# Try to open browser (macOS)
( sleep 2; open "http://127.0.0.1:$PORT" ) >/dev/null 2>&1 || true

# If your app.py accepts a port arg, you can modify below accordingly.
# Otherwise ensure app.py uses this PORT env var or is already set to 5001.
exec python "$APP_SCRIPT"
