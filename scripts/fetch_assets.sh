#!/usr/bin/env bash
# Скачивает тяжёлые ассеты для сборки APK KotikMur.
# Модель и Vosk-модель не хранятся в git (слишком большие).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ASSETS="$ROOT/app/src/main/assets"
MODELS="$ASSETS/models"
VOSK_DIR="$ASSETS/vosk-model-small-ru-0.22"

mkdir -p "$MODELS"

MODEL_FILE="$MODELS/mur-150m-q4_k_m.gguf"
if [ ! -f "$MODEL_FILE" ]; then
  echo "Скачиваю Mur-150M Q4_K_M..."
  # Ссылку можно переопределить переменной MUR_MODEL_URL.
  URL="${MUR_MODEL_URL:-https://librenox.com/assets/mur-150m-q4_k_m.gguf}"
  curl -fL --retry 3 -o "$MODEL_FILE.part" "$URL"
  mv "$MODEL_FILE.part" "$MODEL_FILE"
else
  echo "Модель уже есть: $MODEL_FILE"
fi

if [ ! -d "$VOSK_DIR" ]; then
  echo "Скачиваю Vosk RU 0.22..."
  TMPZIP="$ASSETS/vosk.zip"
  curl -fL --retry 3 -o "$TMPZIP" "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip"
  unzip -q -o "$TMPZIP" -d "$ASSETS"
  rm -f "$TMPZIP"
else
  echo "Vosk уже есть: $VOSK_DIR"
fi

echo "Готово. Теперь: ./gradlew assembleDebug"
