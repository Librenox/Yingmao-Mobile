# Котик Мур — мобильное приложение (Android)

Офлайн-чат с моделью **Mur-150M** от **Librenox** + офлайн-голосовой ввод на русском (Vosk).
Интернет не нужен: модель и распознавание речи работают прямо на телефоне.

## Сборка

Нужно: JDK 17+, Android SDK (platform 35, build-tools 35.0.0, NDK 27.2.12479018), CMake 3.22.1, Gradle 8.9.

```bash
# 1) Ассеты (GGUF-модель и Vosk RU)
bash scripts/fetch_assets.sh

# 2) Сборка debug APK
./gradlew assembleDebug
# -> app/build/outputs/apk/debug/app-debug.apk
```

## Структура

- `app/src/main/java/com/librenox/kotikmur/` — Kotlin-код приложения:
  - `MainActivity.kt` — чат, настройки, история, новый чат;
  - `LlamaBridge.kt` — JNI-обёртка над llama.cpp;
  - `SpeechInput.kt` — абстракция голосового ввода: `VoskSpeechInput` (Apache 2.0) и заглушка `MurSpeechInput` под будущую Mur-ASR;
  - `AppSettings.kt` — настройки температуры, макс. токенов, системного промпта;
  - `PolicyActivity.kt` — политика конфиденциальности и сведения о приложении.
- `app/src/main/cpp/llama_bridge.cpp` — JNI-мост (load / generate / free).
- `app/src/main/cpp/llama.cpp/` — форк llama.cpp с поддержкой архитектуры **mur** (GLA + GQA + PLE), на базе `tandem-mri`.
- `app/src/main/AndroidManifest.xml` — разрешение только `RECORD_AUDIO`, интернет не запрашивается.

## Возможности

- офлайн-чат с системным промптом «Котик Мур»;
- настройки генерации: температура, top_p, макс. токенов, системный промпт;
- история чата на устройстве (до 100 сообщений), новый чат, копирование сообщений;
- голосовой ввод Vosk RU (временно, до выхода собственной Mur-ASR — замена без изменения UI);
- экран политики конфиденциальности и лицензий.

## Лицензии

- Код приложения KotikMur — **MIT** (см. `LICENSE`).
- Модель Mur-150M — лицензия **Mur (Librenox)**: бесплатная коммерция до 500 000 ₽/мес, роялти 1/2/3/4%, маркировка «на основе Kotik Mur», код MIT. Подробности: librenox.com.
- llama.cpp — MIT (см. `app/src/main/cpp/llama.cpp/LICENSE`).
- Vosk — Apache License 2.0.
- AndroidX / Material Components — Apache License 2.0.

## Ограничения

- Текущая сборка — debug, ~183 МБ (модель 121 МБ + Vosk 88 МБ в assets).
- Модель Mur-150M обучена на контексте 1024, может ошибаться; это базовая модель без SFT.
- Планируется: Mur-1B, Mur-ASR, release-сборка и публикация в GitHub Releases.
