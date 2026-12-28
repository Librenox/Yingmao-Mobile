# Котик Мур — мобильное приложение (Android)

Офлайн-чат с моделью **Mur-150M** от **Librenox** + офлайн-голосовой ввод на русском (Vosk) + офлайн-мини-Википедия (RAG).
Интернет не нужен: модель, распознавание речи и поиск по Википедии работают прямо на телефоне.

Текущая версия: **0.3.0** (debug).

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
  - `PolicyActivity.kt` — политика конфиденциальности и сведения о приложении;
  - `WikiSearch.kt` — офлайн-поиск по мини-Википедии (SQLite) для тега `<wiki>запрос</wiki>`;
- `app/src/main/cpp/llama_bridge.cpp` — JNI-мост (load / generate / free).
- `app/src/main/cpp/llama.cpp/` — форк llama.cpp с поддержкой архитектуры **mur** (GLA + GQA + PLE), на базе `tandem-mri`.
- `app/src/main/AndroidManifest.xml` — разрешение только `RECORD_AUDIO`, интернет не запрашивается.

## Возможности

- офлайн-чат с системным промптом «Котик Мур»;
- настройки генерации: температура, top_p, макс. токенов, системный промпт;
- история чата на устройстве (до 100 сообщений), новый чат, копирование сообщений;
- голосовой ввод Vosk RU (временно, до выхода собственной Mur-ASR — замена без изменения UI);
- **Wiki-RAG**: если модель пишет `<wiki>запрос</wiki>`, приложение ищет статью во встроенной офлайн-базе русской Википедии (18 тыс. статей, SQLite, ~75 МБ) и повторно генерирует ответ с «справкой» в промпте;
- офлайн-история чата (до 100 сообщений) и настройки (температура, макс. токенов, системный промпт);
- экран политики конфиденциальности и лицензий.

## Сборка мини-Википедии

`scripts/build_wiki_db.py` собирает `app/src/main/assets/wiki_ru.sqlite` из parquet-дампа `wikimedia/wikipedia` (20231101.ru): 18 000 базовых статей, таблицы `articles` и `terms` с простым стеммингом. Статьи Википедии — CC BY-SA 4.0.

## Лицензии

- Код приложения KotikMur — **MIT** (см. `LICENSE`).
- Модель Mur-150M — лицензия **Mur (Librenox)**: бесплатная коммерция до 500 000 ₽/мес, роялти 1/2/3/4%, маркировка «на основе Kotik Mur», код MIT. Подробности: librenox.com.
- llama.cpp — MIT (см. `app/src/main/cpp/llama.cpp/LICENSE`).
- Vosk — Apache License 2.0.
- Статьи Википедии — CC BY-SA 4.0 (Wikimedia Foundation).
- AndroidX / Material Components — Apache License 2.0.

## Ограничения

- Текущая сборка — debug, ~256 МБ (модель 121 МБ + Vosk 88 МБ + мини-Википедия 75 МБ в assets).
- Модель Mur-150M обучена на контексте 1024, может ошибаться; это базовая модель без SFT.
- Планируется: Mur-1B, Mur-ASR, release-сборка и публикация в GitHub Releases.
