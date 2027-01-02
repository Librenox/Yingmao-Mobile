# Yingmao-Mobile — архитектура Android-приложения

«Теневой кот Мобайл» — офлайн-чат с моделями **Котик Мур** (`.mur`, MurPack) через движок **Yingmao**
(«Теневой кот»), офлайн-голосовой ввод (Vosk RU) и офлайн-мини-Википедия (RAG).
Схема построена по фактическим исходникам: `app/src/main/java/com/librenox/kotikmur/*.kt`,
`app/src/main/cpp/mur_bridge.cpp`, `app/src/main/cpp/yingmao/`, `app/src/main/assets/`,
`app/src/main/res/layout/`, `AndroidManifest.xml`. Приложение не запрашивает доступ в интернет.

## Схема приложения

```mermaid
flowchart TD
    subgraph UI["UI (Android Views / Kotlin)"]
        A1["MainActivity<br/>чат, список чатов, меню,<br/>выбор и импорт .mur, настройки"]
        A2["ChatAdapter + ChatMessage<br/>RecyclerView, item_message.xml"]
        A3["PolicyActivity<br/>политика конфиденциальности и лицензии"]
        A4["dialog_settings.xml<br/>температура, top_p, max_tokens,<br/>контекст, системный промпт"]
        A1 --> A2
        A1 --> A4
        A1 --> A3
    end

    subgraph MODEL["Слой модели"]
        B1["MurBridge (Kotlin object)<br/>JNI: nativeLoad/nativeFree,<br/>nativeGenerate/nativeGenerateStream,<br/>nativeCountTokens, nativeCancel<br/>callbacks: onToken, onPrefill"]
        B2["libmur_bridge.so — mur_bridge.cpp<br/>JNI-мост + потоковая генерация<br/>(std::thread, отмена, токены/с)"]
        B3["Движок Yingmao (C++17, заголовки в cpp/yingmao/):<br/>model.h, murpack.h, tokenizer.h, cpu.h<br/>NEON-ядра arm64, q8-веса через mmap,<br/>GLA + GQA + n-gram PLE, byte-BPE 65 536"]
        B1 --> B2 --> B3
    end

    subgraph STORE["Локальное хранение (filesDir)"]
        C1["models/*.mur<br/>пользователь добавляет сам,<br/>в APK модели не вшиты"]
        C2["chats.json<br/>история чатов"]
        C3["wiki_ru.sqlite<br/>офлайн-Википедия (~75 МБ, 18 тыс. статей)"]
        C4["vosk-model-small-ru-0.22/<br/>акустическая модель Vosk RU"]
        C5["SharedPreferences kotik_settings<br/>настройки генерации, выбранная модель"]
    end

    subgraph TOOLS["Инструменты и RAG"]
        D1["Calculator.kt<br/>выражения и единицы, тег calc,<br/>детерминированный фолбэк"]
        D2["WikiSearch.kt<br/>поиск по SQLite, тег wiki,<br/>повторная генерация со справкой"]
        D3["SpeechInput / VoskSpeechInput<br/>офлайн-распознавание речи (Vosk);<br/>заглушка под свою Mur-ASR"]
    end

    subgraph SYS["Системные компоненты Android"]
        E1["Аудио/микрофон, распознавание речи<br/>(Vosk SpeechService)"]
        E2["Хранилище приложения,<br/>импорт/экспорт файлов (SAF)"]
        E3["Буфер обмена,<br/>жизненный цикл Activity"]
    end

    A1 --> B1
    A1 --> C1
    A1 --> C2
    A1 --> C5
    A1 --> D1
    A1 --> D2
    A1 --> D3
    D3 --> E1
    A1 --> E2
    A1 --> E3
    D2 --> C3
    D3 --> C4
    B1 --> C1
```

## Компоненты

| Компонент | Файлы | Назначение |
|---|---|---|
| **Главный экран и чат** | `MainActivity.kt`, `ChatAdapter.kt`, `ChatMessage.kt`, `res/layout/activity_main.xml`, `item_message.xml` | чат, история, список чатов, сжатие контекста при заполнении, настройки, выбор/импорт `.mur`, копирование сообщений |
| **JNI-мост** | `MurBridge.kt`, `cpp/mur_bridge.cpp`, `cpp/CMakeLists.txt` | загрузка/освобождение модели, генерация (обычная и потоковая с onToken/onPrefill), подсчёт токенов, отмена; библиотека `mur_bridge` (SHARED) |
| **Движок** | `cpp/yingmao/{model.h,murpack.h,tokenizer.h,cpu.h,json.h,shaders_spv.h,vulkan_backend.h}` | встроенный Yingmao: MurPack `.mur`, byte-BPE 65 536, GLA + GQA + n-gram PLE, q8-веса (mmap), NEON-ядра arm64 |
| **Настройки** | `AppSettings.kt` (`SharedPreferences` `kotik_settings`) | температура (0,1–1,5), top_p (0,1–1,0), max_tokens (32–512), длина контекста (256–4096), системный промпт, выбранная модель |
| **Хранилище моделей** | `filesDir/models/*.mur` | `.mur` добавляются пользователем вручную; в APK модели не вшиты |
| **История чатов** | `filesDir/chats.json` | локальное сохранение/экспорт чатов (JSON) |
| **Офлайн-Википедия** | `WikiSearch.kt`, `assets/wiki_ru.sqlite` | SQLite-база русской Википедии (~18 тыс. статей); по тегу `<wiki>запрос</wiki>` ищет статью и повторяет генерацию со справкой |
| **Калькулятор** | `Calculator.kt` | разбор арифметики и единиц, обработка тега `<calc>`, точный фолбэк |
| **Голосовой ввод** | `SpeechInput.kt` (`SpeechInput`, `VoskSpeechInput`), `assets/vosk-model-small-ru-0.22/` | офлайн-распознавание речи Vosk RU; интерфейс предусматривает замену на собственную Mur-ASR |
| **Политика** | `PolicyActivity.kt`, `res/layout/activity_policy.xml` | экран политики конфиденциальности и лицензий |
| **Сборка** | `build.gradle.kts`, `settings.gradle.kts`, `gradle/`, `scripts/fetch_assets.sh` | JDK 17+, Android SDK 35, NDK 27.2.12479018, CMake 3.22.1, Gradle 8.9; `fetch_assets.sh` готовит Vosk RU и мини-Википедию |

## Сеть и конфиденциальность

- Разрешение на интернет не запрашивается (см. `AndroidManifest.xml`); модель, распознавание речи и поиск по Википедии работают локально.
- Внешних облачных сервисов и сетевых API в исходниках приложения нет.

## Производительность

Замеров скорости на конкретном устройстве в репозитории нет — **н/д**. Графики производительности без реальных измерений
на конкретном телефоне не строятся. Косвенно: в README заявлены NEON-ядра (arm64), q8-веса через mmap и потоковая
генерация; для сравнения — в репозитории `Yingmao` есть замеры CPU/Vulkan на десктопе (см. `docs/BENCHMARKS.md` там).
