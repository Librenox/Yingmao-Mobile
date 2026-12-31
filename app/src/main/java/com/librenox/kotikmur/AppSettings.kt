package com.librenox.kotikmur

import android.content.Context

/** Настройки генерации и системный промпт. */
class AppSettings(context: Context) {
    private val prefs = context.getSharedPreferences("kotik_settings", Context.MODE_PRIVATE)

    var temperature: Float
        get() = prefs.getFloat("temperature", 0.7f)
        set(v) = prefs.edit().putFloat("temperature", v.coerceIn(0.1f, 1.5f)).apply()

    var maxTokens: Int
        get() = prefs.getInt("max_tokens", 160)
        set(v) = prefs.edit().putInt("max_tokens", v.coerceIn(32, 512)).apply()

    var topP: Float
        get() = prefs.getFloat("top_p", 0.9f)
        set(v) = prefs.edit().putFloat("top_p", v.coerceIn(0.1f, 1.0f)).apply()

    /** Имя файла выбранной модели в filesDir/models (пусто — модель не выбрана). */
    var selectedModel: String
        get() = prefs.getString("selected_model", "") ?: ""
        set(v) = prefs.edit().putString("selected_model", v).apply()

    /** Размер контекста (токенов). Применяется при загрузке модели. */
    var contextLength: Int
        get() = prefs.getInt("context_length", 1024)
        set(v) = prefs.edit().putInt("context_length", v.coerceIn(256, 4096)).apply()

    /** Разрешить интернет-поиск, когда офлайн-Википедия не нашла статью. */
    var webSearch: Boolean
        get() = prefs.getBoolean("web_search", false)
        set(v) = prefs.edit().putBoolean("web_search", v).apply()

    /** Озвучивать ответы через системный TTS. */
    var ttsEnabled: Boolean
        get() = prefs.getBoolean("tts_enabled", false)
        set(v) = prefs.edit().putBoolean("tts_enabled", v).apply()

    /** Краткое содержание старой части диалога (сжатие контекста). */
    var contextSummary: String
        get() = prefs.getString("context_summary", "") ?: ""
        set(v) = prefs.edit().putString("context_summary", v).apply()

    var systemPrompt: String
        get() {
            val v = prefs.getString("system_prompt", DEFAULT_SYSTEM_PROMPT) ?: DEFAULT_SYSTEM_PROMPT
            return if (v == OLD_SYSTEM_PROMPT || v == LEGACY_SYSTEM_PROMPT) DEFAULT_SYSTEM_PROMPT else v
        }
        set(v) = prefs.edit().putString("system_prompt", v.ifBlank { DEFAULT_SYSTEM_PROMPT }).apply()

    fun reset() {
        prefs.edit().clear().apply()
    }

    companion object {
        const val OLD_SYSTEM_PROMPT =
            "Ты — Котик Мур, дружелюбный русскоязычный ИИ-ассистент от Librenox. " +
                "Отвечай по-русски, кратко и по делу."
        const val LEGACY_SYSTEM_PROMPT =
            "Ты — Котик Мур, дружелюбный русскоязычный ИИ-ассистент от Librenox. " +
                "Отвечай по-русски, кратко и по делу. Если сомневаешься в факте, напиши <wiki>запрос</wiki>."
        const val DEFAULT_SYSTEM_PROMPT =
            "Ты — Котик Мур, дружелюбный русскоязычный ИИ-ассистент от Librenox. " +
                "Отвечай по-русски, кратко и по делу. Если сомневаешься в факте, напиши <wiki>запрос</wiki>. Если нужно что-то посчитать, используй <calc>выражение</calc>."
    }
}
