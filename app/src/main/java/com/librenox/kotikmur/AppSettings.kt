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

    var systemPrompt: String
        get() {
            val v = prefs.getString("system_prompt", DEFAULT_SYSTEM_PROMPT) ?: DEFAULT_SYSTEM_PROMPT
            return if (v == OLD_SYSTEM_PROMPT) DEFAULT_SYSTEM_PROMPT else v
        }
        set(v) = prefs.edit().putString("system_prompt", v.ifBlank { DEFAULT_SYSTEM_PROMPT }).apply()

    fun reset() {
        prefs.edit().clear().apply()
    }

    companion object {
        const val OLD_SYSTEM_PROMPT =
            "Ты — Котик Мур, дружелюбный русскоязычный ИИ-ассистент от Librenox. " +
                "Отвечай по-русски, кратко и по делу."
        const val DEFAULT_SYSTEM_PROMPT =
            "Ты — Котик Мур, дружелюбный русскоязычный ИИ-ассистент от Librenox. " +
                "Отвечай по-русски, кратко и по делу. Если сомневаешься в факте, напиши <wiki>запрос</wiki>."
    }
}
