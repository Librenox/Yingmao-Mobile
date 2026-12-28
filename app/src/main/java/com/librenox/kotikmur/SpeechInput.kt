package com.librenox.kotikmur

import android.os.Handler
import android.os.Looper
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer
import org.vosk.android.RecognitionListener
import org.vosk.android.SpeechService
import java.io.File

/**
 * Абстракция голосового ввода. Сейчас — Vosk (Apache 2.0, офлайн).
 * Позже заменим на собственную Mur-ASR без изменения UI (импортозамещение).
 */
interface SpeechInput {
    interface Callback {
        fun onPartial(text: String)
        fun onResult(text: String)
        fun onDone()
        fun onError(message: String)
    }

    fun start(callback: Callback)
    fun stop()
    fun destroy()
}

class VoskSpeechInput(private val modelDir: File) : SpeechInput {
    private var model: Model? = null
    private var recognizer: Recognizer? = null
    private var service: SpeechService? = null
    private var active = false
    private var cb: SpeechInput.Callback? = null
    private val main = Handler(Looper.getMainLooper())

    fun init() {
        if (model == null) {
            model = Model(modelDir.absolutePath)
        }
    }

    override fun start(callback: SpeechInput.Callback) {
        if (active) return
        cb = callback
        try {
            init()
            val rec = Recognizer(model, 16000.0f)
            recognizer = rec
            val listener = object : RecognitionListener {
                override fun onPartialResult(hypothesis: String?) {
                    val text = parse(hypothesis, "partial")
                    if (text.isNotEmpty()) main.post { cb?.onPartial(text) }
                }

                override fun onResult(hypothesis: String?) {
                    val text = parse(hypothesis, "text")
                    if (text.isNotEmpty()) main.post { cb?.onResult(text) }
                }

                override fun onFinalResult(hypothesis: String?) {
                    val text = parse(hypothesis, "text")
                    if (text.isNotEmpty()) main.post { cb?.onResult(text) }
                    main.post { finish() }
                }

                override fun onError(exception: Exception?) {
                    val msg = exception?.message ?: "ошибка распознавания"
                    main.post {
                        cb?.onError(msg)
                        finish()
                    }
                }

                override fun onTimeout() {
                    main.post { finish() }
                }
            }
            service = SpeechService(rec, 16000.0f)
            service?.startListening(listener)
            active = true
        } catch (t: Throwable) {
            cleanup()
            main.post { cb?.onError(t.message ?: "не удалось запустить Vosk") }
        }
    }

    private fun finish() {
        if (!active) return
        active = false
        cleanup()
        cb?.onDone()
    }

    override fun stop() {
        if (!active) return
        active = false
        try {
            service?.stop()
        } catch (_: Throwable) {
        }
        cleanup()
    }

    private fun cleanup() {
        try {
            service?.shutdown()
        } catch (_: Throwable) {
        }
        service = null
        try {
            recognizer?.close()
        } catch (_: Throwable) {
        }
        recognizer = null
    }

    override fun destroy() {
        stop()
        try {
            model?.close()
        } catch (_: Throwable) {
        }
        model = null
    }

    private fun parse(hypothesis: String?, key: String): String {
        if (hypothesis.isNullOrEmpty()) return ""
        return try {
            JSONObject(hypothesis).optString(key, "").trim()
        } catch (_: Throwable) {
            ""
        }
    }
}

/** Заглушка под собственную Mur-ASR (импортозамещение Vosk). */
class MurSpeechInput : SpeechInput {
    override fun start(callback: SpeechInput.Callback) {
        callback.onError("Mur-ASR ещё в разработке")
    }

    override fun stop() {}
    override fun destroy() {}
}
