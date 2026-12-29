package com.librenox.kotikmur

/** JNI-обёртка над llama.cpp с архитектурой Mur. */
object LlamaBridge {
    init {
        System.loadLibrary("llama_bridge")
    }

    interface TokenCallback {
        fun onToken(piece: String)
    }

    external fun nativeLoad(path: String, nThreads: Int, nCtx: Int): Long
    external fun nativeFree(handle: Long)
    external fun nativeGenerate(
        handle: Long,
        prompt: String,
        maxTokens: Int,
        temp: Float,
        topK: Int,
        topP: Float,
        repeatPenalty: Float,
        seed: Int
    ): String

    external fun nativeGenerateStream(
        handle: Long,
        prompt: String,
        maxTokens: Int,
        temp: Float,
        topK: Int,
        topP: Float,
        repeatPenalty: Float,
        seed: Int,
        callback: TokenCallback
    ): String

    external fun nativeCancel(handle: Long)

    fun load(path: String, nThreads: Int, nCtx: Int): Long =
        nativeLoad(path, nThreads, nCtx)

    fun free(handle: Long) {
        if (handle != 0L) nativeFree(handle)
    }

    fun cancel(handle: Long) {
        if (handle != 0L) nativeCancel(handle)
    }

    fun generate(
        handle: Long,
        prompt: String,
        maxTokens: Int = 160,
        temp: Float = 0.7f,
        topK: Int = 40,
        topP: Float = 0.9f,
        repeatPenalty: Float = 1.1f,
        seed: Int = 0
    ): String = nativeGenerate(handle, prompt, maxTokens, temp, topK, topP, repeatPenalty, seed)

    fun generateStream(
        handle: Long,
        prompt: String,
        maxTokens: Int = 160,
        temp: Float = 0.7f,
        topK: Int = 40,
        topP: Float = 0.9f,
        repeatPenalty: Float = 1.1f,
        seed: Int = 0,
        callback: TokenCallback
    ): String = nativeGenerateStream(handle, prompt, maxTokens, temp, topK, topP, repeatPenalty, seed, callback)
}
