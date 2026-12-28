package com.librenox.kotikmur

data class ChatMessage(
    val role: String,
    val text: String,
    val time: Long = System.currentTimeMillis()
)
