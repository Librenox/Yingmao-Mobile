package com.librenox.kotikmur

data class ChatMessage(
    val role: String,
    var text: String,
    val time: Long = System.currentTimeMillis()
)
