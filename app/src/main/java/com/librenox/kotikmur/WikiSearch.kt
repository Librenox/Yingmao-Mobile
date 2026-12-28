package com.librenox.kotikmur

import android.database.sqlite.SQLiteDatabase
import java.io.File

/** Офлайн-мини-Википедия (SQLite): поиск статьи по ключевым словам для RAG. */
class WikiSearch(private val dbFile: File) {
    private var db: SQLiteDatabase? = null

    fun open() {
        if (db == null && dbFile.exists()) {
            db = SQLiteDatabase.openDatabase(dbFile.absolutePath, null, SQLiteDatabase.OPEN_READONLY)
        }
    }

    fun close() {
        try { db?.close() } catch (_: Throwable) {}
        db = null
    }

    fun isReady(): Boolean = db != null

    /** Возвращает до [limit] статей в виде «Заголовок: текст» или null. */
    fun search(query: String, limit: Int = 2): String? {
        val d = db ?: return null
        val terms = stems(query).distinct().take(8)
        if (terms.isEmpty()) return null
        val minHits = if (terms.size >= 2) 2 else 1
        val placeholders = terms.joinToString(",") { "?" }
        val sql = """
            SELECT t.aid, SUM(t.weight) AS score, COUNT(DISTINCT t.term) AS hits
            FROM terms t
            WHERE t.term IN ($placeholders)
            GROUP BY t.aid
            HAVING hits >= $minHits
            ORDER BY score DESC, hits DESC
            LIMIT ?
        """.trimIndent()
        val args = (terms + limit.toString()).toTypedArray()
        val ids = ArrayList<Long>()
        try {
            d.rawQuery(sql, args).use { c ->
                while (c.moveToNext()) ids.add(c.getLong(0))
            }
        } catch (_: Throwable) {
            return null
        }
        if (ids.isEmpty()) {
            // мягкий поиск по одному слову
            if (terms.size > 1) return search(terms.first(), limit)
            return null
        }
        val sb = StringBuilder()
        for (id in ids) {
            try {
                d.rawQuery("SELECT title, text FROM articles WHERE id=?", arrayOf(id.toString())).use { c ->
                    if (c.moveToFirst()) {
                        if (sb.isNotEmpty()) sb.append("\n\n")
                        sb.append(c.getString(0)).append(": ").append(c.getString(1))
                    }
                }
            } catch (_: Throwable) {}
        }
        return sb.toString().ifEmpty { null }
    }

    companion object {
        private val TOKEN_RE = Regex("[а-яёa-z0-9]{2,}")
        private val STOP = setOf(
            "что", "кто", "как", "где", "когда", "это", "этот", "эта", "эти", "такой", "такая",
            "какой", "какая", "какие", "почему", "зачем", "сколько", "ли", "же", "бы", "не", "ни",
            "на", "в", "во", "с", "со", "по", "о", "об", "от", "до", "из", "за", "для", "про",
            "и", "а", "но", "или", "у", "к", "ко", "при", "над", "под", "без", "через", "после",
            "ты", "я", "он", "она", "они", "мы", "вы", "его", "ее", "их", "мне", "тебе", "вас",
            "расскажи", "скажи", "подскажи", "объясни", "ответь", "пожалуйста", "коротко"
        )

        fun norm(s: String): String = s.lowercase().replace('ё', 'е')

        /** Простейший стеммер: для длинных слов отрезаем 2 последние буквы. */
        fun stem(t: String): String = if (t.length > 4) t.substring(0, t.length - 2) else t

        fun stems(s: String): List<String> {
            val norm = norm(s)
            return TOKEN_RE.findAll(norm)
                .map { it.value }
                .filter { it !in STOP && it.length >= 3 }
                .map { stem(it) }
                .toList()
        }
    }
}
