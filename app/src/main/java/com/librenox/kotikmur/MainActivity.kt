package com.librenox.kotikmur

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.LayoutInflater
import android.widget.Button
import android.widget.EditText
import android.widget.ImageButton
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var tvStatus: TextView
    private lateinit var etInput: EditText
    private lateinit var btnSend: Button
    private lateinit var btnMic: ImageButton
    private lateinit var rv: RecyclerView
    private lateinit var adapter: ChatAdapter
    private lateinit var settings: AppSettings

    private val history = mutableListOf<ChatMessage>()
    private val uiScope = CoroutineScope(Dispatchers.Main + SupervisorJob())

    private var handle: Long = 0L
    private var modelReady = false
    private var busy = false
    private var speech: SpeechInput? = null
    private var listening = false
    private var wiki: WikiSearch? = null

    private val requestAudio = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startListening() else toast("Нужен доступ к микрофону")
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        settings = AppSettings(this)

        tvStatus = findViewById(R.id.tvStatus)
        etInput = findViewById(R.id.etInput)
        btnSend = findViewById(R.id.btnSend)
        btnMic = findViewById(R.id.btnMic)
        rv = findViewById(R.id.rvMessages)

        rv.layoutManager = LinearLayoutManager(this)
        adapter = ChatAdapter(history) { text -> copyText(text) }
        rv.adapter = adapter

        btnSend.setOnClickListener { sendCurrent() }
        btnMic.setOnClickListener { onMicClick() }
        findViewById<ImageButton>(R.id.btnPolicy).setOnClickListener {
            startActivity(Intent(this, PolicyActivity::class.java))
        }
        findViewById<ImageButton>(R.id.btnSettings).setOnClickListener { showSettings() }
        findViewById<ImageButton>(R.id.btnNewChat).setOnClickListener { newChat() }

        loadHistory()
        btnSend.isEnabled = false
        btnMic.isEnabled = false

        prepare()
    }

    private fun prepare() {
        uiScope.launch {
            try {
                tvStatus.text = getString(R.string.model_loading)
                val modelFile = withContext(Dispatchers.IO) {
                    val voskDir = File(filesDir, "vosk-model-small-ru-0.22")
                    if (!voskDir.exists()) {
                        copyAssetDir("vosk-model-small-ru-0.22", voskDir)
                    }
                    val modelsDir = File(filesDir, "models")
                    val gguf = File(modelsDir, "mur-150m-q4_k_m.gguf")
                    if (!gguf.exists()) {
                        copyAssetFile("models/mur-150m-q4_k_m.gguf", gguf)
                    }
                    val wikiFile = File(filesDir, "wiki_ru.sqlite")
                    if (!wikiFile.exists() && assets.list("")?.contains("wiki_ru.sqlite") == true) {
                        copyAssetFile("wiki_ru.sqlite", wikiFile)
                    }
                    gguf
                }

                // Офлайн-мини-Википедия (RAG): грузим, если база есть в assets.
                try {
                    val wikiFile = File(filesDir, "wiki_ru.sqlite")
                    if (wikiFile.exists()) {
                        val w = WikiSearch(wikiFile)
                        w.open()
                        if (w.isReady()) wiki = w
                    }
                } catch (_: Throwable) {
                }

                val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
                val h = withContext(Dispatchers.Default) {
                    LlamaBridge.load(modelFile.absolutePath, threads, 1024)
                }
                if (h == 0L) throw RuntimeException("не удалось загрузить модель")
                handle = h
                modelReady = true
                btnSend.isEnabled = true
                btnMic.isEnabled = true
                tvStatus.text = getString(R.string.model_ready)

                // Vosk грузим в фоне, чтобы не тормозить старт.
                uiScope.launch(Dispatchers.IO) {
                    try {
                        val voskDir = File(filesDir, "vosk-model-small-ru-0.22")
                        val v = VoskSpeechInput(voskDir)
                        v.init()
                        speech = v
                    } catch (_: Throwable) {
                    }
                }
            } catch (t: Throwable) {
                tvStatus.text = getString(R.string.model_error, t.message ?: "неизвестно")
            }
        }
    }

    private fun sendCurrent() {
        val text = etInput.text.toString().trim()
        if (text.isEmpty() || !modelReady || busy) return
        if (listening) stopListeningUi()

        etInput.setText("")
        addMessage(ChatMessage("user", text))
        saveHistory()

        val prompt = buildPrompt()
        setBusy(true)

        uiScope.launch {
            val reply = withContext(Dispatchers.Default) {
                try {
                    var r = LlamaBridge.generate(
                        handle,
                        prompt,
                        maxTokens = settings.maxTokens,
                        temp = settings.temperature,
                        topK = 40,
                        topP = settings.topP,
                        repeatPenalty = 1.1f
                    ).trim()
                    // Wiki-RAG: модель может попросить статью тегом <wiki>запрос</wiki>.
                    val m = Regex("<wiki>(.*?)</wiki>", RegexOption.DOT_MATCHES_ALL).find(r)
                    if (m != null) {
                        val q = m.groupValues[1].trim()
                        val w = wiki
                        val article = if (w != null) w.search(q) else null
                        if (article != null) {
                            val shortArticle = if (article.length > 520) article.substring(0, 520) + "…" else article
                            val lastUser = history.lastOrNull { it.role == "user" }?.text ?: q
                            val prompt2 = "<|im_start|>system\n" + settings.systemPrompt + "<|im_end|>\n" +
                                "<|im_start|>user\n" + lastUser + "<|im_end|>\n" +
                                "<|im_start|>system\nСправка из Википедии: " + shortArticle + "<|im_end|>\n" +
                                "<|im_start|>assistant\n"
                            val r2 = LlamaBridge.generate(
                                handle, prompt2,
                                maxTokens = settings.maxTokens,
                                temp = settings.temperature,
                                topK = 40, topP = settings.topP, repeatPenalty = 1.1f
                            ).trim()
                            r = Regex("<wiki>.*?</wiki>", RegexOption.DOT_MATCHES_ALL).replace(r2, "").trim()
                            if (r.isEmpty()) r = shortArticle
                        } else {
                            r = if (q.isNotEmpty()) "Не нашёл статью по запросу «$q» в офлайн-Википедии." else "…"
                        }
                    }
                    r
                } catch (t: Throwable) {
                    "Ошибка: ${t.message}"
                }
            }
            val answer = reply.ifEmpty { "…" }
            addMessage(ChatMessage("assistant", answer))
            saveHistory()
            setBusy(false)
        }
    }

    private fun addMessage(msg: ChatMessage) {
        history.add(msg)
        adapter.notifyItemInserted(history.size - 1)
        rv.scrollToPosition(history.size - 1)
    }

    private fun setBusy(value: Boolean) {
        busy = value
        btnSend.isEnabled = !value && modelReady
        btnMic.isEnabled = !value && modelReady
        tvStatus.text = if (value) getString(R.string.thinking) else getString(R.string.model_ready)
        etInput.isEnabled = !value
    }

    private fun buildPrompt(): String {
        val sb = StringBuilder()
        sb.append("<|im_start|>system\n")
            .append(settings.systemPrompt)
            .append("<|im_end|>\n")

        // Оставляем последние сообщения, чтобы не выйти за контекст 1024.
        var chars = sb.length
        val recent = mutableListOf<ChatMessage>()
        for (m in history.asReversed()) {
            if (recent.size >= 8 || chars + m.text.length > 2600) break
            recent.add(m)
            chars += m.text.length + 30
        }
        for (m in recent.asReversed()) {
            sb.append("<|im_start|>").append(m.role).append("\n")
                .append(m.text).append("<|im_end|>\n")
        }
        sb.append("<|im_start|>assistant\n")
        return sb.toString()
    }

    private fun newChat() {
        if (busy) {
            toast("Котик ещё отвечает…")
            return
        }
        history.clear()
        adapter.notifyDataSetChanged()
        addGreeting()
        saveHistory()
    }

    private fun addGreeting() {
        addMessage(ChatMessage("assistant", getString(R.string.greeting)))
    }

    private fun showSettings() {
        val view = LayoutInflater.from(this).inflate(R.layout.dialog_settings, null)
        val tvTempValue = view.findViewById<TextView>(R.id.tvTempValue)
        val sbTemp = view.findViewById<SeekBar>(R.id.sbTemp)
        val etMaxTokens = view.findViewById<EditText>(R.id.etMaxTokens)
        val etSystem = view.findViewById<EditText>(R.id.etSystemPrompt)

        val tempProgress = ((settings.temperature - 0.1f) * 100f).toInt().coerceIn(0, 140)
        sbTemp.progress = tempProgress
        tvTempValue.text = String.format(Locale.US, "%.2f", settings.temperature)
        sbTemp.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                tvTempValue.text = String.format(Locale.US, "%.2f", 0.1f + progress / 100f)
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
        etMaxTokens.setText(settings.maxTokens.toString())
        etSystem.setText(settings.systemPrompt)

        AlertDialog.Builder(this)
            .setTitle("Настройки Котика")
            .setView(view)
            .setPositiveButton("Сохранить") { _, _ ->
                settings.temperature = 0.1f + sbTemp.progress / 100f
                settings.maxTokens = etMaxTokens.text.toString().toIntOrNull()?.coerceIn(32, 512) ?: 160
                settings.systemPrompt = etSystem.text.toString().trim().ifEmpty { AppSettings.DEFAULT_SYSTEM_PROMPT }
                toast("Сохранено")
            }
            .setNeutralButton("Сбросить") { _, _ ->
                settings.reset()
                toast("Настройки сброшены")
            }
            .setNegativeButton("Отмена", null)
            .show()
    }

    private fun copyText(text: String) {
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("Котик Мур", text))
        toast(getString(R.string.copied))
    }

    private fun historyFile() = File(filesDir, "history.json")

    private fun loadHistory() {
        try {
            val f = historyFile()
            if (f.exists()) {
                val arr = JSONArray(f.readText(Charsets.UTF_8))
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    history.add(
                        ChatMessage(
                            role = o.optString("role", "user"),
                            text = o.optString("text", ""),
                            time = o.optLong("time", System.currentTimeMillis())
                        )
                    )
                }
                adapter.notifyDataSetChanged()
                if (history.isNotEmpty()) rv.scrollToPosition(history.size - 1)
            }
        } catch (_: Throwable) {
        }
        if (history.isEmpty()) {
            addGreeting()
            saveHistory()
        }
    }

    private fun saveHistory() {
        try {
            val arr = JSONArray()
            val slice = if (history.size > 100) history.subList(history.size - 100, history.size) else history
            for (m in slice) {
                arr.put(
                    JSONObject()
                        .put("role", m.role)
                        .put("text", m.text)
                        .put("time", m.time)
                )
            }
            historyFile().writeText(arr.toString(), Charsets.UTF_8)
        } catch (_: Throwable) {
        }
    }

    private fun onMicClick() {
        if (!modelReady) return
        if (listening) {
            speech?.stop()
            stopListeningUi()
            return
        }
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        if (!granted) {
            requestAudio.launch(Manifest.permission.RECORD_AUDIO)
        } else {
            startListening()
        }
    }

    private fun startListening() {
        val s = speech
        if (s == null) {
            toast("Голосовой ввод ещё готовится…")
            return
        }
        listening = true
        btnMic.alpha = 0.4f
        tvStatus.text = getString(R.string.listening)
        val previous = etInput.text.toString().trim()
        s.start(object : SpeechInput.Callback {
            override fun onPartial(text: String) {
                etInput.setText(if (previous.isEmpty()) text else "$previous $text")
                etInput.setSelection(etInput.text.length)
            }

            override fun onResult(text: String) {
                etInput.setText(if (previous.isEmpty()) text else "$previous $text")
                etInput.setSelection(etInput.text.length)
            }

            override fun onDone() {
                stopListeningUi()
            }

            override fun onError(message: String) {
                toast(message)
                stopListeningUi()
            }
        })
    }

    private fun stopListeningUi() {
        listening = false
        btnMic.alpha = 1f
        if (modelReady && !busy) tvStatus.text = getString(R.string.model_ready)
    }

    private fun toast(text: String) {
        Toast.makeText(this, text, Toast.LENGTH_SHORT).show()
    }

    private fun copyAssetDir(assetPath: String, destDir: File) {
        val assets = assets
        val children = assets.list(assetPath) ?: return
        if (children.isEmpty()) {
            val out = File(destDir.parentFile, destDir.name)
            copyAssetFile(assetPath, out)
            return
        }
        destDir.mkdirs()
        for (child in children) {
            val src = "$assetPath/$child"
            val sub = assets.list(src) ?: emptyArray()
            if (sub.isEmpty()) {
                copyAssetFile(src, File(destDir, child))
            } else {
                copyAssetDir(src, File(destDir, child))
            }
        }
    }

    private fun copyAssetFile(assetPath: String, dest: File) {
        dest.parentFile?.mkdirs()
        assets.open(assetPath).use { input ->
            FileOutputStream(dest).use { output ->
                val buf = ByteArray(1 shl 16)
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    output.write(buf, 0, n)
                }
            }
        }
    }

    override fun onDestroy() {
        if (listening) speech?.stop()
        speech?.destroy()
        speech = null
        wiki?.close()
        wiki = null
        LlamaBridge.free(handle)
        handle = 0L
        uiScope.cancel()
        super.onDestroy()
    }
}
