package com.librenox.kotikmur

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.provider.OpenableColumns
import android.view.LayoutInflater
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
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

    companion object {
        // Откуда приложение предлагает скачать модель (пользователь скачивает в браузере и добавляет из файла).
        private const val MODEL_URL = "https://github.com/" // TODO: ссылка на релиз GitHub с mur-150m-q4_k_m.gguf
    }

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
    private var loadingModel = false
    private var speech: SpeechInput? = null
    private var listening = false
    private var wiki: WikiSearch? = null

    // Боковое меню (выезжает слева по нажатию на три точки)
    private lateinit var drawerScrim: View
    private lateinit var drawerPanel: LinearLayout
    private var drawerOpen = false

    // Состояние потоковой генерации
    private var genTokens = 0
    private var genStartMs = 0L
    private var genLastUi = 0L
    private var cancelRequested = false

    private val requestAudio = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startListening() else toast("Нужен доступ к микрофону")
    }

    private val requestModelFile = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) importModel(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        // Рисуем под системными панелями сами: контент получает отступы по inset'ам,
        // поэтому заголовок больше не залезает на часы/статус-бар (Android 15 edge-to-edge).
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val rootFrame = findViewById<View>(R.id.rootFrame)
        ViewCompat.setOnApplyWindowInsetsListener(rootFrame) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
            v.setPadding(0, bars.top, 0, maxOf(bars.bottom, ime.bottom))
            insets
        }

        // Ограничиваем ширину интерфейса: на планшетах/больших экранах контент не растягивается.
        val rootContent = findViewById<View>(R.id.rootContent)
        val dm = resources.displayMetrics
        val maxWidthPx = (560f * dm.density).toInt()
        val targetWidth = minOf(dm.widthPixels, maxWidthPx)
        val lp = rootContent.layoutParams as FrameLayout.LayoutParams
        lp.width = targetWidth
        lp.height = FrameLayout.LayoutParams.MATCH_PARENT
        rootContent.layoutParams = lp

        settings = AppSettings(this)

        tvStatus = findViewById(R.id.tvStatus)
        etInput = findViewById(R.id.etInput)
        btnSend = findViewById(R.id.btnSend)
        btnMic = findViewById(R.id.btnMic)
        rv = findViewById(R.id.rvMessages)

        rv.layoutManager = LinearLayoutManager(this)
        adapter = ChatAdapter(history) { text -> copyText(text) }
        rv.adapter = adapter

        btnSend.setOnClickListener {
            if (busy) stopGeneration() else sendCurrent()
        }
        btnMic.setOnClickListener { onMicClick() }

        setupDrawer()

        val btnMenu = findViewById<ImageButton>(R.id.btnMenu)
        btnMenu.setOnClickListener { if (drawerOpen) closeDrawer() else openDrawer() }

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (drawerOpen) closeDrawer() else {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                }
            }
        })

        loadHistory()
        btnSend.isEnabled = false
        btnMic.isEnabled = false
        tvStatus.text = getString(R.string.no_model)

        prepareAux()
        initModel()
    }

    private fun modelsDir(): File {
        val d = File(filesDir, "models")
        if (!d.exists()) d.mkdirs()
        return d
    }

    private fun listModels(): List<File> =
        modelsDir().listFiles { f -> f.isFile && f.name.endsWith(".gguf", ignoreCase = true) }
            ?.sortedBy { it.name.lowercase() } ?: emptyList()

    private fun prepareAux() {
        // Копируем Vosk и Википедию из assets (модель НЕ вшита в APK).
        uiScope.launch(Dispatchers.IO) {
            try {
                val voskDir = File(filesDir, "vosk-model-small-ru-0.22")
                if (!voskDir.exists()) copyAssetDir("vosk-model-small-ru-0.22", voskDir)
                val wikiFile = File(filesDir, "wiki_ru.sqlite")
                if (!wikiFile.exists() && assets.list("")?.contains("wiki_ru.sqlite") == true) {
                    copyAssetFile("wiki_ru.sqlite", wikiFile)
                }
            } catch (_: Throwable) {
            }
            try {
                if (wiki == null) {
                    val wikiFile = File(filesDir, "wiki_ru.sqlite")
                    if (wikiFile.exists()) {
                        val w = WikiSearch(wikiFile)
                        w.open()
                        if (w.isReady()) {
                            uiScope.launch(Dispatchers.Main) { wiki = w }
                        }
                    }
                }
            } catch (_: Throwable) {
            }
            try {
                val voskDir = File(filesDir, "vosk-model-small-ru-0.22")
                val v = VoskSpeechInput(voskDir)
                v.init()
                uiScope.launch(Dispatchers.Main) { speech = v }
            } catch (_: Throwable) {
            }
        }
    }

    private fun initModel() {
        val sel = settings.selectedModel
        val f = if (sel.isNotEmpty()) File(modelsDir(), sel) else null
        if (f != null && f.exists() && f.length() > 0) {
            loadModel(f)
        } else {
            tvStatus.text = getString(R.string.no_model)
            if (listModels().isEmpty()) {
                showModelsDialog()
            }
        }
    }

    private fun loadModel(file: File) {
        if (busy || loadingModel) return
        loadingModel = true
        modelReady = false
        btnSend.isEnabled = false
        btnMic.isEnabled = false
        tvStatus.text = "Загрузка модели ${file.name}…"
        uiScope.launch {
            val h = withContext(Dispatchers.Default) {
                try {
                    if (handle != 0L) {
                        LlamaBridge.free(handle)
                        handle = 0L
                    }
                    val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
                    LlamaBridge.load(file.absolutePath, threads, settings.contextLength)
                } catch (t: Throwable) {
                    t.printStackTrace()
                    0L
                }
            }
            loadingModel = false
            if (h != 0L) {
                handle = h
                modelReady = true
                settings.selectedModel = file.name
                btnSend.isEnabled = true
                btnMic.isEnabled = true
                tvStatus.text = getString(R.string.model_ready)
            } else {
                tvStatus.text = getString(R.string.model_error, "не удалось загрузить ${file.name}")
                toast("Модель не загрузилась (повреждённый файл или мало памяти)")
            }
        }
    }

    private fun importModel(uri: Uri) {
        if (busy || loadingModel) return
        loadingModel = true
        tvStatus.text = "Копирую модель…"
        uiScope.launch {
            val file = withContext(Dispatchers.IO) {
                try {
                    var name = "model.gguf"
                    contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                        if (c.moveToFirst()) {
                            val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                            if (idx >= 0) {
                                val n = c.getString(idx)
                                if (!n.isNullOrBlank()) name = n
                            }
                        }
                    }
                    name = name.replace(Regex("[^A-Za-z0-9._-]"), "_")
                    if (!name.endsWith(".gguf", ignoreCase = true)) name += ".gguf"
                    var dst = File(modelsDir(), name)
                    var k = 1
                    while (dst.exists()) {
                        dst = File(modelsDir(), name.removeSuffix(".gguf") + "_$k.gguf")
                        k++
                    }
                    val tmp = File(dst.absolutePath + ".part")
                    contentResolver.openInputStream(uri)?.use { input ->
                        FileOutputStream(tmp).use { output ->
                            val buf = ByteArray(1 shl 20)
                            while (true) {
                                val n = input.read(buf)
                                if (n <= 0) break
                                output.write(buf, 0, n)
                            }
                        }
                    } ?: throw RuntimeException("не удалось открыть файл")
                    tmp.renameTo(dst)
                    dst
                } catch (t: Throwable) {
                    tvStatus.post { tvStatus.text = getString(R.string.model_error, t.message ?: "ошибка импорта") }
                    null
                }
            }
            loadingModel = false
            if (file != null && file.exists()) {
                toast("Модель добавлена: ${file.name}")
                loadModel(file)
            }
        }
    }

    private fun showModelsDialog() {
        val models = listModels()
        val names = models.map { it.name }.toTypedArray()
        val sel = settings.selectedModel
        val checked = names.indexOfFirst { it == sel }

        val b = AlertDialog.Builder(this).setTitle(getString(R.string.models))
        if (names.isEmpty()) {
            b.setMessage(getString(R.string.no_models_yet))
        } else {
            b.setSingleChoiceItems(names, checked) { d, which ->
                d.dismiss()
                loadModel(models[which])
            }
        }
        b.setPositiveButton(R.string.add_model_file) { _, _ ->
            try {
                requestModelFile.launch(arrayOf("*/*"))
            } catch (t: Throwable) {
                toast("Не удалось открыть выбор файла")
            }
        }
        b.setNeutralButton(R.string.download_model) { _, _ ->
            try {
                startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(MODEL_URL)))
            } catch (t: Throwable) {
                toast("Не удалось открыть браузер")
            }
        }
        b.setNegativeButton("Закрыть", null)
        showStyled(b.create())
    }

    private fun setupDrawer() {
        drawerScrim = findViewById(R.id.drawerScrim)
        drawerPanel = findViewById(R.id.drawerPanel)
        drawerScrim.setOnClickListener { closeDrawer() }

        findViewById<View>(R.id.drawerNewChat).setOnClickListener {
            closeDrawer()
            newChat()
        }
        findViewById<View>(R.id.drawerModels).setOnClickListener {
            closeDrawer()
            showModelsDialog()
        }
        findViewById<View>(R.id.drawerSettings).setOnClickListener {
            closeDrawer()
            showSettings()
        }
        findViewById<View>(R.id.drawerPolicy).setOnClickListener {
            closeDrawer()
            startActivity(Intent(this, PolicyActivity::class.java))
        }
        findViewById<View>(R.id.drawerAbout).setOnClickListener {
            closeDrawer()
            showAbout()
        }
        findViewById<View>(R.id.drawerClear).setOnClickListener {
            closeDrawer()
            confirmClearHistory()
        }
    }

    private fun drawerWidthPx(): Float = 300f * resources.displayMetrics.density

    private fun openDrawer() {
        if (drawerOpen) return
        drawerOpen = true
        val w = drawerWidthPx()
        drawerPanel.visibility = View.VISIBLE
        drawerPanel.translationX = -w
        drawerPanel.animate().translationX(0f).setDuration(220).start()
        drawerScrim.visibility = View.VISIBLE
        drawerScrim.alpha = 0f
        drawerScrim.animate().alpha(1f).setDuration(220).start()
    }

    private fun closeDrawer() {
        if (!drawerOpen) return
        drawerOpen = false
        val w = drawerWidthPx()
        drawerPanel.animate().translationX(-w).setDuration(200)
            .withEndAction { drawerPanel.visibility = View.INVISIBLE }.start()
        drawerScrim.animate().alpha(0f).setDuration(200)
            .withEndAction { drawerScrim.visibility = View.GONE }.start()
    }

    /** Показывает диалог в нашем стиле (тёмная скруглённая карточка вместо системной серой). */
    private fun showStyled(dialog: AlertDialog) {
        dialog.window?.setBackgroundDrawableResource(R.drawable.bg_dialog)
        dialog.show()
    }

    private fun showAbout() {
        val d = AlertDialog.Builder(this)
            .setTitle("Котик Мур")
            .setMessage(
                "Офлайн-ИИ-ассистент от Librenox.\n\n" +
                    "Версия: 0.0.1\n" +
                    "Модели: пользовательские GGUF (архитектура Mur), добавляются вручную; в APK не вшиты\n" +
                    "Голос: Vosk RU (временно, до Mur-ASR)\n" +
                    "Справка: офлайн-Википедия (18 000 статей, CC BY-SA 4.0)\n" +
                    "Контекст: ${settings.contextLength} токенов\n\n" +
                    "Всё работает на устройстве, без интернета."
            )
            .setPositiveButton("Ок", null)
            .create()
        showStyled(d)
    }

    private fun confirmClearHistory() {
        if (busy) {
            toast("Котик ещё отвечает…")
            return
        }
        val d = AlertDialog.Builder(this)
            .setTitle("Очистить историю?")
            .setMessage("Все сообщения этого чата будут удалены.")
            .setPositiveButton("Очистить") { _, _ ->
                history.clear()
                adapter.notifyDataSetChanged()
                addGreeting()
                saveHistory()
            }
            .setNegativeButton("Отмена", null)
            .create()
        showStyled(d)
    }

    private fun sendCurrent() {
        val text = etInput.text.toString().trim()
        if (!modelReady) {
            toast("Сначала добавьте модель: меню → Модели")
            showModelsDialog()
            return
        }
        if (text.isEmpty() || busy) return
        if (listening) stopListeningUi()

        etInput.setText("")
        addMessage(ChatMessage("user", text))
        saveHistory()
        val prompt = buildPrompt()
        addMessage(ChatMessage("assistant", "…"))
        val msgIdx = history.size - 1

        genTokens = 0
        genLastUi = 0L
        genStartMs = SystemClock.elapsedRealtime()
        cancelRequested = false
        setBusy(true)

        uiScope.launch {
            var reply = ""
            try {
                reply = generateInto(msgIdx, prompt).trim()
            } catch (t: Throwable) {
                reply = "Ошибка: ${t.message}"
            }

            if (!cancelRequested) {
                val m = Regex("<wiki>(.*?)</wiki>", RegexOption.DOT_MATCHES_ALL).find(reply)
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
                        history[msgIdx].text = "Ищу в Википедии…"
                        adapter.notifyItemChanged(msgIdx)
                        try {
                            val r2 = generateInto(msgIdx, prompt2).trim()
                            reply = Regex("<wiki>.*?</wiki>", RegexOption.DOT_MATCHES_ALL).replace(r2, "").trim()
                            if (reply.isEmpty()) reply = shortArticle
                        } catch (t: Throwable) {
                            reply = "Ошибка: ${t.message}"
                        }
                    } else {
                        reply = if (q.isNotEmpty()) "Не нашёл статью по запросу «$q» в офлайн-Википедии." else "…"
                    }
                }
            }

            val elapsed = ((SystemClock.elapsedRealtime() - genStartMs) / 1000f).coerceAtLeast(0.01f)
            val finalText = when {
                reply.isNotEmpty() -> reply
                cancelRequested -> "(остановлено)"
                else -> "…"
            }
            if (msgIdx < history.size) {
                history[msgIdx].text = finalText
                adapter.notifyItemChanged(msgIdx)
                rv.scrollToPosition(history.size - 1)
            }
            saveHistory()
            setBusy(false)
            val speed = genTokens / elapsed
            tvStatus.text = String.format(
                Locale.US, "%s • %d ток • %.1f с • %.1f ток/с",
                if (cancelRequested) "Остановлено" else "Готово", genTokens, elapsed, speed
            )
        }
    }

    /** Стриминг генерации в сообщение msgIdx; возвращает полный текст. */
    private suspend fun generateInto(msgIdx: Int, prompt: String): String = withContext(Dispatchers.Default) {
        val sb = StringBuilder()
        val cb = object : LlamaBridge.TokenCallback {
            override fun onToken(piece: String) {
                sb.append(piece)
                genTokens++
                val now = SystemClock.elapsedRealtime()
                if (now - genLastUi >= 70 || piece.contains("\n")) {
                    genLastUi = now
                    val snapshot = sb.toString()
                    val el = (now - genStartMs) / 1000f
                    uiScope.launch {
                        if (msgIdx < history.size) {
                            history[msgIdx].text = snapshot
                            adapter.notifyItemChanged(msgIdx)
                            rv.scrollToPosition(history.size - 1)
                        }
                        tvStatus.text = String.format(Locale.US, "Печатает… %d ток • %.1f с", genTokens, el)
                    }
                }
            }
        }
        val out = LlamaBridge.generateStream(
            handle, prompt,
            maxTokens = settings.maxTokens,
            temp = settings.temperature,
            topK = 40,
            topP = settings.topP,
            repeatPenalty = 1.1f,
            callback = cb
        )
        val finalSnapshot = sb.toString()
        if (finalSnapshot.isNotEmpty()) {
            uiScope.launch {
                if (msgIdx < history.size && busy && history[msgIdx].text != finalSnapshot) {
                    history[msgIdx].text = finalSnapshot
                    adapter.notifyItemChanged(msgIdx)
                }
            }
        }
        out
    }

    private fun stopGeneration() {
        if (!busy) return
        cancelRequested = true
        LlamaBridge.cancel(handle)
        tvStatus.text = "Останавливаю…"
    }

    private fun addMessage(msg: ChatMessage) {
        history.add(msg)
        adapter.notifyItemInserted(history.size - 1)
        rv.scrollToPosition(history.size - 1)
    }

    private fun setBusy(value: Boolean) {
        busy = value
        btnSend.isEnabled = if (value) true else modelReady
        btnSend.text = if (value) getString(R.string.stop) else getString(R.string.send)
        btnSend.backgroundTintList = ContextCompat.getColorStateList(
            this, if (value) android.R.color.holo_red_dark else R.color.kotik_primary
        )
        btnMic.isEnabled = !value && modelReady
        etInput.isEnabled = !value
        if (value) tvStatus.text = getString(R.string.thinking)
    }

    private fun buildPrompt(): String {
        val sb = StringBuilder()
        sb.append("<|im_start|>system\n")
            .append(settings.systemPrompt)
            .append("<|im_end|>\n")

        var chars = sb.length
        val recent = mutableListOf<ChatMessage>()
        val ctxBudget = minOf(2600, settings.contextLength * 3)
        for (m in history.asReversed()) {
            if (recent.size >= 8 || chars + m.text.length > ctxBudget) break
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
        if (modelReady) tvStatus.text = getString(R.string.model_ready)
        else tvStatus.text = getString(R.string.no_model)
    }

    private fun addGreeting() {
        addMessage(ChatMessage("assistant", getString(R.string.greeting)))
    }

    private fun showSettings() {
        val view = LayoutInflater.from(this).inflate(R.layout.dialog_settings, null)
        val tvTempValue = view.findViewById<TextView>(R.id.tvTempValue)
        val sbTemp = view.findViewById<SeekBar>(R.id.sbTemp)
        val etMaxTokens = view.findViewById<EditText>(R.id.etMaxTokens)
        val etCtxLen = view.findViewById<EditText>(R.id.etCtxLen)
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
        etCtxLen.setText(settings.contextLength.toString())
        etSystem.setText(settings.systemPrompt)
        val oldCtx = settings.contextLength

        val dlg = AlertDialog.Builder(this)
            .setTitle("Настройки Котика")
            .setView(view)
            .setPositiveButton("Сохранить") { _, _ ->
                settings.temperature = 0.1f + sbTemp.progress / 100f
                settings.maxTokens = etMaxTokens.text.toString().toIntOrNull()?.coerceIn(32, 512) ?: 160
                settings.contextLength = etCtxLen.text.toString().toIntOrNull()?.coerceIn(256, 4096) ?: 1024
                settings.systemPrompt = etSystem.text.toString().trim().ifEmpty { AppSettings.DEFAULT_SYSTEM_PROMPT }
                toast("Сохранено")
                if (settings.contextLength != oldCtx && modelReady) {
                    val f = File(modelsDir(), settings.selectedModel)
                    if (f.exists()) loadModel(f)
                }
            }
            .setNeutralButton("Сбросить") { _, _ ->
                settings.reset()
                toast("Настройки сброшены")
            }
            .setNegativeButton("Отмена", null)
            .create()
        showStyled(dlg)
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
        if (!modelReady || busy) return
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
        if (busy && handle != 0L) LlamaBridge.cancel(handle)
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
