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
import android.speech.tts.TextToSpeech
import android.widget.CheckBox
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
import kotlinx.coroutines.delay
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream

class MainActivity : AppCompatActivity() {

    companion object {
        // Откуда приложение предлагает скачать модель (пользователь скачивает в браузере и добавляет из файла).
        private const val MODEL_URL = "https://huggingface.co/Librenox/Kotik-Mur-1B"
    }

    private lateinit var tvStatus: TextView
    private lateinit var tvCtx: TextView
    private lateinit var etInput: EditText
    private lateinit var btnSend: Button
    private lateinit var btnMic: ImageButton
    private lateinit var btnAttach: ImageButton
    private lateinit var rv: RecyclerView
    private lateinit var adapter: ChatAdapter
    private lateinit var settings: AppSettings

    private val history = mutableListOf<ChatMessage>()

    private data class ChatSession(
        val id: String,
        var title: String,
        var updated: Long,
        var summary: String,
        val messages: MutableList<ChatMessage>
    )
    private val chats = mutableListOf<ChatSession>()
    private var currentChatId: String = ""
    private lateinit var drawerChats: LinearLayout

    private fun currentChat(): ChatSession? = chats.firstOrNull { it.id == currentChatId }

    private var currentSummary: String
        get() = currentChat()?.summary ?: ""
        set(v) { currentChat()?.summary = v }
    private val uiScope = CoroutineScope(Dispatchers.Main + SupervisorJob())

    private var handle: Long = 0L
    private var modelReady = false
    private var busy = false
    private var loadingModel = false
    private var speech: SpeechInput? = null
    private var listening = false
    private val voiceCommitted = StringBuilder()
    private var wiki: WikiSearch? = null
    private var tts: TextToSpeech? = null
    private var ttsReady = false

    // Боковое меню (выезжает слева по нажатию на три точки)
    private lateinit var drawerScrim: View
    private lateinit var drawerPanel: LinearLayout
    private var drawerOpen = false

    // Состояние потоковой генерации
    private var genTokens = 0
    @Volatile private var genPhase = 0          // 0 — нет, 1 — читает промпт, 2 — печатает
    @Volatile private var genPrefillDone = 0
    @Volatile private var genPrefillTotal = 0
    @Volatile private var genPrefillStartMs = 0L
    @Volatile private var genDecodeStartMs = 0L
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

    private val requestAttach = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) handleAttach(uri)
    }

    private val requestExport = registerForActivityResult(
        ActivityResultContracts.CreateDocument("text/plain")
    ) { uri ->
        if (uri != null) writeChatExport(uri)
    }

    private val requestBackup = registerForActivityResult(
        ActivityResultContracts.CreateDocument("application/zip")
    ) { uri ->
        if (uri != null) writeBackup(uri)
    }

    private val requestRestore = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) restoreBackup(uri)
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
        tvCtx = findViewById(R.id.tvCtx)
        etInput = findViewById(R.id.etInput)
        btnSend = findViewById(R.id.btnSend)
        btnMic = findViewById(R.id.btnMic)
        btnAttach = findViewById(R.id.btnAttach)
        rv = findViewById(R.id.rvMessages)

        rv.layoutManager = LinearLayoutManager(this)
        adapter = ChatAdapter(history) { text -> copyText(text) }
        rv.adapter = adapter

        btnSend.setOnClickListener {
            if (busy) stopGeneration() else sendCurrent()
        }
        btnAttach.setOnClickListener {
            if (busy) return@setOnClickListener
            try {
                requestAttach.launch(arrayOf("text/*", "image/*"))
            } catch (t: Throwable) {
                toast("Не удалось открыть выбор файла")
            }
        }
        btnMic.setOnClickListener { onMicClick() }

        setupDrawer()
        try {
            tts = TextToSpeech(this) { status ->
                if (status == TextToSpeech.SUCCESS) {
                    tts?.language = Locale("ru", "RU")
                    ttsReady = true
                }
            }
        } catch (_: Throwable) {}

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
        modelsDir().listFiles { f -> f.isFile && f.name.endsWith(".mur", ignoreCase = true) }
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
                        MurBridge.free(handle)
                        handle = 0L
                    }
                    val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
                    MurBridge.load(file.absolutePath, threads, settings.contextLength)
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
                updateContextBar()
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
                    var name = "model.mur"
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
                    if (!name.endsWith(".mur", ignoreCase = true)) name += ".mur"
                    var dst = File(modelsDir(), name)
                    var k = 1
                    while (dst.exists()) {
                        dst = File(modelsDir(), name.removeSuffix(".mur") + "_$k.mur")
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
        drawerChats = findViewById(R.id.drawerChats)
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
        findViewById<View>(R.id.drawerExport).setOnClickListener {
            closeDrawer()
            saveHistory()
            try { requestExport.launch("kotik_chat.txt") } catch (_: Throwable) { toast("Не удалось экспортировать") }
        }
        findViewById<View>(R.id.drawerBackup).setOnClickListener {
            closeDrawer()
            saveHistory()
            try { requestBackup.launch("kotik_backup.zip") } catch (_: Throwable) { toast("Не удалось создать копию") }
        }
        findViewById<View>(R.id.drawerRestore).setOnClickListener {
            closeDrawer()
            try { requestRestore.launch(arrayOf("application/zip", "application/octet-stream", "*/*")) } catch (_: Throwable) { toast("Не удалось открыть файл") }
        }
    }

    private fun drawerWidthPx(): Float = 300f * resources.displayMetrics.density

    private fun openDrawer() {
        if (drawerOpen) return
        updateChatList()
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
            .setTitle("Yingmao")
            .setMessage(
                "Офлайн-ИИ-ассистент от Librenox.\n\n" +
                    "Версия: 0.1.0\n" +
                    "Модели: Котик Мур (.mur), движок Yingmao («Теневой кот»), добавляются вручную; в APK не вшиты\n" +
                    "Голос: Vosk RU (временно, до Котик Мур-ASR)\n" +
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
                updateChatList()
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
        addMessage(ChatMessage("assistant", "…"))
        val msgIdx = history.size - 1

        genTokens = 0
        genLastUi = 0L
        genStartMs = SystemClock.elapsedRealtime()
        cancelRequested = false
        setBusy(true)
        tvStatus.text = "Читает запрос…"

        uiScope.launch {
            var reply = ""
            try {
                val prompt = withContext(Dispatchers.Default) { preparePromptWithCompaction() }
                reply = generateInto(msgIdx, prompt).trim()
            } catch (t: Throwable) {
                reply = "Ошибка: ${t.message}"
            }

            if (!cancelRequested) {
                val dateAns = Calculator.dateAnswerFor(text)
                if (dateAns != null) reply = dateAns
                val preCalc = Calculator.hintFor(text) ?: Calculator.unitHintFor(text)
                if (preCalc != null) {
                    val valPart = preCalc.substringAfterLast(" = ")
                    if (valPart.isNotEmpty() && !reply.contains(valPart)) reply = preCalc
                }
            }

            if (!cancelRequested) {
                val calcExpr = Calculator.extractTag(reply)
                if (calcExpr != null) {
                    val cv = Calculator.eval(calcExpr)
                    if (cv != null) {
                        val lastUser = history.lastOrNull { it.role == "user" }?.text ?: calcExpr
                        val prompt2 = "<|im_start|>system\n" + settings.systemPrompt + "<|im_end|>\n" +
                            "<|im_start|>user\n" + lastUser + "<|im_end|>\n" +
                            "<|im_start|>system\nКалькулятор: " + calcExpr + " = " + cv + "<|im_end|>\n" +
                            "<|im_start|>assistant\n"
                        try {
                            val r2 = generateInto(msgIdx, prompt2).trim()
                            reply = Calculator.applyTags(Regex("<wiki>.*?</wiki>", RegexOption.DOT_MATCHES_ALL).replace(r2, "")).trim()
                        } catch (t: Throwable) {
                            reply = "Ошибка: ${t.message}"
                        }
                    } else {
                        reply = Calculator.applyTags(reply)
                    }
                    if (reply.isEmpty()) reply = cv?.let { "$calcExpr = $it" } ?: "?"
                }
            }
            if (!cancelRequested) {
                val m = Regex("<wiki>(.*?)</wiki>", RegexOption.DOT_MATCHES_ALL).find(reply)
                if (m != null) {
                    val q = m.groupValues[1].trim()
                    val w = wiki
                    var article = if (w != null) w.search(q) else null
                    var fromWeb = false
                    if (article == null && settings.webSearch) {
                        article = withContext(Dispatchers.IO) { onlineSearch(q) }
                        fromWeb = article != null
                    }
                    if (article != null) {
                        val shortArticle = if (article.length > 520) article.substring(0, 520) + "…" else article
                        val lastUser = history.lastOrNull { it.role == "user" }?.text ?: q
                        val srcLabel = if (fromWeb) "Справка из интернета" else "Справка из Википедии"
                        val prompt2 = "<|im_start|>system\n" + settings.systemPrompt + "<|im_end|>\n" +
                            "<|im_start|>user\n" + lastUser + "<|im_end|>\n" +
                            "<|im_start|>system\n" + srcLabel + ": " + shortArticle + "<|im_end|>\n" +
                            "<|im_start|>assistant\n"
                        history[msgIdx].text = if (fromWeb) "Ищу в интернете…" else "Ищу в Википедии…"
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

            val totalElapsed = ((SystemClock.elapsedRealtime() - genStartMs) / 1000f).coerceAtLeast(0.01f)
            val decodeStart = if (genDecodeStartMs > 0L) genDecodeStartMs else genStartMs
            val elapsed = ((SystemClock.elapsedRealtime() - decodeStart) / 1000f).coerceAtLeast(0.01f)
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
            updateContextBar()
            if (!cancelRequested && settings.ttsEnabled && finalText.length > 1) speak(finalText)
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
        genPhase = 1
        genPrefillDone = 0
        genPrefillTotal = countTokens(prompt)
        genPrefillStartMs = SystemClock.elapsedRealtime()
        genDecodeStartMs = 0L

        // Живой статус: таймер тикает сам, чтобы было видно, что модель не зависла.
        val ticker = uiScope.launch {
            while (genPhase != 0) {
                val now = SystemClock.elapsedRealtime()
                val text = if (genPhase == 1) {
                    val el = ((now - genPrefillStartMs) / 1000f).coerceAtLeast(0.01f)
                    val sp = if (genPrefillDone > 0) genPrefillDone / el else 0f
                    String.format(Locale.US, "Читает запрос… %d/%d ток • %.1f с • %.1f ток/с",
                        genPrefillDone, genPrefillTotal, el, sp)
                } else {
                    val el = ((now - genDecodeStartMs) / 1000f).coerceAtLeast(0.01f)
                    String.format(Locale.US, "Печатает… %d ток • %.1f с • %.1f ток/с",
                        genTokens, el, genTokens / el)
                }
                tvStatus.text = text
                delay(350)
            }
        }

        val cb = object : MurBridge.TokenCallback {
            override fun onPrefill(done: Int, total: Int) {
                genPrefillDone = done
                genPrefillTotal = total
            }

            override fun onToken(piece: String) {
                val now0 = SystemClock.elapsedRealtime()
                if (genPhase == 1) {
                    genPhase = 2
                    genDecodeStartMs = now0
                }
                sb.append(piece)
                genTokens++
                val now = SystemClock.elapsedRealtime()
                if (now - genLastUi >= 70 || piece.contains("\n")) {
                    genLastUi = now
                    val snapshot = sb.toString()
                    val el = ((now - genDecodeStartMs) / 1000f).coerceAtLeast(0.01f)
                    uiScope.launch {
                        if (msgIdx < history.size) {
                            history[msgIdx].text = snapshot
                            adapter.notifyItemChanged(msgIdx)
                            rv.scrollToPosition(history.size - 1)
                        }
                        tvStatus.text = String.format(Locale.US, "Печатает… %d ток • %.1f с • %.1f ток/с",
                            genTokens, el, genTokens / el)
                    }
                }
            }
        }
        val out = MurBridge.generateStream(
            handle, prompt,
            maxTokens = settings.maxTokens,
            temp = settings.temperature,
            topK = 40,
            topP = settings.topP,
            repeatPenalty = 1.1f,
            callback = cb
        )
        genPhase = 0
        ticker.cancel()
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
        try { tts?.stop() } catch (_: Throwable) {}
        MurBridge.cancel(handle)
        tvStatus.text = "Останавливаю…"
    }

    private fun httpGet(url: String, timeoutMs: Int = 8000): String? {
        return try {
            val c = URL(url).openConnection() as HttpURLConnection
            c.connectTimeout = timeoutMs; c.readTimeout = timeoutMs
            c.setRequestProperty("User-Agent", "YingmaoMobile/0.1 (Librenox; offline-first)")
            c.inputStream.use { it.readBytes().toString(Charsets.UTF_8) }
        } catch (_: Throwable) { null }
    }

    /** Онлайн-поиск: Википедия (ru) → краткие выдержки; если не вышло, DuckDuckGo Instant Answer. */
    private fun onlineSearch(query: String): String? {
        try {
            val q = URLEncoder.encode(query, "UTF-8")
            val sJson = httpGet("https://ru.wikipedia.org/w/api.php?action=query&list=search&srsearch=$q&format=json&srlimit=2&utf8=1") ?: return null
            val titles = org.json.JSONArray()
            val sObj = JSONObject(sJson)
            val arr = sObj.optJSONObject("query")?.optJSONArray("search")
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    arr.optJSONObject(i)?.optString("title")?.let { titles.put(it) }
                }
            }
            val out = StringBuilder()
            for (i in 0 until titles.length()) {
                val title = titles.optString(i)
                if (title.isBlank()) continue
                val tEnc = URLEncoder.encode(title, "UTF-8")
                val sum = httpGet("https://ru.wikipedia.org/api/rest_v1/page/summary/$tEnc") ?: continue
                val so = JSONObject(sum)
                val ex = so.optString("extract", "")
                if (ex.isNotBlank()) out.append(title).append(": ").append(ex).append("\n\n")
            }
            if (out.isNotBlank()) return out.toString().trim().take(1500)
            // DuckDuckGo Instant Answer
            val ddg = httpGet("https://api.duckduckgo.com/?q=$q&format=json&no_html=1&skip_disambig=1")
            if (ddg != null) {
                val d = JSONObject(ddg)
                val abs = d.optString("AbstractText", "")
                if (abs.isNotBlank()) return (d.optString("Heading", "") + ": " + abs).trim().take(1200)
            }
        } catch (_: Throwable) {}
        return null
    }

    private fun speak(text: String) {
        if (!settings.ttsEnabled) return
        try {
            if (ttsReady && tts != null) {
                tts?.language = Locale("ru", "RU")
                tts?.speak(text.take(700), TextToSpeech.QUEUE_FLUSH, null, "kotik")
            }
        } catch (_: Throwable) {}
    }

    private fun writeChatExport(uri: Uri) {
        try {
            val sb = StringBuilder()
            for (m in history) {
                val who = if (m.role == "user") "Вы" else "Котик"
                sb.append(who).append(": ").append(m.text).append("\n\n")
            }
            contentResolver.openOutputStream(uri)?.use { it.write(sb.toString().toByteArray(Charsets.UTF_8)) }
            toast("Переписка экспортирована")
        } catch (t: Throwable) { toast("Ошибка экспорта: ${t.message}") }
    }

    private fun writeBackup(uri: Uri) {
        try {
            saveHistory()
            contentResolver.openOutputStream(uri)?.use { out ->
                ZipOutputStream(out).use { zip ->
                    fun put(name: String, data: ByteArray) {
                        zip.putNextEntry(ZipEntry(name)); zip.write(data); zip.closeEntry()
                    }
                    val cf = chatsFile()
                    if (cf.exists()) put("chats.json", cf.readBytes())
                    val sf = File(filesDir.parentFile, "shared_prefs/kotik_settings.xml")
                    if (sf.exists()) put("kotik_settings.xml", sf.readBytes())
                    val att = File(filesDir, "attachments")
                    if (att.isDirectory) att.listFiles()?.forEach { f -> if (f.isFile) put("attachments/${f.name}", f.readBytes()) }
                }
            }
            toast("Резервная копия сохранена")
        } catch (t: Throwable) { toast("Ошибка копии: ${t.message}") }
    }

    private fun restoreBackup(uri: Uri) {
        try {
            contentResolver.openInputStream(uri)?.use { inp ->
                ZipInputStream(inp).use { zip ->
                    var e = zip.nextEntry
                    while (e != null) {
                        val name = e.name
                        val bytes = zip.readBytes()
                        when {
                            name == "chats.json" -> chatsFile().writeBytes(bytes)
                            name == "kotik_settings.xml" -> File(filesDir.parentFile, "shared_prefs/kotik_settings.xml").writeBytes(bytes)
                            name.startsWith("attachments/") -> {
                                val dir = File(filesDir, "attachments"); dir.mkdirs()
                                File(dir, name.removePrefix("attachments/")).writeBytes(bytes)
                            }
                        }
                        zip.closeEntry()
                        e = zip.nextEntry
                    }
                }
            }
            settings = AppSettings(this)
            loadHistory()
            updateContextBar()
            toast("Копия восстановлена")
        } catch (t: Throwable) { toast("Ошибка восстановления: ${t.message}") }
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

    private fun countTokens(text: String): Int =
        if (handle == 0L) text.length / 3 else MurBridge.countTokens(handle, text)

    private fun promptTokens(prompt: String): Int = countTokens(prompt)

    /** Показывает, сколько контекста занято (в процентах и токенах). */
    private fun updateContextBar(tokens: Int = -1) {
        if (!::tvCtx.isInitialized) return
        val ctx = settings.contextLength.coerceAtLeast(1)
        val t = if (tokens >= 0) tokens else countTokens(buildPrompt())
        val pct = ((t * 100f) / ctx).toInt().coerceIn(0, 100)
        tvCtx.text = String.format(Locale.US, "Контекст: %d%% (%d / %d ток)", pct, t, ctx)
    }

    /** Промпт: системный промпт + резюме старой части диалога + столько последних сообщений, сколько влезает в контекст. */
    private fun buildPrompt(): String {
        val sb = StringBuilder()
        sb.append("<|im_start|>system\n")
            .append(settings.systemPrompt)
            .append("<|im_end|>\n")
        val summary = currentSummary
        if (summary.isNotBlank()) {
            sb.append("<|im_start|>system\nКраткое содержание предыдущей части диалога: ")
                .append(summary)
                .append("<|im_end|>\n")
        }
        val maxPromptTokens = (settings.contextLength - settings.maxTokens - 16).coerceAtLeast(96)
        var used = countTokens(sb.toString())
        val recent = mutableListOf<ChatMessage>()
        for (m in history.asReversed()) {
            if (m.text.isBlank() || m.text == "…") continue
            val piece = "<|im_start|>${m.role}\n${m.text}<|im_end|>\n"
            val n = countTokens(piece)
            if (recent.isNotEmpty() && used + n > maxPromptTokens) break
            recent.add(m)
            used += n
            if (recent.size >= 24) break
        }
        for (m in recent.asReversed()) {
            sb.append("<|im_start|>").append(m.role).append("\n")
                .append(m.text).append("<|im_end|>\n")
        }
        val lastUserText = history.lastOrNull { it.role == "user" }?.text
        if (lastUserText != null) {
            val calcHint = Calculator.hintFor(lastUserText) ?: Calculator.unitHintFor(lastUserText)
            if (calcHint != null) {
                sb.append("<|im_start|>system\nКалькулятор: ").append(calcHint)
                    .append(". Обязательно используй это точное значение в ответе.<|im_end|>\n")
            }
        }
        sb.append("<|im_start|>assistant\n")
        return sb.toString()
    }

    /** Сжатие контекста как в ИИ-ассистентах: модель пересказывает старую часть диалога, старая история заменяется резюме. */
    private fun summarizeHistoryOld(): String {
        val old = history.dropLast(3).filter { it.text.isNotBlank() && it.text != "…" }
        if (old.isEmpty()) return ""
        val maxBodyChars = ((settings.contextLength - settings.maxTokens - 160) * 2).coerceAtLeast(600)
        val body = StringBuilder()
        for (m in old) {
            val who = if (m.role == "user") "Пользователь" else "Котик"
            body.append(who).append(": ").append(m.text.trim().take(700)).append("\n")
        }
        var text = body.toString()
        if (text.length > maxBodyChars) text = text.takeLast(maxBodyChars)
        val p = StringBuilder()
        p.append("<|im_start|>system\nТы — Котик Мур, дружелюбный русскоязычный ИИ-ассистент от Librenox. ")
            .append("Сократи предыдущую часть диалога в краткое резюме на 3–6 предложений по-русски: ")
            .append("главные факты, имена, числа, вопросы пользователя и выводы. Только резюме, без лишних слов.<|im_end|>\n")
        if (currentSummary.isNotBlank()) {
            p.append("<|im_start|>system\nПрежнее резюме: ").append(currentSummary).append("<|im_end|>\n")
        }
        p.append("<|im_start|>user\nДиалог для сокращения:\n").append(text).append("<|im_end|>\n")
        p.append("<|im_start|>assistant\n")
        return MurBridge.generate(
            handle, p.toString(),
            maxTokens = minOf(200, settings.maxTokens),
            temp = 0.3f, topK = 20, topP = 0.9f, repeatPenalty = 1.1f
        ).trim()
    }

    /** Перед отправкой: если контекст заполнен >75%, сжимаем старую часть истории. */
    private fun preparePromptWithCompaction(): String {
        val ctx = settings.contextLength
        var prompt = buildPrompt()
        var tokens = promptTokens(prompt)
        val limit = (ctx * 0.75f).toInt()
        if (tokens > limit && history.size > 4) {
            uiScope.launch { tvStatus.text = "Сжимаю контекст…" }
            val summary = summarizeHistoryOld()
            if (summary.isNotBlank()) {
                currentSummary = if (currentSummary.isBlank()) summary
                    else (currentSummary + " " + summary).takeLast(1500)
                // оставляем последние сообщения, которые влезают в ~40% контекста
                val keep = mutableListOf<ChatMessage>()
                var used = 0
                val keepBudget = (ctx * 0.4f).toInt()
                for (m in history.asReversed()) {
                    if (m.text.isBlank() || m.text == "…") continue
                    val n = countTokens(m.text) + 8
                    if (keep.isNotEmpty() && used + n > keepBudget) break
                    keep.add(m)
                    used += n
                    if (keep.size >= 6) break
                }
                val kept = keep.asReversed().toMutableList()
                history.clear()
                history.addAll(kept)
                uiScope.launch {
                    adapter.notifyDataSetChanged()
                    saveHistory()
                    rv.scrollToPosition(history.size - 1)
                }
            }
            prompt = buildPrompt()
            tokens = promptTokens(prompt)
        }
        val shown = tokens
        uiScope.launch { updateContextBar(shown) }
        return prompt
    }

    private fun newChat() {
        if (busy) {
            toast("Котик ещё отвечает…")
            return
        }
        saveHistory()
        val s = ChatSession(java.util.UUID.randomUUID().toString(), "Новый чат", System.currentTimeMillis(), "", mutableListOf())
        chats.add(0, s)
        currentChatId = s.id
        history.clear()
        adapter.notifyDataSetChanged()
        addGreeting()
        saveHistory()
        updateChatList()
        updateContextBar()
        if (modelReady) tvStatus.text = getString(R.string.model_ready)
        else tvStatus.text = getString(R.string.no_model)
    }

    private fun switchChat(id: String) {
        if (busy) {
            toast("Котик ещё отвечает…")
            return
        }
        if (id == currentChatId) return
        saveHistory()
        val s = chats.firstOrNull { it.id == id } ?: return
        currentChatId = id
        history.clear()
        history.addAll(s.messages)
        if (history.isEmpty()) addGreeting()
        adapter.notifyDataSetChanged()
        if (history.isNotEmpty()) rv.scrollToPosition(history.size - 1)
        saveHistory()
        updateChatList()
        updateContextBar()
    }

    private fun updateChatList() {
        if (!::drawerChats.isInitialized) return
        drawerChats.removeAllViews()
        val sorted = chats.sortedByDescending { it.updated }
        for (s in sorted) {
            val tv = TextView(this)
            val title = if (s.title.isBlank()) "Новый чат" else s.title
            tv.text = title
            tv.textSize = 15f
            tv.setPadding(54, 26, 20, 26)
            tv.isSingleLine = true
            tv.ellipsize = android.text.TextUtils.TruncateAt.END
            tv.setTextColor(if (s.id == currentChatId) ContextCompat.getColor(this, R.color.kotik_primary) else ContextCompat.getColor(this, R.color.kotik_text))
            if (s.id == currentChatId) tv.setTypeface(null, android.graphics.Typeface.BOLD)
            val ta = android.util.TypedValue()
            theme.resolveAttribute(android.R.attr.selectableItemBackground, ta, true)
            tv.setBackgroundResource(ta.resourceId)
            tv.setOnClickListener {
                switchChat(s.id)
                closeDrawer()
            }
            drawerChats.addView(tv)
        }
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
        val cbWeb = CheckBox(this)
        cbWeb.text = "Интернет-поиск, если нет в офлайн-Википедии"
        cbWeb.isChecked = settings.webSearch
        cbWeb.setPadding(0, 16, 0, 0)
        (view as? LinearLayout)?.addView(cbWeb)
        val cbTts = CheckBox(this)
        cbTts.text = "Озвучивать ответы (системный TTS)"
        cbTts.isChecked = settings.ttsEnabled
        cbTts.setPadding(0, 8, 0, 8)
        (view as? LinearLayout)?.addView(cbTts)
        val oldCtx = settings.contextLength

        val dlg = AlertDialog.Builder(this)
            .setTitle("Настройки Котика")
            .setView(view)
            .setPositiveButton("Сохранить") { _, _ ->
                settings.temperature = 0.1f + sbTemp.progress / 100f
                settings.maxTokens = etMaxTokens.text.toString().toIntOrNull()?.coerceIn(32, 512) ?: 160
                settings.contextLength = etCtxLen.text.toString().toIntOrNull()?.coerceIn(256, 4096) ?: 1024
                settings.systemPrompt = etSystem.text.toString().trim().ifEmpty { AppSettings.DEFAULT_SYSTEM_PROMPT }
                settings.webSearch = cbWeb.isChecked
                settings.ttsEnabled = cbTts.isChecked
                if (!cbTts.isChecked) try { tts?.stop() } catch (_: Throwable) {}
                toast("Сохранено")
                if (settings.contextLength != oldCtx && modelReady) {
                    val f = File(modelsDir(), settings.selectedModel)
                    if (f.exists()) loadModel(f)
                } else {
                    updateContextBar()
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

    private fun chatsFile() = File(filesDir, "chats.json")

    private fun loadHistory() {
        chats.clear()
        try {
            val f = chatsFile()
            if (f.exists()) {
                val root = JSONObject(f.readText(Charsets.UTF_8))
                val arr = root.optJSONArray("chats") ?: JSONArray()
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    val msgs = mutableListOf<ChatMessage>()
                    val ma = o.optJSONArray("messages") ?: JSONArray()
                    for (j in 0 until ma.length()) {
                        val mo = ma.getJSONObject(j)
                        msgs.add(ChatMessage(mo.optString("role", "user"), mo.optString("text", ""), mo.optLong("time", System.currentTimeMillis())))
                    }
                    chats.add(ChatSession(
                        o.optString("id", java.util.UUID.randomUUID().toString()),
                        o.optString("title", "Новый чат"),
                        o.optLong("updated", 0L),
                        o.optString("summary", ""),
                        msgs
                    ))
                }
                currentChatId = root.optString("current", chats.firstOrNull()?.id ?: "")
            }
        } catch (_: Throwable) {
        }
        // Миграция старого одиночного history.json
        if (chats.isEmpty()) {
            val msgs = mutableListOf<ChatMessage>()
            try {
                val old = File(filesDir, "history.json")
                if (old.exists()) {
                    val arr = JSONArray(old.readText(Charsets.UTF_8))
                    for (i in 0 until arr.length()) {
                        val o = arr.getJSONObject(i)
                        msgs.add(ChatMessage(o.optString("role", "user"), o.optString("text", ""), o.optLong("time", System.currentTimeMillis())))
                    }
                }
            } catch (_: Throwable) {
            }
            val s = ChatSession(java.util.UUID.randomUUID().toString(), "Новый чат", System.currentTimeMillis(), "", msgs)
            chats.add(s)
            currentChatId = s.id
        }
        if (chats.none { it.id == currentChatId }) currentChatId = chats.first().id
        val cur = currentChat()!!
        history.clear()
        history.addAll(cur.messages)
        if (history.isEmpty()) addGreeting()
        adapter.notifyDataSetChanged()
        if (history.isNotEmpty()) rv.scrollToPosition(history.size - 1)
        saveHistory()
        updateChatList()
    }

    private fun saveHistory() {
        try {
            val cur = currentChat() ?: return
            val slice = if (history.size > 100) history.subList(history.size - 100, history.size) else history
            cur.messages.clear()
            cur.messages.addAll(slice)
            if (cur.title.isBlank() || cur.title == "Новый чат") {
                val firstUser = history.firstOrNull { it.role == "user" && it.text.isNotBlank() && it.text != "…" }
                if (firstUser != null) cur.title = firstUser.text.trim().replace("\n", " ").take(30)
            }
            cur.updated = System.currentTimeMillis()
            val arr = JSONArray()
            for (s in chats) {
                val ma = JSONArray()
                for (m in s.messages) {
                    ma.put(JSONObject().put("role", m.role).put("text", m.text).put("time", m.time))
                }
                arr.put(JSONObject()
                    .put("id", s.id)
                    .put("title", s.title)
                    .put("updated", s.updated)
                    .put("summary", s.summary)
                    .put("messages", ma))
            }
            val root = JSONObject().put("current", currentChatId).put("chats", arr)
            chatsFile().writeText(root.toString(), Charsets.UTF_8)
        } catch (_: Throwable) {
        }
    }

    private fun handleAttach(uri: Uri) {
        uiScope.launch {
            val res = withContext(Dispatchers.IO) {
                try {
                    var name = "file"
                    contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                        if (c.moveToFirst()) c.getString(0)?.let { if (it.isNotBlank()) name = it }
                    }
                    val mime = contentResolver.getType(uri) ?: ""
                    if (mime.startsWith("image/")) {
                        val dir = File(filesDir, "attachments")
                        dir.mkdirs()
                        val safe = name.replace(Regex("[^A-Za-z0-9._-]"), "_")
                        val dst = File(dir, safe)
                        contentResolver.openInputStream(uri)?.use { inp ->
                            FileOutputStream(dst).use { out -> inp.copyTo(out) }
                        }
                        Triple("img", dst.absolutePath, name)
                    } else {
                        val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: ByteArray(0)
                        val text = String(bytes, Charsets.UTF_8).trim()
                        Triple("text", text, name)
                    }
                } catch (t: Throwable) {
                    Triple("err", t.message ?: "ошибка", "")
                }
            }
            when (res.first) {
                "img" -> toast("Фото «${res.third}» сохранено, но модель пока не видит изображения — зрение подключим с VL.")
                "text" -> {
                    val text = res.second
                    if (text.isBlank()) {
                        toast("Файл пустой или не текст")
                    } else {
                        val limit = minOf(4000, settings.contextLength * 3)
                        val body = if (text.length > limit) text.substring(0, limit) + "… (обрезано)" else text
                        val prefix = "Содержимое файла ${res.third}:\n"
                        val cur = etInput.text.toString().trim()
                        val ins = "$prefix$body"
                        etInput.setText(if (cur.isEmpty()) ins else "$cur\n$ins")
                        etInput.setSelection(etInput.text.length)
                        toast("Файл добавлен в поле ввода")
                    }
                }
                else -> toast("Не удалось прочитать файл: ${res.second}")
            }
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
        voiceCommitted.setLength(0)
        fun render(current: String) {
            val parts = listOf(previous, voiceCommitted.toString().trim(), current.trim()).filter { it.isNotEmpty() }
            etInput.setText(parts.joinToString(" "))
            etInput.setSelection(etInput.text.length)
        }
        s.start(object : SpeechInput.Callback {
            override fun onPartial(text: String) {
                render(text)
            }

            override fun onResult(text: String) {
                if (text.isNotBlank()) {
                    if (voiceCommitted.isNotEmpty()) voiceCommitted.append(' ')
                    voiceCommitted.append(text.trim())
                }
                render("")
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
        if (busy && handle != 0L) MurBridge.cancel(handle)
        if (listening) speech?.stop()
        speech?.destroy()
        speech = null
        try { tts?.stop(); tts?.shutdown() } catch (_: Throwable) {}
        tts = null
        wiki?.close()
        wiki = null
        MurBridge.free(handle)
        handle = 0L
        uiScope.cancel()
        super.onDestroy()
    }
}
