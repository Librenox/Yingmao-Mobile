package com.librenox.kotikmur

import java.util.Locale
import kotlin.math.*

/** Безопасный калькулятор: арифметика + тег <calc>...</calc>. Без eval. */
object Calculator {
    private const val PI = 3.14159265358979323846
    private const val E = 2.71828182845904523536

    private class Parser(private val s: String) {
        var i = 0
        var ok = true

        fun skip() { while (i < s.length && s[i].isWhitespace()) i++ }
        fun eat(c: Char): Boolean { skip(); if (i < s.length && s[i] == c) { i++; return true }; return false }

        fun parse(): Double { val v = expr(); skip(); if (i != s.length) ok = false; return v }

        fun expr(): Double {
            var v = term()
            while (true) {
                skip()
                if (i < s.length && (s[i] == '+' || s[i] == '-')) {
                    val op = s[i++]; val r = term()
                    v = if (op == '+') v + r else v - r
                } else break
            }
            return v
        }

        fun term(): Double {
            var v = power()
            while (true) {
                skip()
                if (i < s.length && (s[i] == '*' || s[i] == '/' || s[i] == '%')) {
                    val op = s[i++]; val r = power()
                    if (op == '*') v *= r
                    else if (op == '/') { if (abs(r) < 1e-15) { ok = false; return 0.0 }; v /= r }
                    else { if (abs(r) < 1e-15) { ok = false; return 0.0 }; v %= r }
                } else break
            }
            return v
        }

        fun power(): Double {
            val v = unary(); skip()
            if (i < s.length && s[i] == '^') { i++; return v.pow(power()) }
            return v
        }

        fun unary(): Double {
            skip()
            if (i < s.length && (s[i] == '+' || s[i] == '-')) { val op = s[i++]; val v = unary(); return if (op == '-') -v else v }
            return primary()
        }

        fun primary(): Double {
            skip()
            if (i >= s.length) { ok = false; return 0.0 }
            if (s[i] == '(') { i++; val v = expr(); if (!eat(')')) ok = false; return v }
            if (s[i].isLetter()) {
                val st = i
                while (i < s.length && (s[i].isLetterOrDigit())) i++
                val name = s.substring(st, i).lowercase(Locale.ROOT)
                return when (name) {
                    "pi" -> PI
                    "e" -> E
                    "sqrt" -> { val v = primary(); if (v < 0) { ok = false; 0.0 } else sqrt(v) }
                    "abs" -> abs(primary())
                    "round" -> round(primary())
                    "floor" -> floor(primary())
                    "ceil" -> ceil(primary())
                    "sin" -> sin(primary())
                    "cos" -> cos(primary())
                    "tan" -> tan(primary())
                    "ln" -> { val v = primary(); if (v <= 0) { ok = false; 0.0 } else ln(v) }
                    "log" -> { val v = primary(); if (v <= 0) { ok = false; 0.0 } else log10(v) }
                    else -> { ok = false; 0.0 }
                }
            }
            val st = i
            var dot = false
            while (i < s.length && (s[i].isDigit() || s[i] == '.' || s[i] == ',')) {
                if (s[i] == '.' || s[i] == ',') { if (dot) break; dot = true; i++ } else i++
            }
            if (i == st) { ok = false; return 0.0 }
            val num = s.substring(st, i).replace(',', '.')
            return num.toDoubleOrNull() ?: run { ok = false; 0.0 }
        }
    }

    fun format(v: Double): String {
        if (!v.isFinite()) return "ошибка"
        val r = round(v)
        return if (abs(v - r) < 1e-9 && abs(v) < 1e15) String.format(Locale.US, "%.0f", r)
        else String.format(Locale.US, "%.6g", v)
    }

    /** Вычислить выражение; null при ошибке. */
    fun eval(expr: String): String? {
        val e = normalize(expr)
        if (e.isBlank() || e.length > 256) return null
        val p = Parser(e)
        val v = p.parse()
        if (!p.ok || !v.isFinite()) return null
        return format(v)
    }

    private fun normalize(expr: String): String {
        var s = expr.trim()
            .replace("×", "*").replace("÷", "/").replace("х", "*").replace("X", "*")
            .replace("√", "sqrt")
            .replace("умножить на", "*", ignoreCase = true)
            .replace("умножь на", "*", ignoreCase = true)
            .replace("разделить на", "/", ignoreCase = true)
            .replace("раздели на", "/", ignoreCase = true)
            .replace("плюс", "+", ignoreCase = true)
            .replace("минус", "-", ignoreCase = true)
            .replace("в квадрате", "^2", ignoreCase = true)
            .replace("в кубе", "^3", ignoreCase = true)
            .replace("процент", "%", ignoreCase = true)
        // хвостовая пунктуация
        s = s.trimEnd('.', '!', '?', ')', ' ').trimStart()
        // если удалили полезную закрывающую скобку — вернём баланс
        val open = s.count { it == '(' }; val close = s.count { it == ')' }
        if (open > close) s += ")".repeat(open - close)
        return s
    }

    private val TAG = Regex("<calc>(.*?)</calc>", RegexOption.DOT_MATCHES_ALL)

    /** Найти первое выражение <calc>...</calc> в ответе. */
    fun extractTag(text: String): String? = TAG.find(text)?.groupValues?.getOrNull(1)?.trim()?.takeIf { it.isNotEmpty() }

    /** Заменить все <calc>expr</calc> на результат (или "?"). */
    fun applyTags(text: String): String = TAG.replace(text) { m ->
        eval(m.groupValues[1]) ?: "?"
    }

    /** Пред-детект арифметики в вопросе пользователя: вернуть подсказку "выражение = результат". */
    fun hintFor(userText: String): String? {
        val t = userText.replace("\u00A0", " ")
            .replace("умножить на", "*", ignoreCase = true).replace("умножь на", "*", ignoreCase = true)
            .replace("разделить на", "/", ignoreCase = true).replace("раздели на", "/", ignoreCase = true)
            .replace("плюс", "+", ignoreCase = true).replace("минус", "-", ignoreCase = true)
            .replace("×", "*").replace("÷", "/")
        val num = """\(?\s*-?\d+(?:[.,]\d+)?\s*\)?(?:\s*\^\s*-?\d+)?"""
        val op = """[+\-*/^%]"""
        val re = Regex("(?:$num)(?:\\s*$op\\s*(?:$num))+")
        for (m in re.findAll(t)) {
            var e = m.value.trim()
            if (e.length < 3) continue
            // выражение должно содержать оператор не только как знак числа
            if (!Regex("\\d\\s*[+\\-*/^%]\\s*[-\\d(]").containsMatchIn(e)) continue
            val v = eval(e) ?: continue
            return "$e = $v"
        }
        return null
    }

    private data class Unit(val dim: String, val f: Double, val off: Double = 0.0)
    private val UNITS: Map<String, Unit> = buildMap {
        fun add(dim: String, f: Double, off: Double = 0.0, vararg names: String) { for (n in names) put(n, Unit(dim, f, off)) }
        add("len", 0.001, 0.0, "мм", "миллиметр", "миллиметра", "миллиметры", "миллиметров", "mm")
        add("len", 0.01, 0.0, "см", "сантиметр", "сантиметра", "сантиметры", "сантиметров", "cm")
        add("len", 0.1, 0.0, "дм", "дециметр", "дециметра", "дециметров", "dm")
        add("len", 1.0, 0.0, "м", "метр", "метра", "метры", "метров", "m")
        add("len", 1000.0, 0.0, "км", "километр", "километра", "километры", "километров", "km")
        add("len", 1609.344, 0.0, "миля", "мили", "миль", "mile", "miles", "mi")
        add("len", 0.9144, 0.0, "ярд", "ярда", "ярдов", "yard", "yd")
        add("len", 0.3048, 0.0, "фут", "фута", "футов", "foot", "feet", "ft")
        add("len", 0.0254, 0.0, "дюйм", "дюйма", "дюймов", "inch", "in")
        add("mass", 0.000001, 0.0, "мг", "миллиграмм", "миллиграмма", "миллиграммов", "mg")
        add("mass", 0.001, 0.0, "г", "грамм", "грамма", "граммы", "граммов", "g")
        add("mass", 1.0, 0.0, "кг", "килограмм", "килограмма", "килограммы", "килограммов", "kg")
        add("mass", 100.0, 0.0, "центнер", "центнера", "центнеров")
        add("mass", 1000.0, 0.0, "т", "тонна", "тонны", "тонн", "ton", "tonne")
        add("mass", 0.45359237, 0.0, "фунт", "фунта", "фунтов", "pound", "lb", "lbs")
        add("mass", 0.028349523125, 0.0, "унция", "унции", "унций", "ounce", "oz")
        add("time", 1.0, 0.0, "сек", "секунда", "секунды", "секунд", "с", "sec", "s")
        add("time", 60.0, 0.0, "мин", "минута", "минуты", "минут", "min")
        add("time", 3600.0, 0.0, "час", "часа", "часов", "ч", "hour", "hours", "h")
        add("time", 86400.0, 0.0, "сутки", "суток", "день", "дня", "дней", "day", "days")
        add("time", 604800.0, 0.0, "неделя", "недели", "недель", "week", "weeks")
        add("vol", 0.001, 0.0, "мл", "миллилитр", "миллилитра", "миллилитры", "миллилитров", "ml")
        add("vol", 1.0, 0.0, "л", "литр", "литра", "литры", "литров", "l")
        add("vol", 3.785411784, 0.0, "галлон", "галлона", "галлонов", "gallon")
        add("temp", 1.0, 0.0, "c", "°c", "ц", "цельсий", "цельсия", "celsius")
        add("temp", 1.0, 0.0, "f", "°f", "ф", "фарингейт", "фарингейта", "fahrenheit")
        add("temp", 1.0, 0.0, "k", "°k", "к", "кельвин", "кельвина", "kelvin")
        add("data", 1.0, 0.0, "байт", "байта", "байтов", "byte", "bytes", "b")
        add("data", 1024.0, 0.0, "кб", "килобайт", "килобайта", "kb", "kib")
        add("data", 1048576.0, 0.0, "мб", "мегабайт", "мегабайта", "mb", "mib")
        add("data", 1073741824.0, 0.0, "гб", "гигабайт", "гигабайта", "gb", "gib")
    }

    private fun toKelvin(v: Double, u: String): Double = when (u) {
        "c", "°c", "ц", "цельсий", "цельсия", "celsius" -> v + 273.15
        "f", "°f", "ф", "фарингейт", "фарингейта", "fahrenheit" -> (v - 32.0) * 5.0 / 9.0 + 273.15
        else -> v
    }
    private fun fromKelvin(k: Double, u: String): Double = when (u) {
        "c", "°c", "ц", "цельсий", "цельсия", "celsius" -> k - 273.15
        "f", "°f", "ф", "фарингейт", "фарингейта", "fahrenheit" -> (k - 273.15) * 9.0 / 5.0 + 32.0
        else -> k
    }

    /** Перевод единиц: "15 км в метры", "15 km to m", "100 C to F". */
    fun unitHintFor(userText: String): String? {
        val t = userText.replace("\u00A0", " ").trim()
        val re = Regex("""(-?\d+(?:[.,]\d+)?)\s*([°a-zA-Zа-яА-ЯёЁ]+)\s*(?:в|во|to|в\s+единицы|->|→)\s*([°a-zA-Zа-яА-ЯёЁ]+)""", RegexOption.IGNORE_CASE)
        for (m in re.findAll(t)) {
            val num = m.groupValues[1].replace(',', '.').toDoubleOrNull() ?: continue
            val u1 = m.groupValues[2].lowercase(Locale.ROOT).trimEnd('.', ',', '?', '!')
            val u2 = m.groupValues[3].lowercase(Locale.ROOT).trimEnd('.', ',', '?', '!')
            val a = UNITS[u1] ?: continue
            val b = UNITS[u2] ?: continue
            if (a.dim != b.dim) continue
            val res = if (a.dim == "temp") fromKelvin(toKelvin(num, u1), u2)
                      else num * a.f / b.f
            val vs = format(res)
            return "${m.groupValues[1]} ${unitDisplay(u1)} = $vs ${unitDisplay(u2)}"
        }
        return null
    }

    private fun unitDisplay(u: String): String {
        val x = u.lowercase(Locale.ROOT)
        fun has(t: String) = x.contains(t)
        return when {
            has("мм") || has("миллиметр") || x == "mm" -> "мм"
            has("см") || has("сантиметр") || x == "cm" -> "см"
            has("дм") || has("дециметр") || x == "dm" -> "дм"
            has("км") || has("километр") || x == "km" -> "км"
            has("м") || has("метр") || x == "m" -> "м"
            has("мил") || has("mile") || x == "mi" -> "миль"
            has("ярд") || x == "yd" || has("yard") -> "ярд"
            has("фут") || x == "ft" || has("foot") || has("feet") -> "фут"
            has("дюйм") || x == "in" || has("inch") -> "дюйм"
            has("мг") || has("миллиграмм") || x == "mg" -> "мг"
            has("кг") || has("килограмм") || x == "kg" -> "кг"
            has("г") || has("грамм") || x == "g" -> "г"
            has("центнер") -> "ц"
            has("тонн") || x == "т" || x == "ton" || x == "tonne" -> "т"
            has("фунт") || x == "lb" || x == "lbs" || has("pound") -> "фунт"
            has("унци") || x == "oz" || has("ounce") -> "унция"
            has("сек") || x == "с" || x == "s" || x == "sec" -> "сек"
            has("мин") || x == "min" -> "мин"
            has("час") || x == "ч" || x == "h" || has("hour") -> "ч"
            has("сут") || has("день") || has("дня") || has("дней") || x == "day" || x == "days" -> "сут"
            has("недел") || x == "week" || x == "weeks" -> "нед"
            has("галлон") || has("gallon") -> "галлон"
            has("мл") || x == "ml" -> "мл"
            has("л") || x == "l" -> "л"
            has("цельс") || x == "c" || x == "°c" || x == "ц" -> "°C"
            has("фаринг") || x == "f" || x == "°f" || x == "ф" -> "°F"
            has("кельвин") || x == "k" || x == "°k" || x == "к" -> "K"
            has("байт") || has("byte") || x == "b" -> "Б"
            has("кб") || has("килобайт") || x == "kb" || x == "kib" -> "КБ"
            has("мб") || has("мегабайт") || x == "mb" || x == "mib" -> "МБ"
            has("гб") || has("гигабайт") || x == "gb" || x == "gib" -> "ГБ"
            else -> u
        }
    }

    /** Ответы на вопросы о текущей дате/годе/времени (инструмент даты). */
    fun dateAnswerFor(userText: String): String? {
        val t = userText.lowercase(Locale.ROOT)
        fun has(x: String) = t.contains(x)
        val askDate = has("сегодня дата") || has("сегодняшняя дата") || has("какая дата") || has("какое сегодня число") ||
            has("сегодня число") || has("какое число") || has("сегодня день") || has("день недели") || has("какой сегодня день")
        val askYear = has("сейчас год") || has("сегодня год") || has("какой год") || has("какой сейчас год") || has("текущий год")
        val askTime = has("который час") || has("сколько времени") || has("текущее время")
        if (!askDate && !askYear && !askTime) return null
        val cal = java.util.Calendar.getInstance()
        val months = arrayOf("января","февраля","марта","апреля","мая","июня","июля","августа","сентября","октября","ноября","декабря")
        val days = arrayOf("воскресенье","понедельник","вторник","среда","четверг","пятница","суббота")
        val y = cal.get(java.util.Calendar.YEAR)
        return when {
            askTime && !askDate && !askYear -> String.format(Locale.US, "Сейчас %02d:%02d.", cal.get(java.util.Calendar.HOUR_OF_DAY), cal.get(java.util.Calendar.MINUTE))
            askYear && !askDate -> "Сейчас $y год."
            else -> "Сегодня ${cal.get(java.util.Calendar.DAY_OF_MONTH)} ${months[cal.get(java.util.Calendar.MONTH)]} $y года, ${days[cal.get(java.util.Calendar.DAY_OF_WEEK) - 1]}."
        }
    }
}
