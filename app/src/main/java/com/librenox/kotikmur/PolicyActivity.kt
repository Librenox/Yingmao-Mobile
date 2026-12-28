package com.librenox.kotikmur

import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity

/** Политика конфиденциальности и сведения о приложении. */
class PolicyActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_policy)
        supportActionBar?.hide()
        findViewById<android.view.View>(R.id.btnBack).setOnClickListener { finish() }
    }
}
