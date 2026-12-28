package com.librenox.kotikmur

import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.RecyclerView
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class ChatAdapter(
    private val items: List<ChatMessage>,
    private val onCopy: (String) -> Unit
) : RecyclerView.Adapter<ChatAdapter.VH>() {

    class VH(view: View) : RecyclerView.ViewHolder(view) {
        val bubble: LinearLayout = view.findViewById(R.id.bubble)
        val tv: TextView = view.findViewById(R.id.tvMessage)
        val meta: TextView = view.findViewById(R.id.tvMeta)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH {
        val v = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_message, parent, false)
        return VH(v)
    }

    override fun onBindViewHolder(holder: VH, position: Int) {
        val msg = items[position]
        val ctx = holder.itemView.context
        val isUser = msg.role == "user"

        holder.tv.text = msg.text
        val fmt = SimpleDateFormat("HH:mm", Locale.getDefault())
        holder.meta.text = if (isUser) fmt.format(Date(msg.time)) else "Котик · ${fmt.format(Date(msg.time))}"

        val lp = holder.bubble.layoutParams as FrameLayout.LayoutParams
        lp.gravity = if (isUser) Gravity.END else Gravity.START
        holder.bubble.layoutParams = lp

        val color = if (isUser)
            ContextCompat.getColor(ctx, R.color.kotik_user)
        else
            ContextCompat.getColor(ctx, R.color.kotik_assistant)

        val bg = GradientDrawable()
        bg.shape = GradientDrawable.RECTANGLE
        val r = 18f * ctx.resources.displayMetrics.density
        bg.cornerRadii = floatArrayOf(
            r, r,
            r, r,
            if (isUser) 4f else r, if (isUser) 4f else r,
            if (isUser) r else 4f, if (isUser) r else 4f
        )
        bg.setColor(color)
        if (!isUser) {
            bg.setStroke((1f * ctx.resources.displayMetrics.density).toInt().coerceAtLeast(1),
                ContextCompat.getColor(ctx, R.color.kotik_stroke))
        }
        holder.bubble.background = bg

        holder.bubble.setOnClickListener { onCopy(msg.text) }
        holder.bubble.setOnLongClickListener {
            onCopy(msg.text)
            true
        }
    }

    override fun getItemCount(): Int = items.size
}
