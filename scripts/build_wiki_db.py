#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Собирает компактную офлайн-Википедию (SQLite) для KotikMur.
Источник: wikimedia/wikipedia 20231101.ru shard parquet.
Таблицы: articles(id, title, text) + terms(term, aid, weight) с индексом по term.
"""
import re, sqlite3, sys, os
sys.path.insert(0, '/tmp/opencode/pylibs')
import pyarrow.parquet as pq

SRC = sys.argv[1] if len(sys.argv) > 1 else '/mnt/a/wiki_small/ruwiki_00001.parquet'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/mnt/a/wiki_small/wiki_ru.sqlite'
MAX_ARTICLES = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
MAX_CHARS = 700

TOKEN_RE = re.compile(r'[а-яёa-z0-9]{2,}', re.I)
STOP = set('''и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь эту сказать всех никогда сегодня можно при наконец два об другой хоть после над больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между'''.split())

def norm(s):
    return s.lower().replace('ё', 'е')

def stem(t):
    return t[:-2] if len(t) > 4 else t

def tokens(s):
    return [stem(t) for t in TOKEN_RE.findall(norm(s)) if t not in STOP and len(t) >= 3]

def main():
    if os.path.exists(OUT): os.remove(OUT)
    db = sqlite3.connect(OUT)
    db.execute('PRAGMA journal_mode=OFF')
    db.execute('PRAGMA synchronous=OFF')
    db.execute('CREATE TABLE articles(id INTEGER PRIMARY KEY, title TEXT, text TEXT)')
    db.execute('CREATE TABLE terms(term TEXT, aid INTEGER, weight INTEGER)')
    pf = pq.ParquetFile(SRC)
    n = 0
    batch = []
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=['title', 'text'])
        for row in tbl.to_pylist():
            title = (row.get('title') or '').strip()
            text = (row.get('text') or '').strip()
            if len(text) < 300 or not title:
                continue
            # первый абзац до 700 символов
            cut = text[:MAX_CHARS]
            if len(text) > MAX_CHARS:
                p = cut.rfind('. ')
                if p > 250:
                    cut = cut[:p + 1]
                else:
                    sp = cut.rfind(' ')
                    if sp > 0: cut = cut[:sp] + '…'
            aid = n + 1
            batch.append((aid, title, cut))
            for t in set(tokens(title)):
                db.execute('INSERT INTO terms VALUES(?,?,?)', (t, aid, 3))
            for t in set(tokens(cut)):
                db.execute('INSERT INTO terms VALUES(?,?,?)', (t, aid, 1))
            n += 1
            if n >= MAX_ARTICLES:
                break
        if n >= MAX_ARTICLES:
            break
        db.commit()
    for aid, title, cut in batch:
        db.execute('INSERT INTO articles VALUES(?,?,?)', (aid, title, cut))
    db.commit()
    db.execute('CREATE INDEX idx_terms_term ON terms(term)')
    db.execute('CREATE INDEX idx_terms_aid ON terms(aid)')
    db.commit()
    db.execute('VACUUM')
    db.close()
    print('DONE articles=', n, 'size=', os.path.getsize(OUT), flush=True)

if __name__ == '__main__':
    main()
