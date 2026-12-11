# Xeno - hybrid local/cloud desktop AI assistant.

import sys
import math
import os
import re
import time
import json
import socket
import base64
import sqlite3
import calendar
import random
import threading
import subprocess
import tempfile
import urllib.request
import urllib.parse
from datetime import datetime, timedelta

import numpy as np
import speech_recognition as sr
import ollama
from google import genai
from google.genai import types
from google.genai.errors import APIError
from openai import OpenAI, APIStatusError

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QTextEdit, QLabel, QWidget, QFrame, QLineEdit, QDialog,
    QColorDialog, QScrollArea, QComboBox, QFileDialog,
    QListWidget, QListWidgetItem, QTabWidget
)
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QTimer, QPointF
from PyQt6.QtGui import QColor, QPainter, QPen, QBrush

# Helpers for terminal logs, web search, calendar, and voiceprint matching.
_ANSI = {
    "INPUT": "\033[96m",
    "LOGIC": "\033[95m",
    "ROUTE": "\033[92m",
    "CLOUD": "\033[93m",
    "WEB": "\033[94m",
    "MEMORY": "\033[94m",
    "STYLE": "\033[92m",
    "TAGS": "\033[92m",
    "VERIFY": "\033[93m",
    "CAL": "\033[96m",
    "VRAM": "\033[96m",
    "NUDGE": "\033[95m",
    "ERROR": "\033[91m",
    "RESET": "\033[0m",
}

def mon(tag: str, msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    col = _ANSI.get(tag, "")
    rst = _ANSI["RESET"] if col else ""
    print(f"[{ts}] {col}[{tag}]{rst} {msg}", flush=True)

PROVIDER_BASE_URLS = {
    "deepinfra": "https://api.deepinfra.com/v1/openai",
    "xai": "https://api.x.ai/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
}

DEFAULT_PERSONA = (
    "You are Xeno, a concise, sharp, and loyal AI assistant. "
    "Keep replies direct and natural."
)

SOCKET_PATH = "/tmp/xeno.sock"
VOICEPRINT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voiceprint.onnx")
_VOICE_EXTRACTOR = None

def _clean_html(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("&amp;", "&").replace("&quot;", '"').replace("&#x27;", "'").replace("&lt;", "<").replace("&gt;", ">")
    return re.sub(r"\s+", " ", s).strip()

def _domain_of(url: str) -> str:
    try:
        host = urllib.parse.urlparse(url or "").netloc.lower()
        return host[4:] if host.startswith("www.") else (host or "web")
    except Exception:
        return "web"

def md_to_html(text: str) -> str:
    import html as _html
    s = _html.escape(text or "")
    s = re.sub(r"^#{1,3}\s+(.+)$", r"<b>\1</b>", s, flags=re.M)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"^[\-\*]\s+", "&bull; ", s, flags=re.M)
    return s.replace("\n", "<br>")

def _month_by_weekday(y: int, mo: int) -> str:
    ns = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    cols = {n: [] for n in ns}
    for w in calendar.monthcalendar(y, mo):
        for i, d in enumerate(w):
            if d: cols[ns[i]].append(str(d))
    return f"{calendar.month_name[mo]} {y} -> " + " | ".join(f"{n}: {','.join(cols[n])}" for n in ns)

def get_calendar_data(spec: str) -> str:
    spec = (spec or "").strip().lower()
    if not spec: return ""
    now = datetime.now()
    anc = f"Today: {now.strftime('%A, %b %d, %Y')} | Yesterday: {(now-timedelta(days=1)).strftime('%A, %b %d, %Y')} | Tomorrow: {(now+timedelta(days=1)).strftime('%A, %b %d, %Y')}"
    m = re.match(r"^(\d{4})-(\d{1,2})$", spec)
    if m and 1 <= int(m.group(1)) <= 9999 and 1 <= int(m.group(2)) <= 12:
        return f"{anc}\n{_month_by_weekday(int(m.group(1)), int(m.group(2)))}"
    prev = now.replace(day=1) - timedelta(days=1)
    return f"{anc}\n{_month_by_weekday(prev.year, prev.month)}\n{_month_by_weekday(now.year, now.month)}"

def web_search(query: str, max_results: int = 5, timelimit: str = None, cross_engine: bool = False) -> str:
    combined = []
    if DDGS is not None:
        tls = [None] if cross_engine else ([timelimit, None] if timelimit else [None])
        for tl in tls:
            try:
                with DDGS() as ddgs:
                    kw = {"max_results": max_results}
                    if tl:
                        kw["timelimit"] = tl
                    rows = list(ddgs.text(query, **kw))
                if rows:
                    out = [
                        f"[{_domain_of(r.get('href') or r.get('url') or '')}] {r.get('title', '')}: {r.get('body', '')}"
                        for r in rows
                    ]
                    mon("WEB", f"DDGS fetched {len(rows)} result(s) (timelimit={tl})")
                    if not cross_engine:
                        return " | ".join(out)[:1600]
                    combined.extend(out)
                    break
            except Exception as e:
                mon("ERROR", f"DDGS error (tl={tl}): {e}")

    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}
    try:
        import xml.etree.ElementTree as ET
        url = "https://www.bing.com/search?format=rss&q=" + urllib.parse.quote_plus(query)
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10) as resp:
            items = ET.fromstring(resp.read()).findall(".//item")[:max_results]
        out = [
            f"[{_domain_of(it.findtext('link') or '')}] {_clean_html(it.findtext('title') or '')}: {_clean_html(it.findtext('description') or '')}"
            for it in items
        ]
        if out:
            mon("WEB", f"Bing RSS fetched {len(out)} result(s)")
            if not cross_engine:
                return " | ".join(out)[:1600]
            combined.extend(out)
    except Exception as e:
        mon("ERROR", f"Bing RSS error: {e}")

    if combined:
        return " | ".join(combined)[:2400]
    mon("ERROR", "All web search backends returned 0 results")
    return ""

def strip_formatting(text: str) -> str:
    text = re.sub(r"[*#`>_~]+", "", text or "")
    return re.sub(r"\s+", " ", text).strip()

def get_voice_extractor():
    global _VOICE_EXTRACTOR
    if _VOICE_EXTRACTOR is None and sherpa_onnx and os.path.exists(VOICEPRINT_MODEL_PATH):
        try:
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=VOICEPRINT_MODEL_PATH,
                num_threads=2,
                debug=False,
                provider="cpu",
            )
            _VOICE_EXTRACTOR = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        except Exception as e:
            mon("ERROR", f"Voiceprint load error: {e}")
    return _VOICE_EXTRACTOR

def extract_voice_embedding(raw_pcm_16k: bytes):
    extractor = get_voice_extractor()
    if extractor is None or len(raw_pcm_16k) < 3200:
        return None
    try:
        samples = np.frombuffer(raw_pcm_16k, dtype=np.int16).astype(np.float32) / 32768.0
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=16000, waveform=samples)
        stream.input_finished()
        if extractor.is_ready(stream):
            emb = extractor.compute(stream)
            return [float(x) for x in emb]
    except Exception as e:
        mon("ERROR", f"Voiceprint compute error: {e}")
    return None

def is_owner_voice(embedding, saved_profile) -> bool:
    if not saved_profile or not isinstance(saved_profile, list) or not embedding:
        return True
    try:
        a = np.array(embedding, dtype=np.float32)
        b = np.array(saved_profile, dtype=np.float32)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        sim = float(np.dot(a, b) / denom)
        return sim >= 0.55
    except Exception:
        return True

def detect_provider(key: str) -> str:
    k = key.strip()
    if k.startswith("AIza"):
        return "gemini"
    if k.startswith("xai-"):
        return "xai"
    if k.startswith("gsk_"):
        return "groq"
    if k.startswith("sk-or-"):
        return "openrouter"
    if k.startswith("sk-di-"):
        return "deepinfra"
    if k.startswith("sk-"):
        return "openai"
    return "deepinfra"

def fetch_deepinfra_models(api_key: str):
    models = []
    try:
        req = urllib.request.Request(
            "https://api.deepinfra.com/v1/models",
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "Xeno/2.6"}
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for m in data.get("data", []):
                mid = m.get("id")
                if mid:
                    models.append(mid)
        if models:
            return models
    except Exception as e:
        mon("ERROR", f"DeepInfra /v1/models error: {e}")

    try:
        req = urllib.request.Request(
            "https://api.deepinfra.com/models/list",
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "Xeno/2.6"}
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for m in data:
                if m.get("reported_type") == "text-generation" and m.get("model_name"):
                    models.append(m["model_name"])
    except Exception as e:
        mon("ERROR", f"DeepInfra /models/list error: {e}")

    return models

# SQLite storage for chat memory, tags, and user settings.
class VaultDB:
    def __init__(self):
        self.lock = threading.Lock()
        self.conn = sqlite3.connect("xeno_memory.db", check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS memory (id INTEGER PRIMARY KEY, timestamp TEXT, role TEXT, content TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS memory_tags ("
            "id INTEGER PRIMARY KEY, date_str TEXT, tags TEXT, summary TEXT, start_id INTEGER, end_id INTEGER)"
        )
        self.conn.commit()

        self.config_file = "xeno_keys.json"
        self.keys = []
        self.accent_color = "#00ffcc"
        self.tts_model = ""
        self.pinned_models = []
        self.selected_model = ""
        self.logic_node_model = "qwen2.5:7b"
        self.style_rules = []
        self.verify_rules = []
        self.jarvis_brain = []
        self.persona = DEFAULT_PERSONA
        self.voice_profile = []
        self.load_config()

    def load_config(self):
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.accent_color = data.get("accent_color", "#00ffcc")
                    self.tts_model = data.get("tts_model", "")
                    self.pinned_models = data.get("pinned_models", [])
                    self.selected_model = data.get("selected_model", "")
                    self.logic_node_model = data.get("logic_node_model", "qwen2.5:7b")
                    self.style_rules = data.get("style_rules", [])
                    self.verify_rules = data.get("verify_rules", [])
                    self.jarvis_brain = data.get("jarvis_brain", [])
                    self.persona = data.get("persona", DEFAULT_PERSONA)
                    vp = data.get("voice_profile", [])
                    self.voice_profile = vp if isinstance(vp, list) else []
                    raw_keys = data.get("keys", [])
                    self.keys = [
                        {
                            "name": k.get("name", ""),
                            "key": k.get("key", ""),
                            "blocked": bool(k.get("blocked", False)),
                            "status_label": k.get("status_label", "")
                        }
                        for k in raw_keys
                    ]
                    return
            except Exception:
                pass
        self.keys = []
        self.pinned_models = []
        self.selected_model = ""
        self.logic_node_model = "qwen2.5:7b"
        self.style_rules = []
        self.verify_rules = []
        self.jarvis_brain = []
        self.persona = DEFAULT_PERSONA
        self.voice_profile = []

    def save_config(self):
        with self.lock:
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump({
                    "accent_color": self.accent_color,
                    "tts_model": self.tts_model,
                    "pinned_models": self.pinned_models,
                    "selected_model": self.selected_model,
                    "logic_node_model": self.logic_node_model,
                    "style_rules": self.style_rules[-10:],
                    "verify_rules": self.verify_rules[-12:],
                    "jarvis_brain": self.jarvis_brain[-15:],
                    "persona": self.persona,
                    "voice_profile": self.voice_profile,
                    "keys": self.keys
                }, f, indent=4)

    def add_style_rule(self, rule: str):
        clean = rule.strip()
        if not clean:
            return
        if not any(r.lower() == clean.lower() for r in self.style_rules):
            self.style_rules.append(clean)
            self.style_rules = self.style_rules[-10:]
            self.save_config()
            mon("STYLE", f"Standing rule added: {clean}")

    def add_verify_rule(self, rule: str):
        clean = strip_formatting(rule)
        if not clean or len(clean) < 8:
            return
        words = lambda s: {w for w in re.findall(r"[a-z]{4,}", s.lower())}
        nw = words(clean)
        for existing in self.verify_rules:
            ew = words(existing)
            if existing.lower() == clean.lower() or (nw and ew and len(nw & ew) / min(len(nw), len(ew)) >= 0.5):
                return
        self.verify_rules.append(clean)
        self.verify_rules = self.verify_rules[-12:]
        self.save_config()
        mon("VERIFY", f"Learned reusable check: {clean}")

    def log(self, role: str, content: str) -> int:
        ts = datetime.now().isoformat()
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO memory (timestamp, role, content) VALUES (?, ?, ?)",
                (ts, role, content)
            )
            self.conn.commit()
            return cur.lastrowid

    def save_tag_entry(self, tags: str, summary: str, start_id: int, end_id: int):
        with self.lock:
            self.conn.execute(
                "INSERT INTO memory_tags (date_str, tags, summary, start_id, end_id) VALUES (?, ?, ?, ?, ?)",
                (datetime.now().strftime("%Y-%m-%d"), tags, summary, start_id, end_id)
            )
            self.conn.commit()

    def get_all_tags(self, limit: int = 80):
        with self.lock:
            cur = self.conn.execute(
                "SELECT id, date_str, tags, summary, start_id, end_id FROM memory_tags ORDER BY id DESC LIMIT ?",
                (limit,)
            )
            return [
                {"id": r[0], "date": r[1], "tags": r[2], "summary": r[3], "start_id": r[4], "end_id": r[5]}
                for r in cur.fetchall()
            ]

    def get_messages_range(self, start_id: int, end_id: int):
        with self.lock:
            cur = self.conn.execute(
                "SELECT id, role, content FROM memory WHERE id BETWEEN ? AND ? ORDER BY id ASC",
                (start_id, end_id)
            )
            return [{"id": r[0], "role": r[1], "content": r[2]} for r in cur.fetchall()]

    def get_raw_chunks(self, exclude_min_id: int = None, chunk_size: int = 16, max_chunks: int = 5):
        with self.lock:
            if exclude_min_id:
                rows = self.conn.execute(
                    "SELECT id, timestamp, role, content FROM memory WHERE id < ? ORDER BY id DESC LIMIT ?",
                    (exclude_min_id, chunk_size * max_chunks)
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT id, timestamp, role, content FROM memory ORDER BY id DESC LIMIT ?",
                    (chunk_size * max_chunks,)
                ).fetchall()
        chunks = []
        for i in range(0, len(rows), chunk_size):
            batch = list(reversed(rows[i:i + chunk_size]))
            chunks.append([{"id": r[0], "date": r[1][:10], "role": r[2], "content": r[3]} for r in batch])
        return chunks

    def get_priority_key(self, provider: str):
        with self.lock:
            for item in self.keys:
                key_str = item["key"].strip()
                if not item["blocked"] and key_str and detect_provider(key_str) == provider:
                    return key_str
        return None

    def get_active_providers_in_order(self):
        seen = []
        with self.lock:
            for item in self.keys:
                key_str = item["key"].strip()
                if not item["blocked"] and key_str:
                    prov = detect_provider(key_str)
                    if prov not in seen:
                        seen.append(prov)
        return seen

    def record_failure(self, key_str, status_label: str):
        with self.lock:
            for item in self.keys:
                if item["key"].strip() == key_str.strip():
                    item["blocked"] = True
                    item["status_label"] = status_label
                    break
        self.save_config()

# SQLite storage for schedules, todos, revisions, and reminders.
class PlannerDB:
    def __init__(self):
        self.lock = threading.Lock()
        self.conn = sqlite3.connect("xeno_planner.db", check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS schedule (id INTEGER PRIMARY KEY, date TEXT, time_slot TEXT, task TEXT, category TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS templates (id INTEGER PRIMARY KEY, name TEXT, time_slot TEXT, task TEXT, category TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS todos (id INTEGER PRIMARY KEY, date TEXT, task TEXT, done INTEGER DEFAULT 0, revision_id INTEGER)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS revisions (id INTEGER PRIMARY KEY, subject TEXT, topic TEXT, learned_date TEXT, next_review TEXT, notes TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS reminders (id INTEGER PRIMARY KEY, remind_date TEXT, text TEXT, done INTEGER DEFAULT 0)"
        )
        self.conn.commit()
        self.sync_due_revisions()

        self._dispatch = {
            "set_schedule": self._op_set_schedule,
            "save_template": self._op_save_template,
            "apply_template": self._op_apply_template,
            "add_todo": self._op_add_todo,
            "complete_todo": self._op_complete_todo,
            "delete_todo": self._op_delete_todo,
            "add_revision": self._op_add_revision,
            "add_reminder": self._op_add_reminder,
            "delete_reminder": self._op_delete_reminder,
        }

    def today_str(self) -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def sync_due_revisions(self):
        today = self.today_str()
        with self.lock:
            due = self.conn.execute(
                "SELECT id, subject, topic, learned_date FROM revisions WHERE next_review <= ?",
                (today,)
            ).fetchall()
            for rev_id, subj, topic, learned in due:
                exists = self.conn.execute(
                    "SELECT 1 FROM todos WHERE date = ? AND revision_id = ?",
                    (today, rev_id)
                ).fetchone()
                if not exists:
                    self.conn.execute(
                        "INSERT INTO todos (date, task, done, revision_id) VALUES (?, ?, 0, ?)",
                        (today, f"Revise: {subj} - {topic} (studied {learned})", rev_id)
                    )
            self.conn.commit()

    def get_schedule(self, date_str=None):
        d = date_str or self.today_str()
        with self.lock:
            cur = self.conn.execute(
                "SELECT time_slot, task, category FROM schedule WHERE date = ? ORDER BY id ASC", (d,)
            )
            return [{"time": r[0], "task": r[1], "category": r[2]} for r in cur.fetchall()]

    def get_todos(self, date_str=None):
        d = date_str or self.today_str()
        with self.lock:
            cur = self.conn.execute(
                "SELECT id, task, done, revision_id FROM todos WHERE date = ? ORDER BY id ASC", (d,)
            )
            return [{"id": r[0], "task": r[1], "done": bool(r[2]), "revision_id": r[3]} for r in cur.fetchall()]

    def get_templates(self):
        with self.lock:
            return [r[0] for r in self.conn.execute("SELECT DISTINCT name FROM templates").fetchall()]

    def get_revisions(self):
        with self.lock:
            cur = self.conn.execute(
                "SELECT subject, topic, learned_date, next_review, notes FROM revisions ORDER BY next_review ASC LIMIT 20"
            )
            return [
                {"subject": r[0], "topic": r[1], "learned_date": r[2], "next_review": r[3], "notes": r[4]}
                for r in cur.fetchall()
            ]

    def get_reminders(self):
        with self.lock:
            cur = self.conn.execute(
                "SELECT id, remind_date, text FROM reminders WHERE done = 0 ORDER BY remind_date ASC, id ASC"
            )
            return [{"id": r[0], "date": r[1], "text": r[2]} for r in cur.fetchall()]

    def get_pulse(self) -> str:
        self.sync_due_revisions()
        today = self.today_str()
        sched = self.get_schedule(today)
        todos = self.get_todos(today)
        done_t = sum(1 for t in todos if t["done"])
        nxt = f"{sched[0]['time']} {sched[0]['task']}" if sched else "None"
        return f"Planner({today}): {done_t}/{len(todos)} todos | Next: {nxt}"

    def get_context_summary(self) -> str:
        self.sync_due_revisions()
        today = self.today_str()
        sched_txt = "; ".join(f"{s['time']} {s['task']}" for s in self.get_schedule(today)) or "None"
        todo_txt = "; ".join(f"[{'x' if t['done'] else ' '}] {t['task']}" for t in self.get_todos(today)) or "None"
        rev_txt = "; ".join(
            f"{r['subject']}:{r['topic']} (studied {r['learned_date']}, review {r['next_review']})"
            for r in self.get_revisions()[:8]
        ) or "None"
        rem_txt = "; ".join(f"{r['date']}: {r['text']}" for r in self.get_reminders()[:12]) or "None"
        return (
            f"Today ({today}) Schedule: {sched_txt}\n"
            f"Today To-Do: {todo_txt}\n"
            f"Upcoming Reminders: {rem_txt}\n"
            f"Saved Templates: {', '.join(self.get_templates()) or 'None'}\n"
            f"Tracked Revisions: {rev_txt}"
        )

    def _op_set_schedule(self, op, date_str):
        self.conn.execute("DELETE FROM schedule WHERE date = ?", (date_str,))
        for item in op.get("items", []):
            self.conn.execute(
                "INSERT INTO schedule (date, time_slot, task, category) VALUES (?, ?, ?, ?)",
                (date_str, item.get("time", ""), item.get("task", ""), item.get("category", "general"))
            )

    def _op_save_template(self, op, _date_str):
        name = op.get("name", "").strip()
        if name:
            self.conn.execute("DELETE FROM templates WHERE name = ?", (name,))
            for item in op.get("items", []):
                self.conn.execute(
                    "INSERT INTO templates (name, time_slot, task, category) VALUES (?, ?, ?, ?)",
                    (name, item.get("time", ""), item.get("task", ""), item.get("category", "general"))
                )

    def _op_apply_template(self, op, date_str):
        name = op.get("name", "").strip()
        rows = self.conn.execute(
            "SELECT time_slot, task, category FROM templates WHERE name = ? ORDER BY id ASC", (name,)
        ).fetchall()
        if rows:
            self.conn.execute("DELETE FROM schedule WHERE date = ?", (date_str,))
            for ts, tsk, cat in rows:
                self.conn.execute(
                    "INSERT INTO schedule (date, time_slot, task, category) VALUES (?, ?, ?, ?)",
                    (date_str, ts, tsk, cat)
                )

    def _op_add_todo(self, op, date_str):
        task = (op.get("task") or op.get("text") or "").strip()
        if task:
            self.conn.execute("INSERT INTO todos (date, task, done, revision_id) VALUES (?, ?, 0, NULL)", (date_str, task))

    def _op_complete_todo(self, op, date_str):
        match = (op.get("task_match") or op.get("text") or op.get("task") or "").strip().lower()
        if match:
            for tid, tname, rev_id in self.conn.execute("SELECT id, task, revision_id FROM todos WHERE date = ?", (date_str,)).fetchall():
                if match in tname.lower():
                    self.conn.execute("UPDATE todos SET done = 1 WHERE id = ?", (tid,))
                    if rev_id:
                        nxt = (datetime.now() + timedelta(days=14)).strftime("%Y-%m-%d")
                        self.conn.execute("UPDATE revisions SET next_review = ? WHERE id = ?", (nxt, rev_id))

    def _op_delete_todo(self, op, date_str):
        match = (op.get("task_match") or op.get("text") or op.get("task") or "").strip().lower()
        if match:
            for tid, tname in self.conn.execute("SELECT id, task FROM todos WHERE date = ?", (date_str,)).fetchall():
                if match in tname.lower():
                    self.conn.execute("DELETE FROM todos WHERE id = ?", (tid,))

    def _op_add_revision(self, op, _date_str):
        today = self.today_str()
        subj = op.get("subject", "General").strip()
        topic = op.get("topic", "").strip()
        days = int(op.get("days", 7))
        notes = op.get("notes", "").strip()
        if topic:
            nxt = (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")
            self.conn.execute(
                "INSERT INTO revisions (subject, topic, learned_date, next_review, notes) VALUES (?, ?, ?, ?, ?)",
                (subj, topic, today, nxt, notes)
            )

    def _op_add_reminder(self, op, date_str):
        txt = (op.get("text") or op.get("task") or op.get("note") or "").strip()
        d = (op.get("remind_date") or op.get("date") or date_str or "TBD").strip()
        if txt:
            self.conn.execute("INSERT INTO reminders (remind_date, text, done) VALUES (?, ?, 0)", (d, txt))

    def _op_delete_reminder(self, op, _date_str):
        rid = op.get("id")
        txt = (op.get("text") or op.get("task_match") or "").strip()
        if rid is not None:
            self.conn.execute("DELETE FROM reminders WHERE id = ?", (rid,))
        elif txt:
            self.conn.execute("DELETE FROM reminders WHERE LOWER(text) LIKE ?", (f"%{txt.lower()}%",))

    def apply_ops(self, ops: list):
        today = self.today_str()
        with self.lock:
            for op in ops:
                fn = self._dispatch.get(op.get("op", ""))
                if fn:
                    try:
                        fn(op, op.get("date") or today)
                    except Exception as e:
                        mon("ERROR", f"Planner op '{op.get('op')}' failed: {e}")
            self.conn.commit()

# Background threads for hotkey socket, voice input, and TTS.
class SocketServerThread(QThread):
    toggle_overlay_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.running = True

    def run(self):
        if os.path.exists(SOCKET_PATH):
            try:
                os.remove(SOCKET_PATH)
            except Exception:
                pass
        try:
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(SOCKET_PATH)
            srv.listen(5)
            srv.settimeout(1.0)
            while self.running:
                try:
                    conn, _ = srv.accept()
                    data = conn.recv(256).decode("utf-8", errors="ignore").strip()
                    conn.close()
                    if data == "toggle_overlay":
                        self.toggle_overlay_signal.emit()
                except socket.timeout:
                    continue
                except Exception:
                    break
            srv.close()
        except Exception as e:
            mon("ERROR", f"Socket error: {e}")

    def stop(self):
        self.running = False
        self.quit()

class VoiceListener(QThread):
    command_ready = pyqtSignal(str, str)
    voice_active = pyqtSignal(bool)

    def __init__(self, owner_only: bool, vault: VaultDB):
        super().__init__()
        self.running = True
        self.owner_only = owner_only
        self.vault = vault

    def run(self):
        r = sr.Recognizer()
        try:
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=0.5)
                while self.running:
                    try:
                        self.voice_active.emit(True)
                        audio = r.listen(source, timeout=2, phrase_time_limit=10)
                        self.voice_active.emit(False)

                        raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
                        emb = extract_voice_embedding(raw)
                        recognized_owner = is_owner_voice(emb, self.vault.voice_profile)

                        if self.owner_only and not recognized_owner:
                            mon("LOGIC", "Voice rejected (Owner Only mode)")
                            continue

                        text = r.recognize_google(audio)
                        if text.strip():
                            speaker = "sir" if recognized_owner else "human"
                            self.command_ready.emit(text, speaker)
                    except Exception:
                        self.voice_active.emit(False)
                        continue
        except Exception:
            self.voice_active.emit(False)

    def stop(self):
        self.running = False
        self.quit()

class VoiceEnrollWorker(QThread):
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, vault: VaultDB):
        super().__init__()
        self.vault = vault

    def run(self):
        if get_voice_extractor() is None:
            self.finished_signal.emit(False, "voiceprint.onnx not found")
            return
        r = sr.Recognizer()
        try:
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=0.4)
                audio = r.listen(source, timeout=5, phrase_time_limit=4)
                raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
                emb = extract_voice_embedding(raw)
                if emb:
                    self.vault.voice_profile = emb
                    self.vault.save_config()
                    self.finished_signal.emit(True, "Neural voiceprint saved")
                else:
                    self.finished_signal.emit(False, "Audio too short/quiet")
        except Exception as e:
            self.finished_signal.emit(False, f"Error: {e}")

class TTSWorker(QThread):
    def __init__(self, vault):
        super().__init__()
        self.vault = vault
        self.text_queue = []
        self.lock = threading.Lock()

    def speak(self, text):
        clean_text = strip_formatting(text)
        if not clean_text:
            return
        with self.lock:
            self.text_queue.append(clean_text)
        if not self.isRunning():
            self.start()

    def run(self):
        while True:
            with self.lock:
                if not self.text_queue:
                    break
                text = self.text_queue.pop(0)
            model_path = self.vault.tts_model
            if model_path and model_path.endswith(".onnx") and os.path.exists(model_path):
                self.piper_tts(text, model_path)
            else:
                self.fallback_tts(text)

    def piper_tts(self, text, model_path):
        try:
            from piper.voice import PiperVoice
            import wave
            voice = PiperVoice.load(model_path)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = f.name
            with wave.open(wav_path, "wb") as wav_file:
                voice.synthesize(text, wav_file)
            subprocess.run(["aplay", "-q", wav_path])
            os.remove(wav_path)
        except Exception as e:
            mon("ERROR", f"Piper TTS error: {e}")
            self.fallback_tts(text)

    def fallback_tts(self, text):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 170)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            mon("ERROR", f"Fallback TTS error: {e}")

# Logic Node router, memory search, web verification, and cloud calls.
class XenoWorker(QThread):
    response_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(str)
    planner_updated = pyqtSignal()
    session_updated = pyqtSignal(list, str)

    def __init__(self, prompt, model_name, provider, vault, planner,
                 active_session: list, session_digest: str,
                 attached_file=None, speaker="sir"):
        super().__init__()
        self.prompt = prompt
        self.model = model_name
        self.provider = provider
        self.vault = vault
        self.planner = planner
        self.active_session = list(active_session)
        self.session_digest = session_digest
        self.attached_file = attached_file
        self.speaker = speaker

    def _logic_model(self) -> str:
        return self.vault.logic_node_model or "qwen2.5:7b"

    def _archive_session_async(self, msgs: list):
        if len(msgs) < 2:
            return
        lm = self._logic_model()
        transcript = "\n".join(f"{'U' if m['role'] == 'user' else 'A'}: {strip_formatting(m['content'])[:220]}" for m in msgs[-16:])

        def _job():
            try:
                res = ollama.chat(
                    model=lm,
                    messages=[{
                        "role": "user",
                        "content": (
                            "You are Xeno's Logic Node memory gatekeeper. Decide if this finished conversation is worth saving to the database.\n"
                            'Output ONLY JSON: {"worth_saving": bool, "tags": "3-6 keywords", "summary": "bare-bones plain summary under 35 words"}\n'
                            "- worth_saving = false for greetings (hi/hello/bye), small talk, confirmations (ok/yes/thanks), disposable lookups (stock prices, weather, time), or random forgettable trivia.\n"
                            "- worth_saving = true ONLY for personal facts, project/PC/code details, deep study doubts, plans, or decisions worth recalling later.\n\n"
                            + transcript
                        )
                    }],
                    format="json",
                    options={"temperature": 0.0, "num_gpu": 99}
                )
                obj = json.loads(res["message"]["content"])
                if not obj.get("worth_saving", False):
                    mon("MEMORY", f"Dropped disposable thread ({len(msgs)} msgs) -> not saved to DB")
                    return
                tags = strip_formatting(obj.get("tags", ""))
                summary = strip_formatting(obj.get("summary", ""))
                ids = [self.vault.log(m["role"], m["content"]) for m in msgs]
                if ids:
                    self.vault.save_tag_entry(tags, summary, ids[0], ids[-1])
                    mon("MEMORY", f"Saved important session [{ids[0]}-{ids[-1]}] tags='{tags}'")
            except Exception as e:
                mon("ERROR", f"Session gatekeeper failed: {e}")

        threading.Thread(target=_job, daemon=True).start()

    def _logic_node_db_research(self, lm: str, exclude_min_id: int) -> str:
        all_tags = self.vault.get_all_tags(limit=80)
        if all_tags:
            tag_lines = "\n".join(f"ID {t['id']} ({t['date']}): [{t['tags']}] {t['summary']}" for t in all_tags)
            mon("MEMORY", f"Stage 1: Logic Node scanning {len(all_tags)} tag entries...")
            try:
                res = ollama.chat(
                    model=lm,
                    messages=[{
                        "role": "user",
                        "content": (
                            "You are Xeno's Logic Node. Pick tag IDs that answer or relate to the user's request.\n"
                            'Output ONLY JSON: {"matched_ids": [int, ...]}\n'
                            "If NO tag matches, return {\"matched_ids\": []}.\n\n"
                            f"User request: {self.prompt}\n\nTag Index:\n{tag_lines}"
                        )
                    }],
                    format="json",
                    options={"temperature": 0.0, "num_gpu": 99}
                )
                matched = json.loads(res["message"]["content"]).get("matched_ids", [])
                matched_set = {int(x) for x in matched if str(x).isdigit()}
                if matched_set:
                    mon("MEMORY", f"Stage 1 matched tag IDs: {sorted(matched_set)}")
                    bits = []
                    for t in all_tags:
                        if t["id"] in matched_set:
                            raw_msgs = self.vault.get_messages_range(t["start_id"], t["end_id"])
                            if raw_msgs:
                                bits.append(" | ".join(
                                    f"{'U' if m['role'] == 'user' else 'A'}: {strip_formatting(m['content'])[:200]}"
                                    for m in raw_msgs[-8:]
                                ))
                            else:
                                bits.append(strip_formatting(t["summary"]))
                    return " | ".join(bits)[:900]
            except Exception as e:
                mon("ERROR", f"Stage 1 tag scan failed: {e}")

        self.progress_signal.emit("Didn't find tags, going deep into files now...")
        chunks = self.vault.get_raw_chunks(exclude_min_id=exclude_min_id, chunk_size=14, max_chunks=5)
        mon("MEMORY", f"Stage 2: Logic Node deep-scanning {len(chunks)} raw DB chunk(s)...")

        for idx, chunk in enumerate(chunks, start=1):
            blob = "\n".join(
                f"{'U' if m['role'] == 'user' else 'A'}: {strip_formatting(m['content'])[:220]}"
                for m in chunk
            )
            try:
                res = ollama.chat(
                    model=lm,
                    messages=[{
                        "role": "user",
                        "content": (
                            "You are Xeno's Logic Node doing deep database research.\n"
                            "Check if this past chat chunk contains what the user is referring to.\n"
                            'Output ONLY JSON: {"found": bool, "extracted": "bare-bones plain text facts/context without formatting if found, else empty string"}\n\n'
                            f"User request: {self.prompt}\n\nChunk {idx}:\n{blob}"
                        )
                    }],
                    format="json",
                    options={"temperature": 0.0, "num_gpu": 99}
                )
                obj = json.loads(res["message"]["content"])
                extracted = strip_formatting(obj.get("extracted", ""))
                if obj.get("found") and extracted:
                    mon("MEMORY", f"Stage 2 FOUND match in chunk {idx} ({len(extracted)} chars)")
                    return extracted[:900]
            except Exception as e:
                mon("ERROR", f"Stage 2 chunk {idx} error: {e}")

        mon("MEMORY", "Stage 2 finished: no matching past records found")
        return ""

    def _verify_web_data(self, lm: str, query: str, raw_web: str, timelimit: str = None, cal_ctx: str = ""):
        if not raw_web:
            return "", False, "Web search returned 0 results."
        current_web = raw_web
        last_reason = ""

        for attempt in (1, 2):
            saved = "\n".join(f"- {r}" for r in self.vault.verify_rules) or "None yet"
            cal_line = f"{cal_ctx}\n\n" if cal_ctx else ""
            verify_prompt = (
                "You are Xeno's Logic Node verifier. Judge whether the domain-tagged web snippets reliably answer the resolved query.\n"
                "Apply relevant Saved Checks first. Only invent a new rule if Saved Checks do not already cover that concept.\n"
                'Output ONLY valid JSON: {"passed": bool, "checks_applied": [str], "new_rule": str, "reason": str, "retry_query": str}\n'
                "Rules:\n"
                "- passed: true ONLY if snippets directly match the requested subject/timeframe and reliably support the answer; false if wrong subject, outdated, contradictory, or missing.\n"
                "- checks_applied: short list of checks performed.\n"
                '- new_rule: MUST be "" if any Saved Check already covers the same idea (even with different wording). Otherwise write ONE universal, topic-agnostic rule (max 12 words, NO topic words like stock/price/weather/dates/names).\n'
                "- reason: one short sentence explaining pass/fail.\n"
                '- retry_query: if passed is false, write ONLY 3-7 plain search-engine keywords (NO instructions or verbs like verify/check/confirm/across). Otherwise "".\n\n'
                f"{cal_line}"
                f"Saved Checks:\n{saved}\n\n"
                f"User Request: {self.prompt}\n"
                f"Resolved Query: {query}\n"
                f"Snippets:\n{current_web}"
            )
            try:
                res = ollama.chat(
                    model=lm,
                    messages=[{"role": "user", "content": verify_prompt}],
                    format="json",
                    options={"temperature": 0.0, "num_gpu": 99}
                )
                obj = json.loads(res["message"]["content"])
                passed = bool(obj.get("passed", False))
                checks = obj.get("checks_applied", [])
                last_reason = strip_formatting(obj.get("reason", ""))
                new_rule = str(obj.get("new_rule") or "").strip()
                retry_q = str(obj.get("retry_query") or "").strip()
                mon("VERIFY", f"Pass {attempt} | ok={passed} | checks={checks} | {last_reason}")
                if new_rule:
                    self.vault.add_verify_rule(new_rule)
                if passed:
                    return current_web, True, last_reason
                if attempt == 1:
                    next_q = (retry_q or query).strip()
                    self.progress_signal.emit("Double-checking sources...")
                    mon("VERIFY", f"Retrying cross-engine (timelimit=None) -> '{next_q}'")
                    retry_web = web_search(next_q, timelimit=None, cross_engine=True)
                    if retry_web:
                        query = next_q
                        current_web = retry_web
                        continue
                return current_web, False, last_reason or "Snippets failed verification."
            except Exception as e:
                mon("ERROR", f"Verify pass {attempt} failed: {e}")
                return current_web, True, ""

        return current_web, False, last_reason or "Snippets failed verification."

    def run_logic_node(self) -> dict:
        routed = {
            "needs_thinking": True,
            "need_full_planner": False,
            "web_context": "",
            "web_verified": True,
            "web_verify_note": "",
            "cal_ctx": "",
            "past_memory": "",
            "same_topic": True,
        }

        if self.speaker != "sir":
            mon("LOGIC", "Identity=human -> hard block on all memory/planner, routing local (₹0)")
            routed["needs_thinking"] = False
            return routed

        if self.attached_file:
            mon("LOGIC", f"File attached ({os.path.basename(self.attached_file)}) -> escalating to cloud")
            return routed

        lm = self._logic_model()
        t0 = time.time()
        mon("LOGIC", f"Routing via Logic Node '{lm}' (speaker={self.speaker})...")

        last_turn = ""
        if self.active_session:
            tail = self.active_session[-2:]
            last_turn = " | ".join(f"{'U' if m['role'] == 'user' else 'A'}: {strip_formatting(m['content'])[:120]}" for m in tail)

        router_prompt = (
            "You are Xeno's Logic Node (pure traffic manager). Do NOT solve. Output ONLY JSON:\n"
            '{"needs_thinking": bool, "search_query": str, "recent_web": bool, "need_date_cal": str, "need_past_memory": bool, "need_full_planner": bool, "same_topic": bool, "new_style_rule": str}\n'
            "Rules:\n"
            "- needs_thinking: false for greetings, pure calendar/date questions, simple math, planner updates, or simple single-fact/price/news lookups. true ONLY for reasoning, comparisons, advice, multi-step math/physics, coding, or deep analysis.\n"
            '- need_date_cal: "" if no date/calendar needed; "now" for today/yesterday/tomorrow/last week/this month; "YYYY-MM" ONLY if user names a specific month+year.\n'
            '- search_query: concise keywords ONLY if live web info is needed; "" if need_date_cal alone answers the question (NEVER search web for pure calendar/date questions). For short follow-ups ("and X?"), keep question type from last turn and replace old subject with NEW subject.\n'
            "- recent_web: true if asking for current/today/yesterday/recent info, else false.\n"
            "- need_past_memory: true ONLY if referring to older past chat/personal detail.\n"
            "- need_full_planner: true ONLY if asking about/modifying schedule, todos, reminders, or revisions.\n"
            "- same_topic: true if continuing active thread, else false.\n"
            '- new_style_rule: ONLY if CURRENT message sets a new tone rule, else "".\n\n'
            f"Active thread last turn: {last_turn or 'None'}\nUser ({self.speaker}): {self.prompt}"
        )
        try:
            res = ollama.chat(
                model=lm,
                messages=[{"role": "user", "content": router_prompt}],
                format="json",
                options={"temperature": 0.0, "num_gpu": 99}
            )
            route = json.loads(res["message"]["content"])
            mon("LOGIC", f"Decision ({time.time() - t0:.2f}s): {route}")
        except Exception as e:
            mon("ERROR", f"Logic Node failed on '{lm}': {e}")
            return routed

        routed["needs_thinking"] = bool(route.get("needs_thinking", True))
        routed["need_full_planner"] = bool(route.get("need_full_planner", False))
        routed["same_topic"] = bool(route.get("same_topic", True))

        new_rule = str(route.get("new_style_rule") or "").strip()
        if new_rule:
            self.vault.add_style_rule(new_rule)

        if self.active_session and not routed["same_topic"]:
            mon("MEMORY", f"Topic shift detected -> archiving {len(self.active_session)} msgs & clearing thread")
            self._archive_session_async(self.active_session)
            self.active_session = []
            self.session_digest = ""

        if len(self.active_session) > 6:
            overflow = self.active_session[-8:-6]
            old_blob = "\n".join(
                f"{'U' if m['role'] == 'user' else 'A'}: {strip_formatting(m['content'])[:220]}"
                for m in overflow
            )
            try:
                comb = f"Prior digest: {self.session_digest}\nNewer overflow:\n{old_blob}" if self.session_digest else old_blob
                d_res = ollama.chat(
                    model=lm,
                    messages=[{
                        "role": "user",
                        "content": "Condense this ongoing conversation thread into bare-bones plain text without formatting (keep equations, conclusions, constraints; max 65 words):\n" + comb
                    }],
                    options={"temperature": 0.0, "num_gpu": 99}
                )
                self.session_digest = strip_formatting(d_res["message"]["content"])
                mon("MEMORY", f"Rolled >3 follow-up overflow into thread digest ({len(self.session_digest)} chars)")
            except Exception as e:
                mon("ERROR", f"Thread digest roll failed: {e}")

        if routed["need_full_planner"]:
            self.progress_signal.emit("Pulling up your planner...")

        cal_spec = str(route.get("need_date_cal") or "").strip()
        if not cal_spec and route.get("recent_web"):
            cal_spec = "now"
        cal_ctx = ""
        if cal_spec:
            cal_ctx = get_calendar_data(cal_spec)
            routed["cal_ctx"] = cal_ctx
            mon("CAL", f"Loaded on-demand calendar ({cal_spec})")

        q = str(route.get("search_query") or "").strip()
        if q and cal_ctx:
            try:
                rq = ollama.chat(model=lm, messages=[{"role": "user", "content": f"{cal_ctx}\n\nReplace ONLY relative date words (yesterday/today/last friday) with exact compact dates (e.g. 'Dec 10 2026'). Keep ALL topic/company/subject words intact. Use User Request to keep modifiers like last/next/yesterday. Output ONLY the rewritten query:\nUser Request: {self.prompt}\nOriginal query: {q}"}], options={"temperature": 0.0, "num_gpu": 99})
                rq_s = strip_formatting(rq["message"]["content"]).strip('"')
                if rq_s and len(rq_s) < 90: q = rq_s
            except Exception:
                pass
        if q:
            if "reddit" in q.lower() or "reddit" in self.prompt.lower():
                self.progress_signal.emit("Looking through Reddit now...")
                if "site:reddit.com" not in q.lower():
                    q = f"site:reddit.com {q}"
            else:
                self.progress_signal.emit("Searching the web...")
            tl = "w" if route.get("recent_web") else None
            mon("WEB", f"Querying: {q} (timelimit={tl})")
            raw_web = web_search(q, timelimit=tl)
            web_ctx, web_ok, web_note = self._verify_web_data(lm, q, raw_web, timelimit=tl, cal_ctx=cal_ctx)
            routed["web_context"] = web_ctx
            routed["web_verified"] = web_ok
            routed["web_verify_note"] = web_note

        if bool(route.get("need_past_memory", False)):
            routed["past_memory"] = self._logic_node_db_research(lm, exclude_min_id=None)

        return routed

    def build_system_prompt(self, routed: dict) -> str:
        if self.speaker != "sir":
            return (
                "ALERT: Unauthorized human detected. You are Xeno, loyal ONLY to your creator (sir). "
                "Address them as 'human'. Be cold, dismissive, and refuse to share any personal data, memory, or schedule."
            )

        rules_txt = "\n".join(f"- {r}" for r in self.vault.style_rules)
        brain_txt = "\n".join(f"- {b}" for b in self.vault.jarvis_brain[:12])
        planner_block = (
            f"[Full Planner State]\n{self.planner.get_context_summary()}"
            if routed.get("need_full_planner")
            else ""
        )
        cal_block = f"[Calendar / Date]\n{routed['cal_ctx']}" if routed.get("cal_ctx") else ""

        parts = [
            f"{self.vault.persona}\nThe current speaker is your creator/owner. Address them as 'sir'.",
            cal_block,
            f"[Standing Style Rules - Always Follow]\n{rules_txt}" if rules_txt else "",
            f"[Core Notes]\n{brain_txt}" if brain_txt else "",
            planner_block,
            (
                "Control tags (append ONLY when requested):\n"
                "- Save persistent note: [REMEMBER: <short bullet>]\n"
                "- Edit planner: [PLANNER_OPS: [{\"op\": \"set_schedule|save_template|apply_template|add_todo|complete_todo|delete_todo|add_revision|add_reminder|delete_reminder\", ...}]]\n"
                "  (For add_reminder use {\"op\":\"add_reminder\",\"date\":\"YYYY-MM-DD\",\"text\":\"...\"})"
            )
        ]

        past_bits = []
        if self.session_digest:
            past_bits.append(self.session_digest)
        if routed.get("past_memory"):
            past_bits.append(routed["past_memory"])
        if past_bits:
            parts.append(
                "Past conversation data is provided below in short without formatting; refer to it if relevant:\n"
                + " | ".join(past_bits)
            )

        if routed.get("web_context") and routed.get("web_verified", True):
            parts.append(f"[Verified Web Data]\n{routed['web_context']}")
        elif not routed.get("web_verified", True) or routed.get("web_verify_note"):
            note = routed.get("web_verify_note") or "Web snippets did not pass verification."
            parts.append(
                f"[Web Verification Failed | Reason: {note}]\n"
                "Unverified snippets were quarantined. State clearly that verified live data could not be retrieved—do NOT guess, use training memory, or invent excuses."
            )

        return "\n\n".join(p for p in parts if p)

    def process_tags(self, text: str) -> str:
        if self.speaker != "sir":
            return text

        for m_rem in re.finditer(r"\[REMEMBER:\s*(.*?)\]", text, flags=re.DOTALL | re.IGNORECASE):
            val = m_rem.group(1).strip()
            if val and val not in self.vault.jarvis_brain:
                self.vault.jarvis_brain.append(val)
                self.vault.save_config()
                mon("TAGS", f"Remembered: {val}")
        text = re.sub(r"\[REMEMBER:\s*.*?\]", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

        m_plan = re.search(r"\[PLANNER_OPS:\s*(\[.*?\]|\{.*\})\s*\]", text, flags=re.DOTALL | re.IGNORECASE)
        if m_plan:
            try:
                raw_ops = m_plan.group(1).strip()
                if not raw_ops.startswith("["):
                    raw_ops = f"[{raw_ops}]"
                ops = json.loads(raw_ops)
                if isinstance(ops, dict):
                    ops = [ops]
                if isinstance(ops, list) and ops:
                    self.planner.apply_ops(ops)
                    self.planner_updated.emit()
                    mon("TAGS", f"Applied planner ops: {[o.get('op') for o in ops]}")
            except Exception as e:
                mon("ERROR", f"Planner ops parse error: {e}")
            text = re.sub(r"\[PLANNER_OPS:\s*(?:\[.*?\]|\{.*\})\s*\]", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

        return (text.strip() or "Done, sir. Updated your planner.")

    def _maybe_jarvis_nudge(self):
        if self.speaker != "sir" or random.random() >= 0.05:
            return
        lm = self._logic_model()
        pulse = self.planner.get_pulse()
        brain = "; ".join(self.vault.jarvis_brain[:8])
        mon("NUDGE", "5% Jarvis roll hit! Firing local joke...")

        def _worker():
            try:
                res = ollama.chat(
                    model=lm,
                    messages=[{
                        "role": "user",
                        "content": f"You are Xeno (Jarvis-like). Notes: {brain}. Status: {pulse}. Write ONE dry 1-sentence joke/nudge for 'sir' (max 15 words)."
                    }],
                    options={"temperature": 0.8, "num_gpu": 99}
                )
                msg = res["message"]["content"].strip().strip('"')
                if msg:
                    mon("NUDGE", f"Fired: {msg}")
                    subprocess.Popen(["notify-send", "Xeno", msg])
            except Exception as e:
                mon("ERROR", f"Nudge failed: {e}")

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_reply(self, out: str, user_msg_id: int = 0):
        if self.speaker == "sir":
            self.active_session.append({"role": "user", "content": self.prompt})
            self.active_session.append({"role": "assistant", "content": out})
            self.session_updated.emit(self.active_session, self.session_digest)
        self.response_signal.emit(out)
        self._maybe_jarvis_nudge()

    def run(self):
        t_start = time.time()
        mon("INPUT", f"speaker={self.speaker} | cloud={self.provider}:{self.model} | prompt='{self.prompt[:80]}'")

        routed = self.run_logic_node()
        user_msg_id = 0

        system_prompt = self.build_system_prompt(routed)
        active_turns = self.active_session[-6:] if self.speaker == "sir" else []

        if not routed["needs_thinking"]:
            mon("ROUTE", f"LOCAL BYPASS -> {self._logic_model()} (₹0 cloud cost)")
            try:
                messages = [{"role": "system", "content": system_prompt}]
                messages += [{"role": h["role"], "content": h["content"]} for h in active_turns]
                messages.append({"role": "user", "content": self.prompt})
                res = ollama.chat(model=self._logic_model(), messages=messages, options={"num_gpu": 99})
                out = self.process_tags(res["message"]["content"])
                mon("ROUTE", f"Local reply done in {time.time() - t_start:.2f}s")
                self._finish_reply(out, user_msg_id)
                return
            except Exception as e:
                mon("ERROR", f"Local bypass failed ({e}) -> falling back to cloud")

        mon("CLOUD", f"ESCALATING -> {self.provider}:{self.model} (web={bool(routed['web_context'])}, mem={bool(routed['past_memory'] or self.session_digest)}, active_turns={len(active_turns)})")
        text_prompt = self.prompt
        image_bytes = None

        if self.attached_file and os.path.exists(self.attached_file):
            try:
                if self.attached_file.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    with open(self.attached_file, "rb") as f:
                        image_bytes = f.read()
                else:
                    with open(self.attached_file, "r", encoding="utf-8", errors="ignore") as f:
                        text_prompt += f"\n[Attached File: {os.path.basename(self.attached_file)}]\n{f.read(6000)}"
            except Exception as e:
                self.response_signal.emit(f"[System] Could not read attached file: {e}")
                return

        if self.provider == "gemini":
            hist_text = "\n".join(f"{h['role']}: {h['content']}" for h in active_turns)
            api_contents = [text_prompt, f"\nCurrent Thread:\n{hist_text}"] if hist_text else [text_prompt]
            if image_bytes:
                api_contents.insert(0, types.Part.from_bytes(data=image_bytes, mime_type="image/png"))

            while True:
                active_key = self.vault.get_priority_key("gemini")
                if not active_key:
                    mon("ERROR", "No usable Gemini keys available")
                    self.response_signal.emit("[System] No usable Gemini keys available.")
                    return
                try:
                    client = genai.Client(api_key=active_key)
                    res = client.models.generate_content(
                        model=self.model,
                        contents=api_contents,
                        config=types.GenerateContentConfig(system_instruction=system_prompt)
                    )
                    out = self.process_tags(res.text or "")
                    mon("CLOUD", f"Gemini reply done in {time.time() - t_start:.2f}s")
                    self._finish_reply(out, user_msg_id)
                    return
                except APIError as e:
                    code = getattr(e, "code", None)
                    msg = str(e).lower()
                    mon("ERROR", f"Gemini APIError ({code}): {e}")
                    if code == 429 or "quota" in msg or "rate" in msg:
                        self.vault.record_failure(active_key, "Exhausted (429)")
                        continue
                    elif code in (401, 403):
                        self.vault.record_failure(active_key, f"Invalid ({code})")
                        continue
                    self.response_signal.emit(f"[API Error] {e}")
                    return
                except Exception as e:
                    mon("ERROR", f"Gemini exception: {e}")
                    self.response_signal.emit(f"[API Error] {e}")
                    return

        elif self.provider in PROVIDER_BASE_URLS:
            messages = [{"role": "system", "content": system_prompt}]
            messages += [{"role": h["role"], "content": h["content"]} for h in active_turns]
            if image_bytes:
                b64 = base64.b64encode(image_bytes).decode("utf-8")
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                    ]
                })
            else:
                messages.append({"role": "user", "content": text_prompt})

            base_url = PROVIDER_BASE_URLS[self.provider]
            while True:
                active_key = self.vault.get_priority_key(self.provider)
                if not active_key:
                    mon("ERROR", f"No usable {self.provider} keys available")
                    self.response_signal.emit(f"[System] No usable {self.provider} keys available.")
                    return
                try:
                    client = OpenAI(api_key=active_key, base_url=base_url)
                    res = client.chat.completions.create(model=self.model, messages=messages)
                    out = self.process_tags(res.choices[0].message.content or "")
                    mon("CLOUD", f"{self.provider} reply done in {time.time() - t_start:.2f}s")
                    self._finish_reply(out, user_msg_id)
                    return
                except APIStatusError as e:
                    code = e.status_code
                    mon("ERROR", f"{self.provider} HTTP {code}: {e.message}")
                    if code == 429:
                        self.vault.record_failure(active_key, "Exhausted (429)")
                        continue
                    elif code in (401, 403):
                        self.vault.record_failure(active_key, f"Invalid ({code})")
                        continue
                    self.response_signal.emit(f"[API Error {code}] {e.message}")
                    return
                except Exception as e:
                    mon("ERROR", f"{self.provider} exception: {e}")
                    self.response_signal.emit(f"[API Error] {e}")
                    return

        elif self.provider == "ollama":
            try:
                messages = [{"role": "system", "content": system_prompt}]
                messages += [{"role": h["role"], "content": h["content"]} for h in active_turns]
                messages.append({"role": "user", "content": text_prompt})
                res = ollama.chat(model=self.model, messages=messages, options={"num_gpu": 99})
                out = self.process_tags(res["message"]["content"])
                mon("ROUTE", f"Local Ollama reply done in {time.time() - t_start:.2f}s")
                self._finish_reply(out, user_msg_id)
            except Exception as e:
                mon("ERROR", f"Local Ollama error: {e}")
                self.response_signal.emit(f"[Local Error] {e}")
        else:
            mon("ERROR", "No valid main model selected in Settings (⚙)")
            self.response_signal.emit("[System] Select a Main Model inside Settings (⚙).")

# Fullscreen planner and floating mini overlay windows.
class FullPlannerWindow(QWidget):
    def __init__(self, planner: PlannerDB, vault: VaultDB):
        super().__init__()
        self.planner = planner
        self.vault = vault
        self.setWindowTitle("Xeno Planner")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        top_bar = QHBoxLayout()
        self.lbl_date = QLabel()
        top_bar.addWidget(self.lbl_date)
        top_bar.addStretch()
        btn_close = QPushButton("✕")
        btn_close.setFixedSize(30, 30)
        btn_close.clicked.connect(self.hide)
        top_bar.addWidget(btn_close)
        root.addLayout(top_bar)

        mid = QHBoxLayout()
        mid.setSpacing(16)
        left_box = QVBoxLayout()
        left_box.addWidget(QLabel("SCHEDULE"))
        self.schedule_view = QTextEdit()
        self.schedule_view.setReadOnly(True)
        left_box.addWidget(self.schedule_view)
        mid.addLayout(left_box, stretch=1)

        right_box = QVBoxLayout()
        right_box.addWidget(QLabel("TO-DO"))
        self.todo_view = QTextEdit()
        self.todo_view.setReadOnly(True)
        right_box.addWidget(self.todo_view)
        mid.addLayout(right_box, stretch=1)
        root.addLayout(mid, stretch=1)

        root.addWidget(QLabel("UPCOMING REMINDERS"))
        self.reminders_view = QTextEdit()
        self.reminders_view.setReadOnly(True)
        self.reminders_view.setFixedHeight(110)
        root.addWidget(self.reminders_view)
        self.refresh()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.hide()

    def refresh(self):
        acc = self.vault.accent_color
        self.planner.sync_due_revisions()
        self.lbl_date.setText(datetime.now().strftime("%A, %d %B %Y"))
        sched = self.planner.get_schedule()
        self.schedule_view.setHtml(
            "".join(f"<p><b>{s['time']}</b> &nbsp; {s['task']}</p>" for s in sched)
            if sched else "<i>No schedule set for today. Ask Xeno to plan your day.</i>"
        )
        todos = self.planner.get_todos()
        self.todo_view.setHtml(
            "".join(
                f"<p>{'●' if t['done'] else '○'} &nbsp; {'<s>' + t['task'] + '</s>' if t['done'] else t['task']}</p>"
                for t in todos
            ) if todos else "<i>No tasks for today.</i>"
        )
        rems = self.planner.get_reminders()
        self.reminders_view.setHtml(
            "".join(f"<p><b>{r['date']}</b> &nbsp; {r['text']}</p>" for r in rems)
            if rems else "<i>No upcoming reminders. Ask Xeno to remind you of future dates.</i>"
        )
        self.setStyleSheet(f"""
            QWidget {{ background-color: rgba(10, 10, 10, 185); color: {acc}; font-family: 'Consolas'; font-size: 14px; }}
            QTextEdit {{ background-color: rgba(0, 0, 0, 75); border: 1px solid {acc}; border-radius: 8px; padding: 14px; }}
            QPushButton {{ background-color: transparent; border: 1px solid {acc}; border-radius: 6px; font-weight: bold; color: {acc}; }}
            QPushButton:hover {{ background-color: {acc}; color: #000000; }}
            QLabel {{ font-weight: bold; background: transparent; }}
            QToolTip {{ background-color: #000000; color: #ffffff; border: 1px solid #333333; padding: 4px; }}
        """)

class MiniOverlayWindow(QWidget):
    def __init__(self, planner: PlannerDB, vault: VaultDB):
        super().__init__()
        self.planner = planner
        self.vault = vault
        self.old_pos = None
        self.setWindowTitle("Xeno Overlay")
        self.resize(340, 420)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)
        top = QHBoxLayout()
        top.addStretch()
        btn_close = QPushButton("✕")
        btn_close.setFixedSize(22, 22)
        btn_close.clicked.connect(self.hide)
        top.addWidget(btn_close)
        root.addLayout(top)

        self.tabs = QTabWidget()
        self.sched_view = QTextEdit()
        self.sched_view.setReadOnly(True)
        self.todo_view = QTextEdit()
        self.todo_view.setReadOnly(True)
        self.tabs.addTab(self.sched_view, "Schedule")
        self.tabs.addTab(self.todo_view, "To-Do")
        root.addWidget(self.tabs, stretch=1)
        self.refresh()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.old_pos = event.globalPosition().toPoint()

    def mouseMoveEvent(self, event):
        if self.old_pos:
            delta = event.globalPosition().toPoint() - self.old_pos
            self.move(self.x() + delta.x(), self.y() + delta.y())
            self.old_pos = event.globalPosition().toPoint()

    def mouseReleaseEvent(self, event):
        self.old_pos = None

    def refresh(self):
        acc = self.vault.accent_color
        self.planner.sync_due_revisions()
        sched = self.planner.get_schedule()
        self.sched_view.setHtml("".join(f"<p><b>{s['time']}</b> {s['task']}</p>" for s in sched) if sched else "<i>Empty</i>")
        todos = self.planner.get_todos()
        self.todo_view.setHtml(
            "".join(f"<p>{'●' if t['done'] else '○'} {'<s>' + t['task'] + '</s>' if t['done'] else t['task']}</p>" for t in todos)
            if todos else "<i>Empty</i>"
        )
        self.setStyleSheet(f"""
            QWidget {{ background-color: rgba(12, 12, 12, 175); color: {acc}; font-family: 'Consolas'; font-size: 13px; border-radius: 8px; }}
            QTabWidget::pane {{ border: 1px solid {acc}; border-radius: 6px; }}
            QTabBar::tab {{ background: #101010; color: {acc}; border: 1px solid {acc}; padding: 5px 14px; border-top-left-radius: 4px; border-top-right-radius: 4px; }}
            QTabBar::tab:selected {{ background: {acc}; color: #000000; font-weight: bold; }}
            QTextEdit {{ background-color: rgba(0, 0, 0, 75); border: none; padding: 8px; }}
            QPushButton {{ background-color: transparent; border: 1px solid {acc}; border-radius: 4px; color: {acc}; }}
            QPushButton:hover {{ background-color: {acc}; color: #000000; }}
            QToolTip {{ background-color: #000000; color: #ffffff; border: 1px solid #333333; padding: 4px; }}
        """)

# Audio visualizer and settings dialogs.
class VoiceVisualizer(QWidget):
    def __init__(self, color_hex):
        super().__init__()
        self.color = QColor(color_hex)
        self.active = False
        self.opacity = 0.25
        self.bars = [12 for _ in range(16)]
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_bars)

    def set_color(self, hex_color):
        self.color = QColor(hex_color)
        self.update()

    def set_opacity(self, alpha: float):
        self.opacity = alpha
        self.update()

    def set_active(self, is_active):
        self.active = is_active
        if is_active and not self.timer.isActive():
            self.timer.start(90)
        elif not is_active:
            self.timer.stop()
            self.bars = [12 for _ in range(16)]
            self.update()

    def update_bars(self):
        self.bars = [random.randint(14, 70) if self.active else 12 for _ in range(16)]
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(self.opacity)
        painter.setPen(QPen(self.color, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        cx, cy = self.width() / 2, self.height() / 2
        radius = min(cx, cy) * 0.45
        for i, h in enumerate(self.bars):
            angle = math.radians(i * (360 / len(self.bars)))
            painter.drawLine(
                QPointF(cx + (radius - h / 2) * math.cos(angle), cy + (radius - h / 2) * math.sin(angle)),
                QPointF(cx + (radius + h / 2) * math.cos(angle), cy + (radius + h / 2) * math.sin(angle)),
            )

class ModelPickerDialog(QDialog):
    def __init__(self, all_models: list, pinned_models: list, accent_color: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("★")
        self.resize(440, 460)
        self.selected_models = list(pinned_models)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search...")
        self.search_box.textChanged.connect(self.filter_list)
        layout.addWidget(self.search_box)

        self.list_widget = QListWidget()
        pinned_set = set(pinned_models)
        for m in all_models:
            item = QListWidgetItem(m)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if m in pinned_set else Qt.CheckState.Unchecked)
            self.list_widget.addItem(item)
        layout.addWidget(self.list_widget, stretch=1)

        bot_bar = QHBoxLayout()
        bot_bar.setSpacing(8)
        btn_save = QPushButton("Save")
        btn_save.setFixedHeight(30)
        btn_save.clicked.connect(self.save_and_accept)
        bot_bar.addWidget(btn_save)
        btn_close = QPushButton("Close")
        btn_close.setFixedHeight(30)
        btn_close.clicked.connect(self.reject)
        bot_bar.addWidget(btn_close)
        layout.addLayout(bot_bar)

        self.setStyleSheet(f"""
            QDialog, QWidget {{ background-color: #101010; color: {accent_color}; font-family: 'Consolas'; font-size: 13px; }}
            QLineEdit {{ background-color: #090909; border: 1px solid {accent_color}; border-radius: 4px; padding: 6px 8px; }}
            QListWidget {{ background-color: #090909; border: 1px solid {accent_color}; border-radius: 4px; padding: 4px; }}
            QListWidget::item {{ padding: 4px; }}
            QListWidget::item:hover {{ background-color: #1c1c1c; }}
            QPushButton {{ background-color: transparent; border: 1px solid {accent_color}; border-radius: 4px; font-weight: bold; padding: 4px 10px; }}
            QPushButton:hover {{ background-color: {accent_color}; color: #000000; }}
            QToolTip {{ background-color: #000000; color: #ffffff; border: 1px solid #333333; padding: 4px; }}
        """)

    def filter_list(self, text: str):
        q = text.strip().lower()
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            item.setHidden(q not in item.text().lower())

    def save_and_accept(self):
        self.selected_models = [
            self.list_widget.item(i).text()
            for i in range(self.list_widget.count())
            if self.list_widget.item(i).checkState() == Qt.CheckState.Checked
        ]
        self.accept()

class EditKeyDialog(QDialog):
    def __init__(self, key_data: dict, accent_color: str, is_new=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("API Key")
        self.setFixedWidth(380)
        self.action = "cancel"
        self.result_data = dict(key_data)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)

        self.edit_name = QLineEdit(key_data.get("name", ""))
        self.edit_name.setPlaceholderText("Name")
        layout.addWidget(self.edit_name)

        self.edit_key = QLineEdit(key_data.get("key", ""))
        self.edit_key.setPlaceholderText("API Key")
        self.edit_key.setEchoMode(QLineEdit.EchoMode.PasswordEchoOnEdit)
        layout.addWidget(self.edit_key)

        row = QHBoxLayout()
        row.setSpacing(6)
        if not is_new:
            for sym, act in [("▲", "up"), ("▼", "down"), ("✕", "delete")]:
                b = QPushButton(sym)
                b.setFixedSize(30, 30)
                b.clicked.connect(lambda _=False, a=act: self._finish(a))
                row.addWidget(b)
        row.addStretch()
        btn_save = QPushButton("Save")
        btn_save.setFixedHeight(30)
        btn_save.clicked.connect(lambda: self._finish("save"))
        row.addWidget(btn_save)
        btn_close = QPushButton("Close")
        btn_close.setFixedHeight(30)
        btn_close.clicked.connect(self.reject)
        row.addWidget(btn_close)
        layout.addLayout(row)

        self.setStyleSheet(f"""
            QDialog, QWidget {{ background-color: #101010; color: {accent_color}; font-family: 'Consolas'; font-size: 13px; }}
            QLineEdit {{ background-color: #090909; border: 1px solid {accent_color}; border-radius: 4px; padding: 6px 8px; }}
            QPushButton {{ background-color: transparent; border: 1px solid {accent_color}; border-radius: 4px; font-weight: bold; padding: 4px 10px; }}
            QPushButton:hover {{ background-color: {accent_color}; color: #000000; }}
            QToolTip {{ background-color: #000000; color: #ffffff; border: 1px solid #333333; padding: 4px; }}
        """)

    def _finish(self, action: str):
        self.action = action
        new_key = self.edit_key.text().strip()
        old_key = self.result_data.get("key", "").strip()
        self.result_data["name"] = self.edit_name.text().strip()
        self.result_data["key"] = new_key
        if new_key != old_key:
            self.result_data["blocked"] = False
            self.result_data["status_label"] = ""
        self.accept()

class ApiKeyTile(QFrame):
    edit_req = pyqtSignal(object)
    reset_req = pyqtSignal(object)

    def __init__(self, key_data: dict):
        super().__init__()
        self.setObjectName("KeyTile")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.data = {
            "name": key_data.get("name", ""),
            "key": key_data.get("key", ""),
            "blocked": bool(key_data.get("blocked", False)),
            "status_label": key_data.get("status_label", "")
        }
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 8, 6)
        lay.setSpacing(8)
        self.lbl_name = QLabel()
        lay.addWidget(self.lbl_name, stretch=1)
        self.lbl_status = QLabel()
        lay.addWidget(self.lbl_status)
        self.btn_reset = QPushButton("↺")
        self.btn_reset.setFixedSize(24, 24)
        self.btn_reset.clicked.connect(self.reset_status)
        lay.addWidget(self.btn_reset)
        self.refresh_display()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.edit_req.emit(self)

    def reset_status(self):
        self.data["blocked"] = False
        self.data["status_label"] = ""
        self.refresh_display()
        self.reset_req.emit(self)

    def refresh_display(self):
        self.lbl_name.setText(self.data["name"] or "Unnamed")
        if self.data["blocked"]:
            self.lbl_status.setText(self.data["status_label"] or "Exhausted")
            self.lbl_status.show()
        else:
            self.lbl_status.setText("")
            self.lbl_status.hide()

class SettingsDialog(QDialog):
    def __init__(self, vault: VaultDB, parent=None):
        super().__init__(parent)
        self.vault = vault
        self.parent_gui = parent
        self.setWindowTitle("⚙")
        self.resize(400, 420)
        self.tiles = []
        self.enroll_worker = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        btn_color = QPushButton("◐")
        btn_color.setToolTip("Accent Color")
        btn_color.setFixedSize(32, 32)
        btn_color.clicked.connect(self.pick_color)
        top_bar.addWidget(btn_color)

        self.btn_voice = QPushButton("◫")
        self.btn_voice.setFixedSize(32, 32)
        self.btn_voice.setToolTip(self.vault.tts_model or "Select .onnx Voice Model")
        self.btn_voice.clicked.connect(self.pick_voice)
        top_bar.addWidget(self.btn_voice)

        self.btn_enroll = QPushButton("◎")
        self.btn_enroll.setFixedSize(32, 32)
        self.btn_enroll.setToolTip("Train Neural Voiceprint (Speak 3s)")
        self.btn_enroll.clicked.connect(self.enroll_voice)
        top_bar.addWidget(self.btn_enroll)

        btn_models = QPushButton("★")
        btn_models.setToolTip("Pin Models")
        btn_models.setFixedSize(32, 32)
        btn_models.clicked.connect(self.pick_models)
        top_bar.addWidget(btn_models)

        top_bar.addStretch()
        btn_add_tile = QPushButton("+")
        btn_add_tile.setToolTip("Add API Key")
        btn_add_tile.setFixedSize(32, 32)
        btn_add_tile.clicked.connect(self.add_new_key)
        top_bar.addWidget(btn_add_tile)
        layout.addLayout(top_bar)

        self.lbl_enroll_status = QLabel("")
        self.lbl_enroll_status.hide()
        layout.addWidget(self.lbl_enroll_status)

        self.logic_combo = QComboBox()
        self.logic_combo.setToolTip("Logic Node (Local GPU)")
        self.logic_combo.setFixedHeight(32)
        local_list = []
        try:
            lm_raw = ollama.list()
            for m in (getattr(lm_raw, "models", None) or lm_raw.get("models", [])):
                name = getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else None)
                if name:
                    local_list.append(name)
        except Exception:
            pass
        if self.vault.logic_node_model and self.vault.logic_node_model not in local_list:
            local_list.insert(0, self.vault.logic_node_model)
        self.logic_combo.addItems(local_list or ["qwen2.5:7b"])
        self.logic_combo.setCurrentText(self.vault.logic_node_model)
        self.logic_combo.currentTextChanged.connect(self._on_logic_model_changed)
        layout.addWidget(self.logic_combo)

        self.main_model_combo = QComboBox()
        self.main_model_combo.setToolTip("Main Cloud Model (Pinned)")
        self.main_model_combo.setFixedHeight(32)
        self.main_model_combo.currentTextChanged.connect(self._on_main_model_changed)
        layout.addWidget(self.main_model_combo)
        self._refresh_main_model_combo()

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.tile_container = QWidget()
        self.tile_layout = QVBoxLayout(self.tile_container)
        self.tile_layout.setContentsMargins(4, 4, 4, 4)
        self.tile_layout.setSpacing(6)
        self.tile_layout.addStretch()
        self.scroll.setWidget(self.tile_container)
        layout.addWidget(self.scroll, stretch=1)

        for k in self.vault.keys:
            self._insert_tile(k)

        bot_bar = QHBoxLayout()
        bot_bar.setSpacing(8)
        btn_save = QPushButton("Save")
        btn_save.setFixedHeight(32)
        btn_save.clicked.connect(self.save_keys)
        bot_bar.addWidget(btn_save)
        btn_close = QPushButton("Close")
        btn_close.setFixedHeight(32)
        btn_close.clicked.connect(self.close)
        bot_bar.addWidget(btn_close)
        layout.addLayout(bot_bar)
        self.apply_dialog_style()

    def _refresh_main_model_combo(self):
        self.main_model_combo.blockSignals(True)
        self.main_model_combo.clear()
        if self.vault.pinned_models:
            visible = list(self.vault.pinned_models)
        elif self.parent_gui and self.parent_gui.all_models:
            visible = list(self.parent_gui.all_models)
        else:
            visible = ["(Pin Models via ★)"]
        self.main_model_combo.addItems(visible)
        if self.vault.selected_model in visible:
            self.main_model_combo.setCurrentText(self.vault.selected_model)
        elif visible and visible[0] != "(Pin Models via ★)":
            self.vault.selected_model = visible[0]
            self.vault.save_config()
            self.main_model_combo.setCurrentIndex(0)
        self.main_model_combo.blockSignals(False)

    def _on_logic_model_changed(self, text: str):
        if text.strip():
            self.vault.logic_node_model = text.strip()
            self.vault.save_config()
            mon("LOGIC", f"Logic Node set to '{self.vault.logic_node_model}'")

    def _on_main_model_changed(self, text: str):
        t = text.strip()
        if t and t != "(Pin Models via ★)":
            self.vault.selected_model = t
            self.vault.save_config()
            mon("CLOUD", f"Main Model set to '{self.vault.selected_model}'")

    def enroll_voice(self):
        self.lbl_enroll_status.setText("Speak naturally for 3 seconds...")
        self.lbl_enroll_status.show()
        self.btn_enroll.setEnabled(False)
        self.enroll_worker = VoiceEnrollWorker(self.vault)
        self.enroll_worker.finished_signal.connect(self._on_enroll_done)
        self.enroll_worker.start()

    def _on_enroll_done(self, ok: bool, msg: str):
        self.btn_enroll.setEnabled(True)
        self.lbl_enroll_status.setText(msg)

    def pick_color(self):
        color = QColorDialog.getColor(QColor(self.vault.accent_color), self)
        if color.isValid():
            self.vault.accent_color = color.name()
            self.vault.save_config()
            self.apply_dialog_style()
            if self.parent_gui:
                self.parent_gui.apply_style()

    def pick_voice(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select .onnx Voice Model", "", "ONNX Files (*.onnx)")
        if path:
            self.vault.tts_model = path
            self.vault.save_config()
            self.btn_voice.setToolTip(path)

    def pick_models(self):
        if not self.parent_gui:
            return
        if not self.parent_gui.all_models:
            self.parent_gui.populate_models()
        diag = ModelPickerDialog(
            self.parent_gui.all_models,
            self.vault.pinned_models,
            self.vault.accent_color,
            parent=self
        )
        if diag.exec():
            self.vault.pinned_models = diag.selected_models
            self.vault.save_config()
            self._refresh_main_model_combo()

    def _insert_tile(self, key_data: dict):
        tile = ApiKeyTile(key_data)
        tile.edit_req.connect(self.edit_tile)
        tile.reset_req.connect(lambda _: self.save_keys())
        self.tile_layout.insertWidget(self.tile_layout.count() - 1, tile)
        self.tiles.append(tile)

    def add_new_key(self):
        diag = EditKeyDialog({}, self.vault.accent_color, is_new=True, parent=self)
        if diag.exec() and diag.action == "save" and diag.result_data.get("key"):
            self._insert_tile(diag.result_data)
            self.save_keys()

    def edit_tile(self, tile: ApiKeyTile):
        diag = EditKeyDialog(tile.data, self.vault.accent_color, is_new=False, parent=self)
        if not diag.exec():
            return
        if diag.action == "delete":
            self.tiles.remove(tile)
            self.tile_layout.removeWidget(tile)
            tile.deleteLater()
            self.save_keys()
        elif diag.action == "up":
            idx = self.tiles.index(tile)
            if idx > 0:
                self.tiles[idx], self.tiles[idx - 1] = self.tiles[idx - 1], self.tiles[idx]
                self.tile_layout.removeWidget(tile)
                self.tile_layout.insertWidget(idx - 1, tile)
                self.save_keys()
        elif diag.action == "down":
            idx = self.tiles.index(tile)
            if idx < len(self.tiles) - 1:
                self.tiles[idx], self.tiles[idx + 1] = self.tiles[idx + 1], self.tiles[idx]
                self.tile_layout.removeWidget(tile)
                self.tile_layout.insertWidget(idx + 1, tile)
                self.save_keys()
        elif diag.action == "save":
            tile.data = diag.result_data
            tile.refresh_display()
            self.save_keys()

    def save_keys(self):
        self.vault.keys = [t.data for t in self.tiles if t.data.get("key")]
        self.vault.save_config()
        if self.parent_gui:
            self.parent_gui.populate_models()
            self._refresh_main_model_combo()

    def apply_dialog_style(self):
        acc = self.vault.accent_color
        self.setStyleSheet(f"""
            QDialog, QWidget {{ background-color: #101010; color: {acc}; font-family: 'Consolas'; font-size: 13px; }}
            #KeyTile {{ background-color: #161616; border: 1px solid {acc}; border-radius: 6px; }}
            #KeyTile:hover {{ background-color: #1f1f1f; }}
            QComboBox {{ background-color: #161616; border: 1px solid {acc}; border-radius: 6px; padding: 4px 8px; color: {acc}; }}
            QComboBox QAbstractItemView {{ background-color: #101010; color: {acc}; selection-background-color: {acc}; selection-color: #000000; }}
            QScrollArea {{ border: none; }}
            QPushButton {{ background-color: transparent; border: 1px solid {acc}; border-radius: 4px; font-weight: bold; padding: 4px 8px; color: {acc}; }}
            QPushButton:hover {{ background-color: {acc}; color: #000000; }}
            QLabel {{ font-weight: bold; background: transparent; color: {acc}; }}
            QToolTip {{ background-color: #000000; color: #ffffff; border: 1px solid #333333; padding: 4px; }}
        """)

# Main translucent application window.
class XenoGlassGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Xeno")
        self.resize(820, 560)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self.vault = VaultDB()
        self.planner = PlannerDB()
        self.full_planner = FullPlannerWindow(self.planner, self.vault)
        self.mini_overlay = MiniOverlayWindow(self.planner, self.vault)

        self.socket_server = SocketServerThread()
        self.socket_server.toggle_overlay_signal.connect(self.toggle_mini_overlay)
        self.socket_server.start()

        self.listener = None
        self.tts_worker = TTSWorker(self.vault)
        self.attached_file = None
        self.old_pos = None
        self.all_models = []
        self.model_providers = {}
        self.active_session = []
        self.session_digest = ""

        root_widget = QWidget()
        root_widget.setObjectName("RootGlass")
        root_layout = QHBoxLayout(root_widget)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        sidebar = QVBoxLayout()
        sidebar.setSpacing(8)
        sidebar.setContentsMargins(0, 0, 0, 0)

        self.btn_owner_mode = QPushButton("∞")
        self.btn_owner_mode.setCheckable(True)
        self.btn_owner_mode.setFixedSize(36, 36)
        self.btn_owner_mode.setToolTip("Respond to Everyone (∞) / Owner Only (◉)")
        self.btn_owner_mode.toggled.connect(self.toggle_owner_mode)
        sidebar.addWidget(self.btn_owner_mode)

        self.btn_mic_toggle = QPushButton("◎")
        self.btn_mic_toggle.setCheckable(True)
        self.btn_mic_toggle.setFixedSize(36, 36)
        self.btn_mic_toggle.setToolTip("Voice Input")
        self.btn_mic_toggle.toggled.connect(self.toggle_mic)
        sidebar.addWidget(self.btn_mic_toggle)

        self.btn_speaker = QPushButton("♪")
        self.btn_speaker.setCheckable(True)
        self.btn_speaker.setFixedSize(36, 36)
        self.btn_speaker.setToolTip("Voice Output (TTS)")
        sidebar.addWidget(self.btn_speaker)

        self.btn_text_toggle = QPushButton("▤")
        self.btn_text_toggle.setCheckable(True)
        self.btn_text_toggle.setChecked(True)
        self.btn_text_toggle.setFixedSize(36, 36)
        self.btn_text_toggle.setToolTip("Toggle Text Response")
        self.btn_text_toggle.toggled.connect(self.toggle_text_box)
        sidebar.addWidget(self.btn_text_toggle)

        btn_planner = QPushButton("▦")
        btn_planner.setFixedSize(36, 36)
        btn_planner.setToolTip("Full-Screen Planner")
        btn_planner.clicked.connect(self.open_full_planner)
        sidebar.addWidget(btn_planner)

        btn_unload = QPushButton("-")
        btn_unload.setFixedSize(36, 36)
        btn_unload.setToolTip("Unload Logic Node VRAM")
        btn_unload.clicked.connect(self.unload_logic_vram)
        sidebar.addWidget(btn_unload)

        sidebar.addStretch()

        btn_settings = QPushButton("⚙\uFE0E")
        btn_settings.setFixedSize(36, 36)
        btn_settings.setToolTip("Settings")
        btn_settings.clicked.connect(self.open_settings)
        sidebar.addWidget(btn_settings)

        root_layout.addLayout(sidebar)

        self.divider = QFrame()
        self.divider.setObjectName("AccentDivider")
        self.divider.setFixedWidth(1)
        root_layout.addWidget(self.divider)

        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        win_bar = QHBoxLayout()
        win_bar.setSpacing(6)
        win_bar.addStretch()
        for sym, fn in [("—", self.showMinimized), ("□", self.toggle_maximize), ("✕", self.close)]:
            b = QPushButton(sym)
            b.setFixedSize(26, 26)
            b.clicked.connect(fn)
            win_bar.addWidget(b)
        right_layout.addLayout(win_bar)

        center_stack = QGridLayout()
        center_stack.setContentsMargins(0, 0, 0, 0)
        self.visualizer = VoiceVisualizer(self.vault.accent_color)
        center_stack.addWidget(self.visualizer, 0, 0)
        self.response_box = QTextEdit()
        self.response_box.setObjectName("ResponseOverlay")
        self.response_box.setReadOnly(True)
        center_stack.addWidget(self.response_box, 0, 0)
        self.response_box.raise_()
        right_layout.addLayout(center_stack, stretch=1)

        bot_layout = QHBoxLayout()
        bot_layout.setSpacing(6)

        self.btn_media = QPushButton("+")
        self.btn_media.setFixedSize(36, 36)
        self.btn_media.setToolTip("Attach File")
        self.btn_media.clicked.connect(self.pick_media_file)
        bot_layout.addWidget(self.btn_media)

        self.input_box = QLineEdit()
        self.input_box.setFixedHeight(36)
        self.input_box.returnPressed.connect(lambda: self.send_text(speaker="sir"))
        bot_layout.addWidget(self.input_box, stretch=1)

        right_layout.addLayout(bot_layout)
        root_layout.addLayout(right_layout, stretch=1)

        self.setCentralWidget(root_widget)
        self.populate_models()
        self.apply_style()
        mon("LOGIC", f"Xeno online | Logic Node='{self.vault.logic_node_model}' | Main='{self.vault.selected_model or 'None'}' | Catalog={len(self.all_models)}")

    def closeEvent(self, event):
        self.socket_server.stop()
        self.full_planner.close()
        self.mini_overlay.close()
        super().closeEvent(event)

    def open_full_planner(self):
        self.full_planner.refresh()
        self.full_planner.showFullScreen()
        self.full_planner.raise_()

    def toggle_mini_overlay(self):
        if self.mini_overlay.isVisible():
            self.mini_overlay.hide()
        else:
            self.mini_overlay.refresh()
            self.mini_overlay.show()
            self.mini_overlay.raise_()

    def refresh_planners(self):
        self.full_planner.refresh()
        self.mini_overlay.refresh()

    def unload_logic_vram(self):
        lm = self.vault.logic_node_model or "qwen2.5:7b"
        mon("VRAM", f"Unloading '{lm}' from GPU (keep_alive=0)...")
        def _drop():
            try:
                ollama.generate(model=lm, prompt="", keep_alive=0)
                mon("VRAM", f"'{lm}' dropped from VRAM")
            except Exception as e:
                mon("ERROR", f"VRAM unload error: {e}")
        threading.Thread(target=_drop, daemon=True).start()
        self.response_box.setText("<i>Logic Node unloaded from VRAM.</i>")

    def on_progress(self, msg: str):
        self.response_box.append(f"<i>{msg}</i>")
        if self.btn_speaker.isChecked():
            self.tts_worker.speak(msg)

    def on_session_updated(self, active_session: list, session_digest: str):
        self.active_session = active_session
        self.session_digest = session_digest

    def toggle_owner_mode(self, checked: bool):
        self.btn_owner_mode.setText("◉" if checked else "∞")
        if self.listener:
            self.listener.owner_only = checked

    def toggle_text_box(self, checked: bool):
        self.response_box.setVisible(checked)
        self.visualizer.set_opacity(0.25 if checked else 1.0)

    def populate_models(self):
        self.all_models = []
        self.model_providers = {}

        for prov in self.vault.get_active_providers_in_order():
            key_str = self.vault.get_priority_key(prov)
            if not key_str:
                continue
            if prov == "deepinfra":
                for name in fetch_deepinfra_models(key_str):
                    if name not in self.model_providers:
                        self.model_providers[name] = "deepinfra"
                        self.all_models.append(name)
            elif prov == "gemini":
                try:
                    client = genai.Client(api_key=key_str)
                    for m in client.models.list():
                        name = m.name.replace("models/", "")
                        if "gemini" in name and name not in self.model_providers:
                            self.model_providers[name] = "gemini"
                            self.all_models.append(name)
                except Exception as e:
                    mon("ERROR", f"Gemini list error: {e}")
            elif prov in PROVIDER_BASE_URLS:
                try:
                    client = OpenAI(api_key=key_str, base_url=PROVIDER_BASE_URLS[prov])
                    for m in client.models.list().data:
                        name = m.id
                        if name and name not in self.model_providers:
                            self.model_providers[name] = prov
                            self.all_models.append(name)
                except Exception as e:
                    mon("ERROR", f"{prov} list error: {e}")

        try:
            local_models = ollama.list()
            for m in (getattr(local_models, "models", None) or local_models.get("models", [])):
                m_name = (
                    getattr(m, "model", None)
                    or (m.get("model") if isinstance(m, dict) else None)
                    or (m.get("name") if isinstance(m, dict) else None)
                )
                if m_name and m_name not in self.model_providers:
                    self.model_providers[m_name] = "ollama"
                    self.all_models.append(m_name)
        except Exception as e:
            mon("ERROR", f"Ollama list error: {e}")

        if not self.vault.selected_model:
            if self.vault.pinned_models:
                self.vault.selected_model = self.vault.pinned_models[0]
            elif self.all_models:
                self.vault.selected_model = self.all_models[0]

    def toggle_maximize(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.old_pos = event.globalPosition().toPoint()

    def mouseMoveEvent(self, event):
        if self.old_pos:
            delta = event.globalPosition().toPoint() - self.old_pos
            self.move(self.x() + delta.x(), self.y() + delta.y())
            self.old_pos = event.globalPosition().toPoint()

    def mouseReleaseEvent(self, event):
        self.old_pos = None

    def pick_media_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Attach File")
        if path:
            self.attached_file = path
            self.input_box.setPlaceholderText(f"Attached: {os.path.basename(path)}")

    def apply_style(self):
        acc = self.vault.accent_color
        self.visualizer.set_color(acc)
        self.full_planner.refresh()
        self.mini_overlay.refresh()
        self.setStyleSheet(f"""
            #RootGlass {{ background-color: rgba(12, 12, 12, 95); border-radius: 10px; }}
            QWidget {{ color: {acc}; font-family: 'Consolas'; font-size: 13px; }}
            #AccentDivider {{ background-color: {acc}; border: none; }}
            #ResponseOverlay {{ background-color: rgba(0, 0, 0, 45); border: 1px solid {acc}; padding: 10px; border-radius: 6px; }}
            QLineEdit {{ background-color: rgba(0, 0, 0, 55); border: 1px solid {acc}; padding: 8px; border-radius: 6px; }}
            QPushButton {{ background-color: transparent; border: 1px solid {acc}; font-weight: bold; border-radius: 6px; color: {acc}; }}
            QPushButton:hover, QPushButton:checked {{ background-color: {acc}; color: #000000; }}
            QComboBox {{ background-color: rgba(0, 0, 0, 55); border: 1px solid {acc}; padding: 4px 8px; border-radius: 6px; color: {acc}; }}
            QComboBox QAbstractItemView {{ background-color: #101010; color: {acc}; selection-background-color: {acc}; selection-color: #000000; }}
            QToolTip {{ background-color: #000000; color: #ffffff; border: 1px solid #333333; padding: 4px; }}
        """)

    def open_settings(self):
        diag = SettingsDialog(self.vault, self)
        diag.exec()

    def toggle_mic(self, checked):
        if checked:
            self.response_box.setText("<i>Listening...</i>")
            self.listener = VoiceListener(self.btn_owner_mode.isChecked(), self.vault)
            self.listener.voice_active.connect(self.visualizer.set_active)
            self.listener.command_ready.connect(self.handle_voice_command)
            self.listener.start()
        else:
            self.response_box.setText("")
            if self.listener:
                self.listener.stop()
                self.listener = None
            self.visualizer.set_active(False)

    def handle_voice_command(self, text: str, speaker: str):
        self.input_box.setText(text)
        self.send_text(speaker=speaker)

    def send_text(self, speaker="sir"):
        prompt = self.input_box.text().strip()
        if not prompt:
            return
        self.input_box.clear()
        self.input_box.setPlaceholderText("")

        file_to_send = self.attached_file
        self.attached_file = None

        model_name = self.vault.selected_model or (self.vault.pinned_models[0] if self.vault.pinned_models else "")
        provider = self.model_providers.get(model_name, "")

        self.response_box.setText(f"<b>You:</b> {prompt}\n\n<i>...</i>")
        self.visualizer.set_active(True)

        self.worker = XenoWorker(
            prompt,
            model_name,
            provider,
            self.vault,
            self.planner,
            active_session=self.active_session,
            session_digest=self.session_digest,
            attached_file=file_to_send,
            speaker=speaker
        )
        self.worker.response_signal.connect(self.on_response)
        self.worker.progress_signal.connect(self.on_progress)
        self.worker.planner_updated.connect(self.refresh_planners)
        self.worker.session_updated.connect(self.on_session_updated)
        self.worker.start()

    def on_response(self, text):
        self.visualizer.set_active(False)
        self.response_box.setText(f"<b>Xeno:</b>\n{md_to_html(text)}")
        if self.btn_speaker.isChecked():
            self.tts_worker.speak(text)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = XenoGlassGUI()
    window.show()
    sys.exit(app.exec())
