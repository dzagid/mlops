"""Храним историю прогнозов и рассчитываем показатели для дашборда."""

import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path


def connect(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
                model TEXT NOT NULL, status TEXT NOT NULL, raw_input TEXT NOT NULL,
                features TEXT, prediction INTEGER, error TEXT
            )
        """)
        db.execute("BEGIN IMMEDIATE")
        columns = {row["name"] for row in db.execute("PRAGMA table_info(prediction_logs)")}
        for name, kind in (("duration_ms", "REAL"), ("http_code", "INTEGER"), ("version", "TEXT")):
            if name not in columns:
                db.execute(f"ALTER TABLE prediction_logs ADD COLUMN {name} {kind}")
        db.execute("CREATE INDEX IF NOT EXISTS logs_by_time ON prediction_logs(timestamp)")


def record(path, model, version, raw, features, price, error, code, duration_ms):
    with closing(connect(path)) as db, db:
        db.execute("""
            INSERT INTO prediction_logs
            (timestamp, model, version, status, raw_input, features, prediction, error,
             http_code, duration_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(sep=" ", timespec="seconds"), model, version,
            "success" if code == 200 else "error", json.dumps(raw, ensure_ascii=False),
            json.dumps(features) if features else None, price, error, code, duration_ms,
        ))


def dashboard_data(path, limit=20, page=1, model="", status="", period=""):
    filters, args = [], []
    if period in ("24", "168"):
        filters.append("timestamp >= ?")
        start = datetime.now() - timedelta(hours=int(period))
        args.append(start.isoformat(sep=" ", timespec="seconds"))
    if model:
        filters.append("model = ?")
        args.append(model)
    if status in ("success", "error"):
        filters.append("status = ?")
        args.append(status)
    source = " FROM prediction_logs"
    if filters:
        source += " WHERE " + " AND ".join(filters)
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        stats = dict(db.execute("""
            SELECT COUNT(*) AS total, COUNT(CASE WHEN status='success' THEN 1 END) AS ok_count,
                   AVG(CASE WHEN status='success' THEN prediction END) AS avg_price,
                   COUNT(duration_ms) AS timed, COUNT(CASE WHEN http_code >= 500 THEN 1 END) AS failures
        """ + source, args).fetchone())
        stats["p95"] = None
        if stats["timed"]:
            offset = math.ceil(stats["timed"] * 0.95) - 1
            query = "SELECT duration_ms" + source + " ORDER BY duration_ms DESC LIMIT 1 OFFSET ?"
            stats["p95"] = db.execute(query, [*args, stats["timed"] - 1 - offset]).fetchone()[0]
        stats["errors"] = stats["total"] - stats["ok_count"]
        stats["pages"] = max(1, math.ceil(stats["total"] / limit))
        stats["page"] = min(max(1, page), stats["pages"])
        models = db.execute("SELECT DISTINCT model FROM prediction_logs ORDER BY 1")
        stats["models"] = [row[0] for row in models]
        stats["hours"] = db.execute("""
            SELECT substr(timestamp, 1, 13) AS hour,
                   COUNT(*) AS n, SUM(status='success') AS ok
        """ + source + " GROUP BY hour ORDER BY hour DESC LIMIT 12", args).fetchall()[::-1]
        stats["peak"] = max((row["n"] for row in stats["hours"]), default=1)
        rows = db.execute("SELECT *" + source + " ORDER BY id DESC LIMIT ? OFFSET ?",
                          [*args, limit, (stats["page"] - 1) * limit]).fetchall()
    records = []
    for row in rows:
        item = dict(row)
        raw = json.loads(row["raw_input"])
        item["raw_input"] = raw if isinstance(raw, dict) else {}
        item["features"] = json.loads(row["features"]) if row["features"] else None
        records.append(item)
    return records, stats
