import csv
import io
import os
import sqlite3
from datetime import datetime
from flask import Flask, jsonify, make_response, render_template, request
from waitress import serve

from engine import DURATION_SECONDS, analyze_pair
from pairs import PAIRS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "signals.db")

app = Flask(__name__, template_folder="templates", static_folder="static")


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                duration TEXT NOT NULL,
                duration_seconds INTEGER NOT NULL DEFAULT 300,
                direction TEXT NOT NULL,
                accuracy INTEGER NOT NULL,
                matched_ind INTEGER NOT NULL,
                entry_time TEXT NOT NULL,
                entry_ts INTEGER NOT NULL DEFAULT 0,
                expires_at TEXT NOT NULL DEFAULT '',
                expires_ts INTEGER NOT NULL DEFAULT 0,
                outcome TEXT NOT NULL DEFAULT 'PENDING',
                summary_line TEXT NOT NULL DEFAULT '',
                reasons_line TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(signals)").fetchall()
        }
        migrations = {
            "duration_seconds": "INTEGER NOT NULL DEFAULT 300",
            "entry_ts": "INTEGER NOT NULL DEFAULT 0",
            "expires_at": "TEXT NOT NULL DEFAULT ''",
            "expires_ts": "INTEGER NOT NULL DEFAULT 0",
        }
        for col, col_def in migrations.items():
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE signals ADD COLUMN {col} {col_def}")
        conn.commit()


def compute_stats(rows: list[sqlite3.Row]) -> dict:
    it_count = sum(1 for r in rows if r["outcome"] == "IT")
    otm_count = sum(1 for r in rows if r["outcome"] == "OTM")
    settled = it_count + otm_count
    win_rate = round((it_count / settled) * 100.0, 1) if settled > 0 else 0.0
    return {
        "it": it_count,
        "otm": otm_count,
        "pending": sum(1 for r in rows if r["outcome"] == "PENDING"),
        "total": len(rows),
        "win_rate": win_rate,
    }


@app.route("/")
def index():
    return render_template("index.html", total_pairs=len(PAIRS))


@app.route("/api/pairs")
def api_pairs():
    market = request.args.get("market", "All").strip()
    category = request.args.get("category", "All").strip()
    search = request.args.get("search", "").strip().lower()

    filtered = []
    for p in PAIRS:
        if market != "All" and p["market"].lower() != market.lower():
            continue
        if category != "All" and p["category"].lower() != category.lower():
            continue
        if search:
            hay = f"{p['symbol']} {p['name']} {p['market']} {p['category']}".lower()
            if search not in hay:
                continue
        filtered.append(p)

    return jsonify({
        "pairs": filtered,
        "filtered_count": len(filtered),
        "total_count": len(PAIRS),
    })


@app.route("/api/analyze")
def api_analyze():
    symbol = request.args.get("symbol", "EUR/USD").strip()
    duration = request.args.get("duration", "5m").strip()
    return jsonify(analyze_pair(symbol, duration))


@app.route("/api/signals", methods=["GET"])
def api_get_signals():
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM signals ORDER BY id DESC LIMIT 100").fetchall()
    return jsonify({
        "signals": [dict(r) for r in rows],
        "stats": compute_stats(rows),
    })


@app.route("/api/signals", methods=["POST"])
def api_create_signal():
    data = request.get_json(force=True, silent=True) or {}
    symbol = str(data.get("symbol", "EUR/USD")).strip()
    duration = str(data.get("duration", "5m")).strip()

    analysis = analyze_pair(symbol, duration)
    ind = analysis["indicators"]
    summary_line = (
        f"Certainty: {analysis['certainty_pct']}% | ADX: {ind['adx']} | "
        f"Stoch %K: {ind['stoch_k']} | CCI: {ind['cci']} | W%R: {ind['wpr']} | "
        f"RSI: {ind['rsi']} | ATR: {ind['atr_pct']}%"
    )
    reasons_line = " • ".join(ind["reasons"])
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur_sec = analysis.get("duration_seconds", DURATION_SECONDS.get(duration, 300))

    with get_db() as conn:
        cur = conn.execute(
            """
            INSERT INTO signals (
                symbol, duration, duration_seconds, direction, accuracy, matched_ind,
                entry_time, entry_ts, expires_at, expires_ts, outcome,
                summary_line, reasons_line, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?)
            """,
            (
                analysis["symbol"],
                analysis["duration"],
                dur_sec,
                analysis["direction"],
                analysis["certainty_pct"],
                analysis["matched_ind"],
                analysis["entry_time"],
                analysis["entry_ts"],
                analysis["expires_at"],
                analysis["expires_ts"],
                summary_line,
                reasons_line,
                created_at,
            ),
        )
        conn.commit()
        new_id = cur.lastrowid
        row = conn.execute("SELECT * FROM signals WHERE id = ?", (new_id,)).fetchone()
        rows = conn.execute("SELECT * FROM signals ORDER BY id DESC LIMIT 100").fetchall()

    return jsonify({
        "signal": dict(row),
        "analysis": analysis,
        "stats": compute_stats(rows),
    }), 201


@app.route("/api/signals/<int:signal_id>/outcome", methods=["PATCH"])
def api_update_outcome(signal_id: int):
    data = request.get_json(force=True, silent=True) or {}
    outcome = str(data.get("outcome", "")).strip().upper()
    if outcome not in {"IT", "OTM", "PENDING"}:
        return jsonify({"error": "Invalid outcome"}), 400

    with get_db() as conn:
        conn.execute("UPDATE signals SET outcome = ? WHERE id = ?", (outcome, signal_id))
        conn.commit()
        row = conn.execute("SELECT * FROM signals WHERE id = ?", (signal_id,)).fetchone()
        rows = conn.execute("SELECT * FROM signals ORDER BY id DESC LIMIT 100").fetchall()

    if not row:
        return jsonify({"error": "Signal not found"}), 404

    return jsonify({"signal": dict(row), "stats": compute_stats(rows)})


@app.route("/api/signals/clear", methods=["POST"])
def api_clear_signals():
    with get_db() as conn:
        conn.execute("DELETE FROM signals")
        conn.commit()
    return jsonify({
        "signals": [],
        "stats": {"it": 0, "otm": 0, "pending": 0, "total": 0, "win_rate": 0.0},
    })


@app.route("/api/export.csv")
def api_export_csv():
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM signals ORDER BY id DESC").fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "ID", "Symbol", "Duration", "Duration (s)", "Direction",
        "Certainty / Accuracy (%)", "Matched Indicators", "Entry Time",
        "Expires At", "Outcome", "Summary", "Confluence", "Created At"
    ])
    for r in rows:
        writer.writerow([
            r["id"], r["symbol"], r["duration"], r["duration_seconds"],
            r["direction"], r["accuracy"], r["matched_ind"], r["entry_time"],
            r["expires_at"], r["outcome"], r["summary_line"],
            r["reasons_line"], r["created_at"]
        ])

    resp = make_response(output.getvalue())
    resp.headers["Content-Type"] = "text/csv; charset=utf-8"
    resp.headers["Content-Disposition"] = "attachment; filename=abid_shariar_kali_studio_history.csv"
    return resp


if __name__ == "__main__":
    init_db()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    print(f"ABID SHARIAR SIGNAL STUDIO running on http://{host}:{port}")
    serve(app, host=host, port=port, threads=6)