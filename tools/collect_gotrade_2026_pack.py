"""Collect 2026 @GoTrade YouTube catalog and key Russian subtitle transcripts for DeepResearch.

Strictly polite & offline-safe on repo code: never touches trading processes, exchanges, or src/.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

CHANNEL_URL = "https://www.youtube.com/@GoTrade/videos"
ALWAYS_INCLUDE_ID = "5aka6jtFyuU"
PRIORITY_KEYWORDS = (
    "индикатор",
    "стратег",
    "ликвидн",
    "выходн",
    "сетап",
    "разворот",
    "сигнал",
    "тренд",
    "go trade",
    "gotrade",
    "бот",
    "сетк",
    "альткоин",
    "ликвидац",
)
SPAM_PATTERNS = (
    r"https?://\S+",
    r"t\.me/\S+",
    r"реферальн\S*",
    r"промокод\S*",
    r"скидк\S*\s+на\s+комисс\S*",
    r"подписывай\S*",
)


def _fmt_dur(sec: int | float | None) -> str:
    if not sec or sec <= 0:
        return "00:00"
    s = int(round(float(sec)))
    m, r = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{r:02d}" if h > 0 else f"{m:02d}:{r:02d}"


def _clean_description(desc: str | None) -> str:
    if not desc:
        return ""
    lines: list[str] = []
    for raw in str(desc).splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if any(re.search(pat, low) for pat in SPAM_PATTERNS):
            continue
        if len(line) < 6:
            continue
        lines.append(line)
        if len(lines) >= 2:
            break
    return " | ".join(lines)[:280]


def _normalize_date(raw_date: str | None) -> str | None:
    if not raw_date:
        return None
    s = re.sub(r"\D", "", str(raw_date))
    if len(s) != 8:
        return None
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}"


def _extract_2026_catalog(yt_dlp_bin: str, channel_url: str, *, max_scan: int = 350, stop_after_old: int = 5) -> list[dict[str, Any]]:
    """Stream metadata newest-first using yt-dlp --lazy-playlist and stop after 5 consecutive <2026 videos."""
    cmd = [
        yt_dlp_bin,
        "--lazy-playlist",
        "--skip-download",
        "--dump-json",
        "--no-warnings",
        "--sleep-requests",
        "0.5",
        "--playlist-end",
        str(max_scan),
        channel_url,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    consec_old = 0
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid = str(obj.get("id") or "").strip()
            if not vid or vid in seen_ids:
                continue
            seen_ids.add(vid)
            raw_ud = str(obj.get("upload_date") or "").strip()
            iso_date = _normalize_date(raw_ud)
            if iso_date is None and obj.get("timestamp"):
                iso_date = datetime.fromtimestamp(int(obj["timestamp"]), tz=timezone.utc).strftime("%Y-%m-%d")
            if iso_date is None:
                continue
            compact = iso_date.replace("-", "")
            if compact < "20260101":
                consec_old += 1
                if consec_old >= stop_after_old:
                    break
                continue
            consec_old = 0
            if compact > "20261231":
                continue
            items.append({
                "upload_date": iso_date,
                "id": vid,
                "title": str(obj.get("title") or "").strip(),
                "url": f"https://www.youtube.com/watch?v={vid}",
                "duration_sec": int(obj.get("duration") or 0),
                "duration_fmt": _fmt_dur(obj.get("duration")),
                "view_count": int(obj.get("view_count") or 0),
                "description_clean": _clean_description(obj.get("description")),
            })
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()

    items.sort(key=lambda r: (r["upload_date"], r["id"]))
    return items


def _priority_score(video: dict[str, Any]) -> int:
    if video["id"] == ALWAYS_INCLUDE_ID:
        return 10_000
    blob = f"{video['title']} {video['description_clean']}".lower()
    score = sum(3 for kw in PRIORITY_KEYWORDS if kw in blob)
    # Slight boost for longer analytical videos (8–45 min)
    dur = int(video.get("duration_sec") or 0)
    if 480 <= dur <= 2700:
        score += 1
    return score


def select_key_videos(catalog: list[dict[str, Any]], max_videos: int = 25) -> list[dict[str, Any]]:
    """Select up to `max_videos` evenly spread across 2026 months, prioritizing indicator/strategy videos."""
    if len(catalog) <= max_videos:
        return list(catalog)
    by_month: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in catalog:
        by_month[v["upload_date"][:7]].append(v)

    chosen: dict[str, dict[str, Any]] = {}
    for v in catalog:
        if v["id"] == ALWAYS_INCLUDE_ID:
            chosen[v["id"]] = v
            break

    # Pass 1: top-scoring video from each month
    for ym in sorted(by_month.keys()):
        if len(chosen) >= max_videos:
            break
        ranked = sorted(by_month[ym], key=lambda x: (-_priority_score(x), -x["view_count"], x["upload_date"]))
        for cand in ranked:
            if cand["id"] not in chosen:
                chosen[cand["id"]] = cand
                break

    # Pass 2: round-robin highest-scoring remaining across months
    month_queues: dict[str, list[dict[str, Any]]] = {
        ym: [v for v in sorted(vs, key=lambda x: (-_priority_score(x), -x["view_count"], x["upload_date"])) if v["id"] not in chosen]
        for ym, vs in sorted(by_month.items())
    }
    while len(chosen) < max_videos:
        added_any = False
        for ym in sorted(month_queues.keys()):
            if len(chosen) >= max_videos:
                break
            q = month_queues[ym]
            if q:
                cand = q.pop(0)
                chosen[cand["id"]] = cand
                added_any = True
        if not added_any:
            break

    return sorted(chosen.values(), key=lambda r: (r["upload_date"], r["id"]))


_TS_RE = re.compile(r"^(\d{2}:\d{2}:\d{2})\.\d+\s*-->")
_TAG_RE = re.compile(r"<[^>]+>")


def parse_vtt_to_clean_text(vtt_path: Path, *, max_chars: int = 8500) -> str:
    """Parse YouTube rolling VTT captions into deduplicated timestamped plain text."""
    raw = vtt_path.read_text(encoding="utf-8", errors="replace")
    cur_ts = "00:00"
    last_line = ""
    blocks: list[str] = []
    last_emitted_bucket = -1
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue
        m_ts = _TS_RE.match(line)
        if m_ts:
            hms = m_ts.group(1)
            cur_ts = hms[3:] if hms.startswith("00:") else hms
            continue
        clean = _TAG_RE.sub("", line).replace("&nbsp;", " ").replace("&amp;", "&").strip()
        clean = re.sub(r"\s+", " ", clean)
        if not clean or clean == last_line:
            continue
        if last_line and clean.startswith(last_line) and len(clean) > len(last_line):
            # Rolling caption update -> replace tail
            suffix = clean[len(last_line):].strip()
            last_line = clean
            if suffix:
                if blocks:
                    blocks[-1] = f"{blocks[-1]} {suffix}"
                else:
                    blocks.append(f"[{cur_ts}] {suffix}")
            continue
        last_line = clean
        # Group into ~15-30s readability buckets using minute/30s markers
        parts = cur_ts.split(":")
        sec_total = (int(parts[0]) * 60 + int(parts[1])) if len(parts) == 2 else (int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2]))
        bucket = sec_total // 30
        if bucket != last_emitted_bucket or not blocks:
            blocks.append(f"[{cur_ts}] {clean}")
            last_emitted_bucket = bucket
        else:
            blocks[-1] = f"{blocks[-1]} {clean}"

    text = "\n".join(blocks).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + "\n...[truncated]..."
    return text


def _extract_mentions(text: str) -> str:
    low = text.lower()
    found: list[str] = []
    for kw in (
        "rsi", "macd", "ema", "sma", "vwap", "atr", "bollinger", "adx", "supertrend",
        "ликвидност", "ліквідност", "стоп", "фьючерс", "спот", "биткоин", "btc", "eth", "xrp",
        "выходн", "понедельник", "фандинг", "открытый интерес", "oi", "тренд", "флэт", "боковик",
        "gotrade", "go trade", "индикатор", "сетап", "разворот", "дивергенц",
    ):
        if kw in low:
            found.append(kw)
    return ", ".join(found[:12]) if found else "general market commentary"


def fetch_ru_transcript(yt_dlp_bin: str, video_id: str, url: str, tmp_dir: Path, *, max_chars: int) -> tuple[str | None, str | None]:
    """Fetch Russian subtitles/auto-captions politely. Returns `(clean_text, error)`."""
    out_tmpl = str(tmp_dir / f"{video_id}.%(ext)s")
    cmd = [
        yt_dlp_bin,
        "--skip-download",
        "--write-auto-sub",
        "--write-sub",
        "--sub-lang",
        "ru",
        "--sub-format",
        "vtt",
        "--no-warnings",
        "--sleep-requests",
        "0.5",
        "-o",
        out_tmpl,
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT"
    vtts = sorted(tmp_dir.glob(f"{video_id}*.vtt"))
    if not vtts:
        err = (proc.stderr or "").strip().splitlines()
        return None, (err[-1][:140] if err else "NO_RU_CAPTIONS")
    try:
        txt = parse_vtt_to_clean_text(vtts[0], max_chars=max_chars)
        return (txt if txt else None), (None if txt else "EMPTY_VTT")
    except Exception as exc:
        return None, f"PARSE_ERR:{exc}"


def collect_pack(out_dir: Path, *, yt_dlp_bin: str = ".venv/bin/yt-dlp", max_transcripts: int = 25, max_total_kb: int = 240) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = _extract_2026_catalog(yt_dlp_bin, CHANNEL_URL)
    monthly = Counter(v["upload_date"][:7] for v in catalog)
    monthly_counts = {f"2026-{m:02d}": int(monthly.get(f"2026-{m:02d}", 0)) for m in range(1, 13)}

    # 1) gotrade_2026_catalog.txt
    txt_lines = [
        f"{v['upload_date']} | {v['duration_fmt']} | {v['title']} | {v['url']}"
        for v in catalog
    ]
    (out_dir / "gotrade_2026_catalog.txt").write_text("\n".join(txt_lines) + ("\n" if txt_lines else ""), encoding="utf-8")

    # 2) gotrade_2026_catalog.md
    date_range = f"{catalog[0]['upload_date']} -> {catalog[-1]['upload_date']}" if catalog else "NONE"
    md_cat = [
        "# @GoTrade 2026 YouTube Video Catalog",
        "",
        f"- **Channel:** `{CHANNEL_URL}`",
        f"- **Total 2026 Videos:** `{len(catalog)}`",
        f"- **Date Range:** `{date_range}`",
        "",
        "## Monthly Counts (2026)",
        "| Month | Videos |",
        "| :--- | :---: |",
    ]
    for ym, cnt in monthly_counts.items():
        md_cat.append(f"| `{ym}` | {cnt} |")
    md_cat.extend([
        "",
        "## Chronological Catalog (Oldest → Newest)",
        "| Date | Duration | Views | Title | URL |",
        "| :--- | :---: | :---: | :--- | :--- |",
    ])
    for v in catalog:
        safe_title = v["title"].replace("|", "/")
        md_cat.append(f"| `{v['upload_date']}` | `{v['duration_fmt']}` | {v['view_count']:,} | {safe_title} | {v['url']} |")
    (out_dir / "gotrade_2026_catalog.md").write_text("\n".join(md_cat) + "\n", encoding="utf-8")

    # 3) Fetch key transcripts capped so total markdown stays <= 240 KB (< 250 KB)
    selected = select_key_videos(catalog, max_videos=max_transcripts)
    per_video_max_chars = max(2500, min(8500, int((max_total_kb * 1024 * 0.50) / max(len(selected), 1))))
    # Remember Cyrillic UTF-8 is ~2 bytes/char, so bytes ~= 2 * chars -> target ~0.50 * max_total_kb / N
    fetched_list: list[dict[str, Any]] = []
    failed_list: list[dict[str, str]] = []
    tr_sections = [
        "# @GoTrade 2026 Key Indicator & Strategy Transcripts (DeepResearch Pack)",
        "",
        f"- **Selected Videos:** `{len(selected)}` (from `{len(catalog)}` total 2026 videos)",
        f"- **Date Range:** `{date_range}`",
        "",
    ]
    with tempfile.TemporaryDirectory(prefix="gotrade_vtt_") as td:
        tmp_path = Path(td)
        for v in selected:
            text, err = fetch_ru_transcript(yt_dlp_bin, v["id"], v["url"], tmp_path, max_chars=per_video_max_chars)
            if text is None:
                failed_list.append({"id": v["id"], "upload_date": v["upload_date"], "title": v["title"], "reason": err or "UNKNOWN"})
                continue
            mentions = _extract_mentions(text)
            fetched_list.append({"id": v["id"], "upload_date": v["upload_date"], "title": v["title"], "chars": len(text)})
            tr_sections.extend([
                f"## [{v['upload_date']}] {v['title']} (`{v['duration_fmt']}`)",
                f"- **URL:** {v['url']}",
                f"- **Mentions:** {mentions}",
                "",
                text,
                "",
                "---",
                "",
            ])

    tr_md = "\n".join(tr_sections)
    # Hard byte safety cap <= 249 KB for DeepResearch attachment
    if len(tr_md.encode("utf-8")) > 249 * 1024:
        tr_md = tr_md.encode("utf-8")[: 248 * 1024].decode("utf-8", errors="ignore") + "\n\n...[pack capped at 248 KB]...\n"
    tr_path = out_dir / "gotrade_2026_key_transcripts.md"
    tr_path.write_text(tr_md, encoding="utf-8")
    tr_kb = round(tr_path.stat().st_size / 1024.0, 2)

    manifest = {
        "schema": "QE_GOTRADE_2026_PACK_V1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "channel_url": CHANNEL_URL,
        "total_2026_videos": len(catalog),
        "date_range": date_range,
        "monthly_counts": monthly_counts,
        "selected_for_transcripts": len(selected),
        "transcripts_fetched": len(fetched_list),
        "transcripts_failed": len(failed_list),
        "transcripts_file_kb": tr_kb,
        "fetched_videos": fetched_list,
        "failed_videos": failed_list,
    }
    (out_dir / "gotrade_2026_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Collect 2026 @GoTrade YouTube catalog & key Russian transcripts")
    p.add_argument("--out-dir", type=Path, default=Path("reports/gotrade_research"))
    p.add_argument("--yt-dlp-bin", default=".venv/bin/yt-dlp")
    p.add_argument("--max-transcripts", type=int, default=25)
    p.add_argument("--max-total-kb", type=int, default=240)
    args = p.parse_args(argv)
    m = collect_pack(args.out_dir, yt_dlp_bin=args.yt_dlp_bin, max_transcripts=args.max_transcripts, max_total_kb=args.max_total_kb)
    print(json.dumps({
        "total_2026_videos": m["total_2026_videos"],
        "date_range": m["date_range"],
        "transcripts_fetched": m["transcripts_fetched"],
        "transcripts_failed": m["transcripts_failed"],
        "transcripts_file_kb": m["transcripts_file_kb"],
        "monthly_counts": m["monthly_counts"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
