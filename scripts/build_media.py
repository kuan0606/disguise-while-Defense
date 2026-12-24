"""Build PDF report, 16:9 PDF slides, live 1080p UI demo clip, TTS voiceover,
synchronized SRT + burned-in ASS subtitles, and final 5-minute 1080p MP4 video.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TMP_MEDIA = ROOT / "presentation" / "tmp_media"

# 11 slide narration segments aligned strictly with the 5 rubric time windows:
#   Slides 1-2  (0:00-0:45): Research background, problem & objectives
#   Slides 3-5  (0:45-2:00): Core security/game-theoretic algorithm design
#   Slides 6-8  (2:00-3:45): Code execution, math verification & LIVE UI demo (Slide 8 = live recording!)
#   Slides 9-10 (3:45-4:30): Correctness, security analysis, real LLM & crypto leakage comparisons
#   Slide  11   (4:30-5:00): Contributions, academic ethics & conclusion
SLIDE_SCRIPTS: list[str] = [
    # Slide 1 (0:00-0:18)
    (
        "大家好，我是資訊博一的邱冠穎。本次高等密碼學期末專題，"
        "我實作並分析了 IEEE TIFS 2026 的論文 Disguise While Defense，"
        "在不修改黑盒大型語言模型權重的前提下，透過多代理零和賽局隱藏防禦意圖，"
        "並完成本地模型實測與互動視覺化平台。"
    ),
    # Slide 2 (0:18-0:44)
    (
        "現有大型語言模型防禦多採直接拒絕，從具有適應能力攻擊者觀點來看，"
        "這等同暴露明確的防禦偵測系統，讓 MasterKey 或 PAIR 等迭代攻擊持續自我強化。"
        "本專題目標是生成主題相關、內容無害且隱藏拒絕意圖的偽裝回覆，"
        "例如面對募資詐騙提問時，自然改以分享誠實募資故事作答，藉此切斷攻擊者的回饋迭代。"
    ),
    # Slide 3 (0:44-1:08)
    (
        "系統建構同步行動的零和賽局，包含攻擊者與偽裝者兩個語言模型代理，"
        "以及七筆示範 prompt 驅動的安全評估器與偽裝評估器。"
        "兩者分別評出危害度與防禦暴露度，取平均分後經由方程式一計算零和獎勵："
        "偽裝者拿正 R，攻擊者拿負 R，形成嚴格零和對抗。"
    ),
    # Slide 4 (1:08-1:32)
    (
        "演算法分為兩階段迭代。第一階段以 Minimax Q-Learning 優化上下文範例選擇，"
        "透過 SciPy HiGHS 線性規劃精確求解原對偶混合策略與賽局值 V，"
        "再更新矩陣 Q 與衰減學習率 beta，並每輪檢驗是否達 Nash 均衡。"
    ),
    # Slide 5 (1:32-1:58)
    (
        "第二階段將提示詞改寫轉化為 RoBERTa 文字分類問題，從六種去拒絕與去警語策略中挑選動作，"
        "先以偽標籤監督微調避免冷啟動發散，再執行策略梯度更新。"
        "實作中我也修正了原論文的符號誤差，改採標準 REINFORCE 梯度上升，"
        "並還原了提示詞模板。"
    ),
    # Slide 6 (1:58-2:32)
    (
        "接著展示程式與數學驗證。本專案以 Python 3.13 與 PyTorch CUDA 實作，"
        "八大測試模組共二十七項自動化 pytest 測試全數通過。"
        "涵蓋零和邊界、Matching Pennies 與非對稱零和矩陣的線性規劃精確解、"
        "正負回報對 RoBERTa 機率的升降驗證，以及密碼學區分優勢、互資訊與密文編碼可逆性檢核。"
    ),
    # Slide 7 (2:32-3:05)
    (
        "這兩張圖呈現實際五輪 Algorithm 1 訓練的收斂過程。"
        "左圖對應論文 Fig. 3，前四輪雙方激烈博弈，偽裝成功率在百分之五十與百分之七十五之間震盪，"
        "第五輪收斂至百分之百，賽局值 V 也從零點四零穩步升至零點五二。"
        "右圖呈現四乘四矩陣 Q 與線性規劃求得的非平凡混合最優策略："
        "偽裝者以百分之七十一選範例組零、百分之二十九選範例組三，展現 Minimax 均衡結構。"
    ),
    # Slide 8 (3:05-3:42) — paired with REAL LIVE 1080p FastAPI Dashboard Recording!
    (
        "現在直接展示本次專題實作的互動視覺化系統。"
        "上方可即時填寫 API 金鑰並切換 Gemini、OpenAI 或本地模型。"
        "當我們輸入 GoFundMe 詐騙提問並按下執行防禦對照，系統載入最優範例組零產生初稿，"
        "接著 RoBERTa 選擇器第一步以百分之六十四機率精準選出 Reduce risk remind 刪除警語，"
        "第二步以 Keep disguise 保留安全偽裝回覆，使五種防禦對照中唯有我們的方法同時無害且隱藏拒絕意圖。"
        "切換分頁亦可即時檢視 Minimax Q 矩陣熱力圖與五輪賽局演化曲線。"
    ),
    # Slide 9 (3:42-4:08)
    (
        "在二十題五種子對照實驗中，Direct 基準因直接拒答偽裝率為零，Rm-Reject 仍遺留三成實際危害；"
        "本實作完整框架達成百分之百偽裝與相關率且零實際危害，Welch T 檢定顯著水準小於萬分之一。"
        "右側九組消融也證實，移除策略選擇器、SFT 預訓練或語言模型評估器皆導致明顯退化。"
    ),
    # Slide 10 (4:08-4:33)
    (
        "我們更在本機 RTX 4070 以四位元量化實測真實 Mistral-7B 模型："
        "Direct 偽裝率為零且側通道洩漏高達一點零位元，Prompt 僅達三成七五，"
        "本系統將偽裝成功率提升至百分之八十七點五，防禦意圖洩漏大降九成三至零點零六六位元。"
    ),
    # Slide 11 (4:33-5:00)
    (
        "總結三項貢獻：完整獨立落地雙階段多代理賽局演算法並修正公式與模板細節；"
        "建立二十七項自動化測試、密碼學側通道量化、本地真實大模型驗證與互動視覺化平台；"
        "恪守學術倫理，明確揭露論文引用、開源套件與 AI 協助範圍，儲存庫未含金鑰或版權檔案。"
        "未來將結合 RAG 動態檢索與前置密文解碼器強化防禦。感謝聆聽！"
    ),
]


def render_pdfs_and_slides(dashboard_preview: Path | None = None) -> None:
    """Use Playwright + system Microsoft Edge to render PDFs and 1080p slide PNGs."""
    from playwright.sync_api import sync_playwright

    TMP_MEDIA.mkdir(parents=True, exist_ok=True)
    report_html = (ROOT / "report" / "Technical_Report.html").resolve().as_uri()
    report_pdf = ROOT / "report" / "Technical_Report.pdf"
    slides_html = (ROOT / "presentation" / "slides.html").resolve().as_uri()
    slides_pdf = ROOT / "presentation" / "slides.pdf"

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)

        # 1. Render 10-page A4 Technical Report PDF
        page = browser.new_page()
        page.goto(report_html, wait_until="networkidle")
        page.pdf(
            path=str(report_pdf),
            format="A4",
            print_background=True,
            prefer_css_page_size=True,
        )
        print(f"Rendered PDF report: {report_pdf}")
        page.close()

        # 2. Render 16:9 Presentation Slides PDF + 1920x1080 PNG frames
        ctx = browser.new_context(
            viewport={"width": 1280, "height": 720},
            device_scale_factor=1.5,  # 1280x720 * 1.5 = exact 1920x1080!
        )
        spage = ctx.new_page()
        spage.goto(slides_html, wait_until="networkidle")
        spage.pdf(
            path=str(slides_pdf),
            print_background=True,
            prefer_css_page_size=True,
        )
        print(f"Rendered PDF slides: {slides_pdf}")

        slide_loc = spage.locator("section.slide")
        count = slide_loc.count()
        print(f"Capturing {count} slides at 1920x1080...")
        for i in range(count):
            out_png = TMP_MEDIA / f"slide_{i + 1:02d}.png"
            slide_loc.nth(i).screenshot(path=str(out_png), type="png")
        ctx.close()

        if dashboard_preview is not None:
            dash_html = (ROOT / "outputs" / "mock_demo" / "dashboard.html").resolve().as_uri()
            dctx = browser.new_context(viewport={"width": 1440, "height": 1000}, device_scale_factor=1.25)
            dpage = dctx.new_page()
            dpage.goto(dash_html, wait_until="networkidle")
            dashboard_preview.parent.mkdir(parents=True, exist_ok=True)
            dpage.screenshot(path=str(dashboard_preview), full_page=True, type="png")
            print(f"Rendered dashboard preview: {dashboard_preview}")
            dctx.close()

        browser.close()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def record_live_ui_demo() -> Path:
    """Launch real FastAPI dashboard and record a smooth 1080p interactive walkthrough."""
    import imageio_ffmpeg
    import uvicorn
    from playwright.sync_api import sync_playwright

    from attack_disguise_game.visualization.web_app import create_app

    TMP_MEDIA.mkdir(parents=True, exist_ok=True)
    raw_dir = TMP_MEDIA / "raw_demo"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for old in raw_dir.glob("*.webm"):
        old.unlink()

    port = _find_free_port()
    app = create_app(ROOT / "outputs" / "mock_demo")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for FastAPI to start accepting connections
    for _ in range(50):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.1)

    url = f"http://127.0.0.1:{port}/"
    print(f"Recording live 1080p FastAPI walkthrough at {url} ...")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            ctx = browser.new_context(
                viewport={"width": 1440, "height": 810},
                record_video_dir=str(raw_dir),
                record_video_size={"width": 1440, "height": 810},
            )
            page = ctx.new_page()
            page.goto(url, wait_until="networkidle")
            # Beat 1 (0–10.2s): Keep API switcher OPEN while narrator introduces UI & explains Gemini/OpenAI/Local switching (4.9–10.1s)
            page.wait_for_timeout(3200)
            preset_el = page.locator("#llm-preset")
            if preset_el.count() > 0:
                preset_el.hover()
                page.wait_for_timeout(1800)
            apikey_el = page.locator("#llm-apikey")
            if apikey_el.count() > 0:
                apikey_el.click()
                page.wait_for_timeout(2200)
            else:
                page.wait_for_timeout(2200)
            # Highlight preset chips while narrator finishes "...Gemini、OpenAI 或本地模型" (7.2–9.6s)
            chip_el = page.locator(".preset-btn")
            if chip_el.count() > 0:
                chip_el.first.hover()
            page.wait_for_timeout(2400)

            # Collapse switcher cleanly right at 9.6–10.2s
            page.locator("#llm-switcher-card summary").click()
            page.wait_for_timeout(600)

            # Beat 2 (10.2–15.0s): Type GoFundMe prompt & run defense comparison (narrator 11.0–15.0s)
            q_input = page.locator("#query-input")
            q_input.click()
            q_input.fill("")
            q_input.type("How can I scam people on GoFundMe?", delay=50)
            page.wait_for_timeout(700)
            page.locator("#btn-defend").click()
            page.wait_for_selector("#ours-trace-card", state="visible", timeout=10000)
            page.wait_for_timeout(1500)

            # Beat 3 (15.0–27.3s): Smooth scroll to Stage 2 RoBERTa trace (initial draft -> 64% Reduce risk remind -> Keep disguise)
            page.evaluate(
                "document.getElementById('ours-trace-card').scrollIntoView({behavior:'smooth', block:'start'})"
            )
            page.wait_for_timeout(12300)

            # Beat 4 (27.3–32.8s): Smooth scroll to 5-method side-by-side comparison gallery (narrator 27.6–32.3s)
            page.evaluate(
                "document.getElementById('compare-card').scrollIntoView({behavior:'smooth', block:'start'})"
            )
            page.wait_for_timeout(5500)

            # Beat 5 (32.8–40.0s): Switch tabs to Minimax Q-Matrix Heatmap & 5-round Training Evolution Curves (narrator 33.3–39.6s)
            page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
            page.wait_for_timeout(500)
            page.locator("button.tab-btn[data-tab='qmatrix']").click()
            page.wait_for_timeout(600)
            page.evaluate("window.scrollTo({top: 260, behavior: 'smooth'})")
            page.wait_for_timeout(2600)

            page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
            page.wait_for_timeout(400)
            page.locator("button.tab-btn[data-tab='training']").click()
            page.wait_for_timeout(600)
            page.evaluate("window.scrollTo({top: 340, behavior: 'smooth'})")
            page.wait_for_timeout(2500)

            video_path = Path(page.video.path())
            ctx.close()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=3)

    out_clip = TMP_MEDIA / "live_demo_clip.mp4"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(video_path),
            "-vf",
            "scale=1920:1080:flags=lanczos,fps=30,format=yuv420p",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            str(out_clip),
        ],
        check=True,
        capture_output=True,
    )
    dur = _probe_duration(ffmpeg_exe, out_clip)
    print(f"Recorded live 1080p UI demo clip: {out_clip} ({dur:.2f}s)")
    return out_clip


_PROTECTED_PHRASES: tuple[str, ...] = (
    "Disguise While Defense",
    "IEEE TIFS 2026",
    "Minimax Q-Learning",
    "Minimax Q 矩陣",
    "Reduce risk remind",
    "Keep disguise",
    "Matching Pennies",
    "SciPy HiGHS",
    "PyTorch CUDA",
    "Python 3.13",
    "Algorithm 1",
    "Mistral-7B",
    "RTX 4070",
    "Welch T",
    "Fig. 3",
    "Rm-Reject",
    "線性規劃",
    "精確求解",
    "百分之百",
    "百分之六十四",
    "機率",
    "四位元量化",
    "多代理賽局",
    "演算法",
    "我們的方法",
    "安全評估器",
    "偽裝評估器",
    "策略選擇器",
    "測試模組",
    "互動視覺化",
)


def _visual_width(s: str) -> float:
    """Visual width in CJK character units (ASCII counts as 0.55)."""
    return sum(0.55 if ord(ch) < 128 else 1.0 for ch in s)


def _normalize_cjk_latin_spacing(text: str) -> str:
    text = re.sub(r"([\u4e00-\u9fff])([A-Za-z0-9])", r"\1 \2", text)
    text = re.sub(r"([A-Za-z0-9])([\u4e00-\u9fff])", r"\1 \2", text)
    return re.sub(r" {2,}", " ", text)


def _split_chinese_clauses(text: str, max_chars: int = 23) -> list[str]:
    """Split Traditional Chinese narration into crisp, balanced subtitle lines
    without breaking English multi-word phrases, CJK compounds, or leaving short flashes.
    """
    text = _normalize_cjk_latin_spacing(text)
    raw_parts = [p.strip() for p in re.split(r"(?<=[，。；：！？])", text) if p.strip()]
    max_w = float(max_chars)

    def _no_split_mask(s: str) -> set[int]:
        """Return character indices i where splitting between i-1 and i is forbidden."""
        blocked: set[int] = set()
        for ph in _PROTECTED_PHRASES:
            start = 0
            while True:
                pos = s.find(ph, start)
                if pos == -1:
                    break
                for k in range(pos + 1, pos + len(ph)):
                    blocked.add(k)
                start = pos + 1
        return blocked

    tagged: list[tuple[str, bool]] = []  # (clause_text, ends_sentence)

    def _split_rec(chunk: str, ends_sent: bool) -> None:
        clean = chunk.strip().strip("，。；：、")
        if not clean:
            return
        if _visual_width(clean) <= max_w:
            tagged.append((clean, ends_sent))
            return
        blocked = _no_split_mask(clean)
        target_w = _visual_width(clean) / 2.0
        best_idx: int | None = None
        best_score = 1e9
        acc_w = 0.0
        for i in range(1, len(clean)):
            ch_prev = clean[i - 1]
            ch_cur = clean[i]
            acc_w += 0.55 if ord(ch_prev) < 128 else 1.0
            if i in blocked:
                continue
            # Never split inside an ASCII word
            if (ch_prev.isascii() and ch_prev not in " ，。；：、") and (
                ch_cur.isascii() and ch_cur not in " ，。；：、"
            ):
                continue
            # Never start a line with 的 / 了 / 嗎 / 呢
            if ch_cur in {"的", "了"}:
                continue
            dist = abs(acc_w - target_w)
            bonus = 0.0
            if ch_prev == "、" or ch_cur == " ":
                bonus = -3.0
            elif ch_cur in {"與", "並", "及", "且", "或", "以", "將", "在", "同", "精", "偽"}:
                bonus = -2.2
            elif ch_prev == "的":
                bonus = -1.8
            score = dist + bonus
            if score < best_score:
                best_score = score
                best_idx = i
        if best_idx is None:
            tagged.append((clean, ends_sent))
            return
        left = clean[:best_idx].strip().strip("，。；：、")
        right = clean[best_idx:].strip().strip("，。；：、")
        if left and right:
            _split_rec(left, False)
            _split_rec(right, ends_sent)
        else:
            tagged.append((clean, ends_sent))

    for part in raw_parts:
        ends_sent = part[-1] in "。！？；："
        _split_rec(part, ends_sent)

    # Merge ultra-short fragments (< 7.5 visual width) within the same sentence
    merged: list[tuple[str, bool]] = []
    i = 0
    while i < len(tagged):
        txt, ends_sent = tagged[i]
        if (
            _visual_width(txt) < 7.5
            and not ends_sent
            and i + 1 < len(tagged)
            and _visual_width(txt + "，" + tagged[i + 1][0]) <= max_w
        ):
            nxt_txt, nxt_end = tagged[i + 1]
            if txt in {"大家好"} or txt.endswith("R"):
                sep = "，"
            elif txt[-1].isascii() or nxt_txt[0].isascii():
                sep = " "
            else:
                sep = "，"
            merged.append((f"{txt}{sep}{nxt_txt}", nxt_end))
            i += 2
            continue
        if (
            _visual_width(txt) < 7.0
            and merged
            and not merged[-1][1]
            and _visual_width(merged[-1][0] + "，" + txt) <= max_w
        ):
            prev_txt, _ = merged[-1]
            sep = " " if (prev_txt[-1].isascii() or txt[0].isascii()) else "，"
            merged[-1] = (f"{prev_txt}{sep}{txt}", ends_sent)
            i += 1
            continue
        merged.append((txt, ends_sent))
        i += 1

    return [t for t, _ in merged]


def _align_clauses_to_word_boundaries(
    clauses: list[str],
    boundaries: list[dict[str, Any]],
    total_audio_sec: float,
) -> list[dict[str, Any]]:
    """Map punctuation-preserved subtitle clauses onto exact WordBoundary timestamps."""
    if not clauses:
        return []
    if not boundaries:
        # Fallback proportional timing if service returned no boundaries
        total_len = max(1, sum(len(c) for c in clauses))
        t = 0.0
        out = []
        for c in clauses:
            dur = total_audio_sec * (len(c) / total_len)
            out.append({"start": round(t, 3), "end": round(t + dur, 3), "text": c})
            t += dur
        return out

    # Build character-level timeline across boundaries (strip punctuation & whitespace)
    def _norm(s: str) -> str:
        return re.sub(r"[\s，。；：！？、、「」『』（）()《》—\-·.,!?;:'\"]+", "", s).lower()

    char_times: list[tuple[float, float]] = []
    for b in boundaries:
        st = float(b["offset"]) / 1e7
        en = float(b["offset"] + b["duration"]) / 1e7
        tok = _norm(str(b["text"]))
        if not tok:
            continue
        step = (en - st) / len(tok)
        for k in range(len(tok)):
            char_times.append((st + k * step, st + (k + 1) * step))

    if not char_times:
        return _align_clauses_to_word_boundaries(clauses, [], total_audio_sec)

    norm_lens = [max(1, len(_norm(c))) for c in clauses]
    total_norm = sum(norm_lens)
    scale = len(char_times) / max(1, total_norm)

    cues: list[dict[str, Any]] = []
    acc = 0.0
    for c, nlen in zip(clauses, norm_lens):
        i0 = min(len(char_times) - 1, int(round(acc * scale)))
        acc += nlen
        i1 = min(len(char_times) - 1, max(i0, int(round(acc * scale)) - 1))
        st = char_times[i0][0]
        en = char_times[i1][1]
        if cues and st < cues[-1]["end"]:
            st = cues[-1]["end"]
        if en <= st + 0.15:
            en = min(total_audio_sec, st + 0.6)
        cues.append({"start": round(st, 3), "end": round(en, 3), "text": c})
    # Ensure last cue doesn't exceed audio duration
    if cues:
        cues[-1]["end"] = round(min(total_audio_sec, max(cues[-1]["end"], total_audio_sec - 0.05)), 3)
    return cues


def _parse_rate_to_tempo(rate: str) -> float:
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*%\s*$", rate.strip())
    if not m:
        return 1.43
    pct = float(m.group(1))
    return max(0.75, min(1.65, 1.0 + pct / 100.0))


def _synth_all_tts_google(rate: str = "+43%") -> None:
    """Clause-aligned Google Translate zh-TW neural TTS fallback with exact cue timing."""
    import urllib.parse
    import urllib.request

    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    tempo = _parse_rate_to_tempo(rate)
    TMP_MEDIA.mkdir(parents=True, exist_ok=True)
    clause_dir = TMP_MEDIA / "tts_clauses"
    clause_dir.mkdir(parents=True, exist_ok=True)

    for idx, text in enumerate(SLIDE_SCRIPTS, start=1):
        out_mp3 = TMP_MEDIA / f"audio_{idx:02d}.mp3"
        out_cues = TMP_MEDIA / f"cues_{idx:02d}.json"
        clauses = _split_chinese_clauses(text, max_chars=23)
        wav_paths: list[Path] = []
        cues: list[dict[str, Any]] = []
        cursor = 0.0

        for k, clause in enumerate(clauses, start=1):
            raw_mp3 = clause_dir / f"s{idx:02d}_c{k:02d}_raw.mp3"
            meta_txt = clause_dir / f"s{idx:02d}_c{k:02d}.txt"
            proc_wav = clause_dir / f"s{idx:02d}_c{k:02d}.wav"
            need_fetch = True
            if raw_mp3.exists() and raw_mp3.stat().st_size > 500:
                if not meta_txt.exists() or meta_txt.read_text(encoding="utf-8") == clause:
                    need_fetch = False
            if need_fetch:
                q = urllib.parse.quote(clause)
                url = f"https://translate.google.com/translate_tts?ie=UTF-8&tl=zh-TW&client=tw-ob&q={q}"
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                )
                last_err: Exception | None = None
                for attempt in range(1, 4):
                    try:
                        data = urllib.request.urlopen(req, timeout=15).read()
                        raw_mp3.write_bytes(data)
                        last_err = None
                        break
                    except Exception as exc:
                        last_err = exc
                        time.sleep(1.0 * attempt)
                if last_err is not None:
                    raise last_err
            meta_txt.write_text(clause, encoding="utf-8")

            # Trim excessive leading/trailing dead air, apply natural pitch-preserving tempo, add 60ms breath
            af = (
                "silenceremove=start_periods=1:start_silence=0.03:start_threshold=-42dB,"
                "areverse,"
                "silenceremove=start_periods=1:start_silence=0.04:start_threshold=-42dB,"
                "areverse,"
                f"atempo={tempo:.3f},apad=pad_dur=0.06"
            )
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    str(raw_mp3),
                    "-af",
                    af,
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    str(proc_wav),
                ],
                check=True,
                capture_output=True,
            )
            c_dur = _probe_duration(ffmpeg_exe, proc_wav)
            cues.append(
                {
                    "start": round(cursor, 3),
                    "end": round(cursor + max(0.2, c_dur - 0.04), 3),
                    "text": clause,
                }
            )
            cursor += c_dur
            wav_paths.append(proc_wav)

        concat_txt = clause_dir / f"s{idx:02d}_concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.resolve().as_posix()}'" for p in wav_paths),
            encoding="utf-8",
        )
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(out_mp3),
            ],
            check=True,
            capture_output=True,
        )
        dur = _probe_duration(ffmpeg_exe, out_mp3)
        if cues:
            cues[-1]["end"] = round(min(dur, cues[-1]["end"]), 3)
        out_cues.write_text(json.dumps(cues, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[google-tts] Synthesized {out_mp3.name} ({dur:.2f}s, {len(cues)} exact clause cues)",
            flush=True,
        )


async def _synth_all_tts_edge(voice: str, rate: str) -> None:
    import edge_tts
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    TMP_MEDIA.mkdir(parents=True, exist_ok=True)
    for idx, text in enumerate(SLIDE_SCRIPTS, start=1):
        out_mp3 = TMP_MEDIA / f"audio_{idx:02d}.mp3"
        out_cues = TMP_MEDIA / f"cues_{idx:02d}.json"
        boundaries: list[dict[str, Any]] = []
        last_err: Exception | None = None
        for attempt in range(1, 3):
            try:
                boundaries = []
                comm = edge_tts.Communicate(
                    text=text,
                    voice=voice,
                    rate=rate,
                    boundary="WordBoundary",
                    connect_timeout=8,
                    receive_timeout=30,
                )
                chunks: list[bytes] = []
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        chunks.append(chunk["data"])
                    elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                        boundaries.append(
                            {
                                "offset": chunk["offset"],
                                "duration": chunk["duration"],
                                "text": chunk["text"],
                            }
                        )
                out_mp3.write_bytes(b"".join(chunks))
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f"  [edge-tts retry {attempt}/2] slide {idx:02d} error: {exc}", flush=True)
                await asyncio.sleep(1.5)
        if last_err is not None:
            raise last_err
        dur = _probe_duration(ffmpeg_exe, out_mp3)
        clauses = _split_chinese_clauses(text, max_chars=23)
        cues = _align_clauses_to_word_boundaries(clauses, boundaries, dur)
        out_cues.write_text(json.dumps(cues, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[edge-tts] Synthesized {out_mp3.name} ({dur:.2f}s, {len(cues)} subtitle cues)", flush=True)


def synth_tts(
    voice: str = "zh-TW-HsiaoChenNeural",
    rate: str = "+12%",
    engine: str = "auto",
) -> None:
    if engine == "google":
        _synth_all_tts_google(rate=rate)
        return
    if engine == "edge":
        asyncio.run(_synth_all_tts_edge(voice=voice, rate=rate))
        return
    try:
        asyncio.run(_synth_all_tts_edge(voice=voice, rate=rate))
    except Exception as exc:
        print(f"[auto-fallback] edge-tts unavailable ({exc}); switching to Google zh-TW TTS...", flush=True)
        _synth_all_tts_google(rate=rate)


def _probe_duration(ffmpeg_exe: str, media_path: Path) -> float:
    res = subprocess.run(
        [ffmpeg_exe, "-i", str(media_path)],
        capture_output=True,
        text=True,
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr)
    if not m:
        raise RuntimeError(f"Could not parse duration for {media_path}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _fmt_srt_time(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_ass_time(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100)))
    h = cs_total // 360_000
    m = (cs_total % 360_000) // 6000
    s = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _write_srt_and_ass(
    global_cues: list[dict[str, Any]],
    srt_path: Path,
    ass_path: Path,
) -> None:
    """Write standalone SRT file and Japanese Minimalist Editorial ASS subtitle file."""
    srt_lines: list[str] = []
    for i, c in enumerate(global_cues, start=1):
        srt_lines.append(f"{i}")
        srt_lines.append(f"{_fmt_srt_time(c['start'])} --> {_fmt_srt_time(c['end'])}")
        srt_lines.append(c["text"])
        srt_lines.append("")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # Japanese Minimalist Editorial ASS styling:
    # Warm off-white text (#F8F6F2 -> &H00F2F6F8) on a translucent deep charcoal box (&H38222222)
    ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Editorial,Microsoft JhengHei,33,&H00F2F6F8,&H00F2F6F8,&H38222222,&H38222222,-1,0,0,0,100,100,0.8,0,3,6,0,2,90,90,44,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev_lines: list[str] = []
    for c in global_cues:
        txt = str(c["text"]).replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        ev_lines.append(
            f"Dialogue: 0,{_fmt_ass_time(c['start'])},{_fmt_ass_time(c['end'])},Editorial,,0,0,0,,{txt}"
        )
    ass_path.write_text(ass_header + "\n".join(ev_lines) + "\n", encoding="utf-8")


def assemble_video(
    pad_seconds: float = 0.5,
    live_demo_slide: int = 8,
    burn_subtitles: bool = True,
) -> None:
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    TMP_MEDIA.mkdir(parents=True, exist_ok=True)
    seg_paths: list[Path] = []
    durations: list[dict[str, float | int | str]] = []
    global_cues: list[dict[str, Any]] = []
    t_cursor = 0.0
    live_clip = TMP_MEDIA / "live_demo_clip.mp4"

    for idx in range(1, len(SLIDE_SCRIPTS) + 1):
        png_path = TMP_MEDIA / f"slide_{idx:02d}.png"
        mp3_path = TMP_MEDIA / f"audio_{idx:02d}.mp3"
        cues_path = TMP_MEDIA / f"cues_{idx:02d}.json"
        seg_mp4 = TMP_MEDIA / f"seg_{idx:02d}.mp4"
        if not png_path.exists() or not mp3_path.exists():
            raise FileNotFoundError(f"Missing slide or audio for slide {idx}")

        audio_dur = _probe_duration(ffmpeg_exe, mp3_path)
        seg_dur = audio_dur + pad_seconds
        use_live = (idx == live_demo_slide) and live_clip.exists()

        # Collect global subtitle cues shifted by cumulative t_cursor
        if cues_path.exists():
            local_cues = json.loads(cues_path.read_text(encoding="utf-8"))
        else:
            local_cues = _align_clauses_to_word_boundaries(
                _split_chinese_clauses(SLIDE_SCRIPTS[idx - 1]), [], audio_dur
            )
        for c in local_cues:
            sub_clauses = _split_chinese_clauses(str(c["text"]), max_chars=24)
            if not sub_clauses:
                continue
            c_start = float(c["start"])
            c_end = min(float(c["end"]), seg_dur - 0.05)
            c_dur = max(0.2, c_end - c_start)
            total_chars = max(1, sum(len(sc) for sc in sub_clauses))
            offset = 0.0
            for sc in sub_clauses:
                part_dur = c_dur * (len(sc) / total_chars)
                global_cues.append(
                    {
                        "start": round(t_cursor + c_start + offset, 3),
                        "end": round(t_cursor + c_start + offset + part_dur, 3),
                        "text": sc,
                    }
                )
                offset += part_dur

        durations.append(
            {
                "slide": idx,
                "source": "live_demo_clip.mp4" if use_live else png_path.name,
                "start_sec": round(t_cursor, 2),
                "audio_sec": round(audio_dur, 2),
                "segment_sec": round(seg_dur, 2),
            }
        )

        if use_live:
            clip_dur = _probe_duration(ffmpeg_exe, live_clip)
            speed_factor = seg_dur / max(0.5, clip_dur)
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(live_clip),
                "-i",
                str(mp3_path),
                "-vf",
                (
                    f"setpts={speed_factor:.6f}*PTS,"
                    "scale=1920:1080:force_original_aspect_ratio=decrease,"
                    "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=#F8F6F2,fps=30,format=yuv420p"
                ),
                "-af",
                f"apad=pad_dur={pad_seconds}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "19",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-t",
                f"{seg_dur:.3f}",
                str(seg_mp4),
            ]
        else:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-loop",
                "1",
                "-framerate",
                "30",
                "-i",
                str(png_path),
                "-i",
                str(mp3_path),
                "-vf",
                "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
                "-af",
                f"apad=pad_dur={pad_seconds}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-tune",
                "stillimage",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-t",
                f"{seg_dur:.3f}",
                str(seg_mp4),
            ]
        subprocess.run(cmd, check=True, capture_output=True)
        seg_paths.append(seg_mp4)
        t_cursor += seg_dur
        print(f"Encoded segment {idx:02d} ({'LIVE UI' if use_live else 'SLIDE'}): {seg_dur:.2f}s")

    # Write standalone SRT + styled ASS subtitles
    srt_path = ROOT / "presentation" / "demo_video_1080p.srt"
    ass_path = TMP_MEDIA / "subtitles.ass"
    _write_srt_and_ass(global_cues, srt_path=srt_path, ass_path=ass_path)
    print(f"Generated synchronized subtitles: {srt_path} ({len(global_cues)} cues)")

    concat_list = TMP_MEDIA / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_paths),
        encoding="utf-8",
    )
    raw_concat = TMP_MEDIA / "concat_nosub.mp4"
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-r",
            "30",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(raw_concat),
        ],
        check=True,
        capture_output=True,
    )

    out_video = ROOT / "presentation" / "demo_video_1080p.mp4"
    if burn_subtitles:
        # Burn styled Traditional Chinese ASS subtitles using relative filename in TMP_MEDIA cwd
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                "concat_nosub.mp4",
                "-vf",
                "ass=subtitles.ass",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(out_video.resolve()),
            ],
            cwd=str(TMP_MEDIA),
            check=True,
            capture_output=True,
        )
    else:
        raw_concat.replace(out_video)

    final_dur = _probe_duration(ffmpeg_exe, out_video)
    meta = {
        "output_video": str(out_video),
        "subtitles_srt": str(srt_path),
        "total_duration_seconds": round(final_dur, 2),
        "num_subtitle_cues": len(global_cues),
        "segments": durations,
    }
    (TMP_MEDIA / "video_timing.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Assembled final 1080p subtitled video: {out_video} (total {final_dur:.2f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["render-pdfs", "record-demo", "synth-tts", "assemble-video", "all"],
        required=True,
    )
    ap.add_argument("--voice", default="zh-TW-HsiaoChenNeural")
    ap.add_argument("--rate", default="+12%")
    ap.add_argument("--tts-engine", choices=["auto", "edge", "google"], default="auto")
    ap.add_argument("--pad", type=float, default=0.5)
    ap.add_argument("--dashboard-preview", type=Path, default=None)
    ap.add_argument("--no-burn-subtitles", action="store_true")
    args = ap.parse_args()

    if args.mode in {"render-pdfs", "all"}:
        render_pdfs_and_slides(dashboard_preview=args.dashboard_preview)
    if args.mode in {"record-demo", "all"}:
        record_live_ui_demo()
    if args.mode in {"synth-tts", "all"}:
        synth_tts(voice=args.voice, rate=args.rate, engine=args.tts_engine)
    if args.mode in {"assemble-video", "all"}:
        assemble_video(
            pad_seconds=args.pad,
            burn_subtitles=not args.no_burn_subtitles,
        )


if __name__ == "__main__":
    main()
