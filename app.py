import threading
import traceback
import asyncio, base64, hmac, concurrent.futures, io, json, math, os, random, re, secrets, subprocess, time, urllib.parse, uuid, wave
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional


from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

BUILD_VERSION = "2026-12-21-v64-from-user-app"
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD") or "admin9999"
KH_TZ = timezone(timedelta(hours=7))

import json

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "storage"))
OUTPUT_DIR = DATA_DIR / "outputs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
Path("/outputs").mkdir(exist_ok=True)  # finished videos and uploads

JOBS_FILE = DATA_DIR / "jobs_db.json"
LICENSES_FILE = DATA_DIR / "licenses_db.json"


def load_store(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_store(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


jobs_db = load_store(JOBS_FILE)
licenses_db = load_store(LICENSES_FILE)

web_app = FastAPI(title="Khmer 2D Studio")


@web_app.get("/")
def home():
    index_path = BASE_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"status": "ok", "version": BUILD_VERSION}

CHARACTER_GROUP_GUIDES = {
    "auto_story": "Cast 2 to 3 distinct story characters with varied outfits, hats, and props matching the exact scene.",
    "khmer_family": "Cast Cambodian family members: elder grandpa with glasses, elder grandma with hair bun & krama, adult father & mother.",
    "khmer_village": "Cast countryside villagers with straw hats ('hat'), krama scarves, and fruit baskets ('basket').",
    "modern_youth": "Cast office workers and youth in crisp shirts with neckties ('tie'), bags ('bag'), phones ('phone'), and books ('book').",
    "school_kids": "Cast a teacher and school kids in white shirts and navy blue trousers/skirts carrying books ('book').",
    "hospital_heroes": "Cast doctors and medical staff with stethoscopes ('stethoscope') and light blue/white uniforms.",
    "royal_legend": "Cast royal and folklore figures wearing golden crowns ('crown') and rich traditional colors.",
    "sci_fi_adventure": "Cast explorers and space adventurers wearing helmets ('helmet') and bold adventure suits.",
    "monk_heritage": "Cast monks in saffron robes ('#F97316') and temple visitors in a peaceful pagoda setting.",
    "martial_action": "Cast energetic action and sports characters with dynamic poses and bold outfits.",
}


class VideoRequest(BaseModel):
    topic: str
    language: str = "km"
    duration_minutes: int = 1
    voice: str = "auto"
    voice_mode_type: str = "normal"
    elevenlabs_api_key: Optional[str] = None
    clone_voice_id: Optional[str] = None
    character_style: str = "Bold-outlined 2D cartoon characters with thick limbs"
    character_preset: str = "auto_story"
    art_style: str = "modern_2d"  # modern_2d | modern_3d | chibi_cute | comic_bold
    enable_subtitle: bool = True
    enable_dual_subtitle: bool = True  # បើក Subtitle ២ ភាសា (ខ្មែរ + អង់គ្លេស)
    subtitle_style: str = "karaoke_gold"
    enable_talking_host: bool = True
    enable_bg_photo: bool = False
    bg_mode: str = "vector_2d"
    output_mode: str = "cartoon"
    motion_plan: str = "svg_motion"
    aspect_ratio: str = "16:9"
    resolution: str = "720p"
    logo_base64: Optional[str] = None
    logo_position: str = "top-right"
    logo_size: str = "medium"
    gemini_api_key: Optional[str] = None
    claude_api_key: Optional[str] = None
    fal_api_key: Optional[str] = None
    access_code: Optional[str] = None
    # Original Khmer 2D MV Story Studio fields
    mv_song_preset: str = "khmer_acoustic_sad"
    mv_audio_id: Optional[str] = None
    mv_lyrics: Optional[str] = None
    mv_theme: str = "auto"
    mv_fx: str = "auto"
    mv_cast_style: str = "village_original"
    mv_audio_mode: str = "auto"  # auto | upload_song | poem_voice_bgm | instrumental
    music_api_key: Optional[str] = None
    music_api_url: Optional[str] = None


class AdminAuthRequest(BaseModel):
    admin_password: str


class CreateLicenseRequest(BaseModel):
    admin_password: str
    customer_name: str
    days: int = 30
    max_per_day: int = 5
    custom_code: Optional[str] = None


class LicenseActionRequest(BaseModel):
    admin_password: str
    code: str
    days: int = 30


def _resolve_dimensions(aspect_ratio: str, resolution: str) -> tuple[int, int]:
    ar = (aspect_ratio or "16:9").strip()
    res = (resolution or "720p").strip().lower()
    if ar == "4:5":
        if res in ("4k", "2160p", "uhd"):
            return (1728, 2160)
        if res in ("1080p", "fhd", "fullhd"):
            return (1080, 1350)
        return (864, 1080)
    is_v = ar == "9:16"
    l, s = (3840, 2160) if res in ("4k", "2160p", "uhd") else ((1920, 1080) if res in ("1080p", "fhd", "fullhd") else (1280, 720))
    return (s, l) if is_v else (l, s)


def get_kh_today() -> str:
    return datetime.now(KH_TZ).strftime("%Y-%m-%d")


def get_audio_duration(audio_path: str) -> float:
    return float(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", audio_path],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )


def extract_audio_envelope(audio_path: str, total_frames: int, fps: int = 24) -> list[float]:
    import numpy as np
    try:
        sr = 16000
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", audio_path, "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"],
            capture_output=True,
            check=True,
        ).stdout
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if len(samples) == 0:
            return [0.0] * total_frames
        spf = max(1, int(round(sr / fps)))
        env = []
        for f in range(total_frames):
            c = samples[f * spf:(f + 1) * spf]
            if len(c) == 0:
                env.append(0.0)
                continue
            e = min(1.0, (float(np.sqrt(np.mean(c ** 2))) * 5.4 + float(np.max(np.abs(c))) * 1.4) * 0.55)
            env.append(0.0 if e < 0.08 else min(1.0, (e - 0.08) / 0.92))
        return [sum(env[max(0, i - 1):min(len(env), i + 2)]) / len(env[max(0, i - 1):min(len(env), i + 2)]) for i in range(len(env))]
    except Exception:
        return [0.45 if (f % 5 < 2) else 0.0 for f in range(total_frames)]


def format_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    return f"{int(sec // 3600)}:{int((sec % 3600) // 60):02d}:{sec % 60:05.2f}"


_KHMER_CLUSTER_RE = re.compile(
    r"[\u1780-\u17B5](?:\u17D2[\u1780-\u17B5])*[\u17B6-\u17D1\u17D3\u17DD]*|.",
    flags=re.DOTALL,
)


def _khmer_clusters(text: str) -> list[str]:
    return _KHMER_CLUSTER_RE.findall(text or "")


def _split_khmer_chunks(text: str, max_chars: int = 20) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip()
    if not clean:
        return []
    # Split by spaces or zero-width spaces first so natural word boundaries are preserved
    raw_tokens = [t for t in re.split(r"([ \u200b]+)", clean) if t]
    chunks, cur, cur_len = [], "", 0

    for tok in raw_tokens:
        if tok.isspace() or tok == "\u200b":
            if cur and not cur.endswith(" "):
                cur += " " if " " in tok else ""
                cur_len += 1 if " " in tok else 0
            continue

        clusters = _khmer_clusters(tok)
        t_len = len(clusters)

        if t_len > max_chars:
            if cur.strip():
                chunks.append(cur.strip())
                cur, cur_len = "", 0
            # Slice strictly on Khmer grapheme cluster boundaries (never break vowels/coeng)
            for i in range(0, t_len, max_chars):
                part = "".join(clusters[i:i + max_chars]).strip()
                if part:
                    chunks.append(part)
        elif not cur.strip():
            cur = tok
            cur_len = t_len
        elif cur_len + t_len <= max_chars:
            cur = (cur + tok) if cur.endswith(" ") else (cur + " " + tok)
            cur_len += t_len + (0 if cur.endswith(" ") else 1)
        else:
            chunks.append(cur.strip())
            cur = tok
            cur_len = t_len

    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def create_karaoke_ass_subtitle(
    text: str,
    duration: float,
    out_path: str,
    word_timings: Optional[list] = None,
    language: str = "km",
    width: int = 1280,
    height: int = 720,
    subtitle_style: str = "karaoke_gold",
    secondary_text: Optional[str] = None,
):
    clean_text = re.sub(r"\s+", " ", re.sub(r"\[LAUGH\]", "", text or "", flags=re.IGNORECASE).replace("\n", " ")).strip()
    if not clean_text:
        clean_text = " "
    clean_sec = re.sub(r"\s+", " ", re.sub(r"\[LAUGH\]", "", secondary_text or "", flags=re.IGNORECASE).replace("\n", " ")).strip()

    is_v, scale_f = height > width, max(width, height) / 1280.0
    font_name = "Noto Sans" if language == "en" else "Noto Sans Khmer"
    sec_font_name = "Noto Sans Khmer" if language == "en" else "Noto Sans"
    style_id = (subtitle_style or "karaoke_gold").strip().lower()

    # Editorial social-story caption sizing & clean bottom safe zone
    base_sz = ((36 if language == "en" else 31) if is_v else (42 if language == "en" else 37)) * scale_f
    if style_id == "comic_pop":
        base_sz *= 1.12
    elif style_id == "cinema_box":
        base_sz *= 0.96
    font_size = max(24, int(round(base_sz)))
    sec_font_size = max(18, int(round(font_size * 0.72)))

    base_margin_v = int(round((165 if is_v else 36) * scale_f))
    if clean_sec:
        sec_margin_v = base_margin_v
        main_margin_v = base_margin_v + int(round(sec_font_size * 1.48)) + int(round(12 * scale_f))
    else:
        sec_margin_v = base_margin_v
        main_margin_v = int(round((185 if is_v else 48) * scale_f))

    if style_id == "doc_gold_box":
        prim_c = "&H00FFFFFF"
        hi_c = "&H0015CCFA"
        out_c = "&HD918110E"
        back_c = "&HD918110E"
        b_style = 3
        ow = max(7, int(round(10.0 * scale_f)))
        sw = max(2, int(round(3.0 * scale_f)))
    elif style_id == "cinema_box":
        prim_c = "&H00FFFFFF"
        hi_c = "&H0000FFFF"
        out_c = "&HD81E120A"
        back_c = "&HD81E120A"
        b_style = 3
        ow = max(6, int(round(8.0 * scale_f)))
        sw = max(2, int(round(3.0 * scale_f)))
    elif style_id == "neon_cyan":
        prim_c = "&H00FFFFFF"
        hi_c = "&H00FFFF00"
        out_c = "&H00090D16"
        back_c = "&H96000000"
        b_style = 1
        ow = max(3, int(round(4.2 * scale_f)))
        sw = max(2, int(round(2.5 * scale_f)))
    elif style_id == "comic_pop":
        prim_c = "&H00FFFFFF"
        hi_c = "&H0000E5FF"
        out_c = "&H00090D16"
        back_c = "&HA0000000"
        b_style = 1
        ow = max(4, int(round(5.5 * scale_f)))
        sw = max(2, int(round(3.0 * scale_f)))
    else:
        prim_c = "&H00FFFFFF"
        hi_c = "&H0000FFFF"
        out_c = "&H00090D16"
        back_c = "&H96000000"
        b_style = 1
        ow = max(3, int(round(4.0 * scale_f)))
        sw = max(2, int(round(2.4 * scale_f)))

    sec_ow = max(2, int(round(2.8 * scale_f)))
    sec_sw = max(1, int(round(1.8 * scale_f)))

    margin_lr = max(28, int(round((36 if is_v else 52) * scale_f)))
    header = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\nWrapStyle: 0\n\n"
        f"[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: KhmerSub,{font_name},{font_size},{prim_c},{hi_c},{out_c},{back_c},1,0,0,0,100,100,0,0,{b_style},{ow},{sw},2,{margin_lr},{margin_lr},{main_margin_v},1\n"
        f"Style: SecondarySub,{sec_font_name},{sec_font_size},&H00E2E8F0,&H0000FFFF,&H00090D16,&H96000000,1,0,0,0,100,100,0,0,1,{sec_ow},{sec_sw},2,{margin_lr},{margin_lr},{sec_margin_v},1\n\n"
        f"[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    hi_open = f"{{\\c{hi_c}\\fscx105\\fscy105\\bord{ow}}}"
    hi_close = f"{{\\c{prim_c}\\fscx100\\fscy100\\bord{ow}}}"
    lines = []
    max_main_c = (24 if language == "en" else 18) if is_v else (42 if language == "en" else 28)
    chunks = _split_khmer_chunks(clean_text, max_chars=max_main_c) or [clean_text]
    total_len = sum(max(1, len(_khmer_clusters(c))) for c in chunks)
    speak_dur = max(0.5, duration - 0.08)
    cur_t = 0.0
    for idx, chunk in enumerate(chunks):
        end_t = duration if idx == len(chunks) - 1 else cur_t + speak_dur * (max(1, len(_khmer_clusters(chunk))) / total_len)
        words = [w for w in chunk.split(" ") if w]
        if len(words) > 1:
            w_dur = (end_t - cur_t) / len(words)
            for wi in range(len(words)):
                ws = cur_t + wi * w_dur
                we = end_t if wi == len(words) - 1 else cur_t + (wi + 1) * w_dur
                safe_parts = []
                for j, w in enumerate(words):
                    cw = w.replace("{", "").replace("}", "")
                    if j == wi:
                        safe_parts.append(hi_open + cw + hi_close)
                    else:
                        safe_parts.append(cw)
                lines.append(f"Dialogue: 0,{format_ass_time(ws)},{format_ass_time(we)},KhmerSub,,0,0,0,,{' '.join(safe_parts)}")
        else:
            cw = chunk.replace("{", "").replace("}", "")
            lines.append(f"Dialogue: 0,{format_ass_time(cur_t)},{format_ass_time(end_t)},KhmerSub,,0,0,0,,{hi_open}{cw}{hi_close}")
        cur_t = end_t

    # Secondary language subtitle track (Dual Subtitle)
    if clean_sec:
        sec_lang = "km" if language == "en" else "en"
        sec_max_c = (22 if sec_lang == "km" else 30) if is_v else (32 if sec_lang == "km" else 48)
        sec_chunks = _split_khmer_chunks(clean_sec, max_chars=sec_max_c) or [clean_sec]
        sec_total_len = sum(max(1, len(_khmer_clusters(c))) for c in sec_chunks)
        sec_t = 0.0
        for idx, sc in enumerate(sec_chunks):
            sec_end = duration if idx == len(sec_chunks) - 1 else sec_t + speak_dur * (max(1, len(_khmer_clusters(sc))) / sec_total_len)
            safe_sc = sc.replace("{", "").replace("}", "")
            lines.append(f"Dialogue: 0,{format_ass_time(sec_t)},{format_ass_time(sec_end)},SecondarySub,,0,0,0,,{safe_sc}")
            sec_t = sec_end

    Path(out_path).write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


def prepare_logo(logo_base64: Optional[str], logo_size: str, out_path: str, scale_f: float = 1.0) -> Optional[str]:
    if not logo_base64:
        return None
    from PIL import Image
    img = Image.open(io.BytesIO(base64.b64decode(logo_base64.split(",", 1)[1] if "," in logo_base64 else logo_base64))).convert("RGBA")
    m = max(60, int(round({"small": 100, "medium": 155, "large": 220}.get(logo_size, 155) * scale_f)))
    img.thumbnail((m, m), Image.Resampling.LANCZOS)
    img.save(out_path, "PNG")
    return out_path


def _resolve_voice_and_prosody(language: str, voice_mode: str, age_group: str, gender: str, voice_mode_type: str = "normal", output_mode: str = "cartoon") -> tuple[str, str, str, Optional[str]]:
    mt = (voice_mode_type or "normal").strip().lower()
    om = (output_mode or "cartoon").strip().lower()
    age = (age_group or "adult").strip().lower()
    g = "female" if (gender or "male").strip().lower() == "female" else "male"
    if language == "en":
        voice = ("en-US-AvaNeural" if g == "female" else "en-US-AndrewNeural") if voice_mode == "auto" else (voice_mode if voice_mode.startswith("en-") else "en-US-AndrewNeural")
    else:
        voice = ("km-KH-SreymomNeural" if g == "female" else "km-KH-PisethNeural") if voice_mode == "auto" else voice_mode
        if voice_mode != "auto":
            g = "female" if voice_mode == "km-KH-SreymomNeural" else "male"

    if om in ("history_doc", "map_explainer"):
        doc_rate = "+1%" if language == "en" else "+3%"
        doc_pitch = "-2Hz" if g == "male" else "+0Hz"
        doc_eq = "bass=g=2.5:f=120:w=0.6,treble=g=1.2:f=3200:w=0.5,acompressor=threshold=-18dB:ratio=2.4:attack=12:release=180"
        return voice, doc_rate, doc_pitch, doc_eq

    rate = "+8%" if language == "en" else "+12%"
    pitch = "+0Hz"
    if age == "kid":
        pitch = "+10Hz" if language == "km" else "+8Hz"
        rate = "+10%" if language == "en" else "+14%"
    elif age == "elder":
        pitch = "-7Hz" if g == "male" else "-4Hz"
        rate = "+2%" if language == "en" else "+4%"

    if mt == "normal":
        return voice, rate, pitch, None
    return voice, "-2%", ("-3Hz" if g == "male" else "+1Hz"), "bass=g=3:f=125:w=0.6,treble=g=1.5:f=3200:w=0.5,acompressor=threshold=-18dB:ratio=2.8:attack=10:release=160"


def _polish_speech_audio(raw_mp3: str, out_mp3: str, af_filter: str):
    subprocess.run(["ffmpeg", "-y", "-i", raw_mp3, "-af", af_filter, "-c:a", "libmp3lame", "-b:a", "128k", out_mp3], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _generate_fallback_tts_wav(text: str, out_mp3_path: str):
    import numpy as np
    sr = 22050
    words = [w for w in re.split(r"\s+", (text or "").strip()) if w]
    syllables = max(6, min(42, len(words) * 2))
    dur = max(2.2, min(8.0, syllables * 0.24))
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    sig = np.zeros_like(t)
    step = dur / float(syllables)
    for i in range(syllables):
        t0 = i * step
        t1 = t0 + step * 0.72
        mask = (t >= t0) & (t < t1)
        lt = t[mask] - t0
        if len(lt) == 0:
            continue
        env = np.sin(np.pi * np.clip(lt / max(0.02, step * 0.72), 0.0, 1.0)) ** 1.2
        f0 = 175.0 + ((i * 19) % 45)
        tone = 0.55 * np.sin(2 * np.pi * f0 * lt) + 0.25 * np.sin(2 * np.pi * (f0 * 2.0) * lt)
        sig[mask] += env * tone * 0.16
    wav_tmp = out_mp3_path + ".fb.wav"
    with wave.open(wav_tmp, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(sig * 32767.0, -32768, 32767).astype(np.int16).tobytes())
    subprocess.run(["ffmpeg", "-y", "-i", wav_tmp, "-c:a", "libmp3lame", "-b:a", "128k", out_mp3_path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists(wav_tmp):
        os.remove(wav_tmp)


async def generate_khmer_tts(text: str, voice: str, out_path: str, rate: str = "+12%", pitch: str = "+0Hz", af_filter: Optional[str] = None) -> tuple[bool, list]:
    import edge_tts
    has_laugh = bool(re.search(r"\[LAUGH\]", text or "", flags=re.IGNORECASE))
    cleaned = re.sub(r"\s+", " ", re.sub(r"\[LAUGH\]", "", text or "", flags=re.IGNORECASE)).strip()
    if not cleaned:
        return False, []
    raw_path = out_path + ".raw.mp3" if af_filter else out_path
    fb = "km-KH-SreymomNeural" if voice == "km-KH-PisethNeural" else ("km-KH-PisethNeural" if voice == "km-KH-SreymomNeural" else voice)
    word_timings, tts_ok = [], False
    candidates = [(voice, rate, pitch), (fb, "+0%", "+0Hz"), ("en-US-AndrewNeural", "+0%", "+0Hz"), ("en-US-AvaNeural", "+0%", "+0Hz")]
    for idx_v, (v_name, r_val, p_val) in enumerate(candidates):
        word_timings = []
        try:
            comm = edge_tts.Communicate(cleaned, v_name, rate=r_val, pitch=p_val)
            with open(raw_path, "wb") as f:
                async for ch in comm.stream():
                    if ch["type"] == "audio":
                        f.write(ch["data"])
                    elif ch["type"] == "WordBoundary":
                        s = ch["offset"] / 10_000_000.0
                        word_timings.append({"start": s, "end": s + max(0.08, ch["duration"] / 10_000_000.0), "text": ch["text"]})
            if os.path.exists(raw_path) and os.path.getsize(raw_path) > 500:
                tts_ok = True
                break
        except Exception as e:
            print(f"[Edge TTS {v_name}] {e}")
            await asyncio.sleep(1.0 * (idx_v + 1))

    if not tts_ok:
        await asyncio.to_thread(_generate_fallback_tts_wav, cleaned, raw_path)

    if af_filter and os.path.exists(raw_path):
        await asyncio.to_thread(_polish_speech_audio, raw_path, out_path, af_filter)
        os.remove(raw_path)
    elif raw_path != out_path and os.path.exists(raw_path):
        os.replace(raw_path, out_path)
    return has_laugh, word_timings


def _extract_json_array(raw_text: str) -> Optional[list]:
    if not raw_text:
        return None
    txt = raw_text.strip()
    if "```" in txt:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt)
        if m:
            txt = m.group(1).strip()
    try:
        parsed = json.loads(txt, strict=False)
        if isinstance(parsed, list) and len(parsed) > 0:
            return parsed
        if isinstance(parsed, dict):
            for v in parsed.values():
                if isinstance(v, list) and len(v) > 0:
                    return v
    except Exception:
        pass
    start_i = txt.find("[")
    end_i = txt.rfind("]")
    if start_i != -1 and end_i != -1 and end_i > start_i:
        try:
            parsed = json.loads(txt[start_i:end_i + 1], strict=False)
            if isinstance(parsed, list) and len(parsed) > 0:
                return parsed
        except Exception:
            pass
    return None


def _call_claude_storyboard(claude_api_key: str, prompt: str) -> Optional[list]:
    import httpx
    models = ["claude-3-7-sonnet-20250219", "claude-3-5-sonnet-latest", "claude-3-5-haiku-latest"]
    headers = {"x-api-key": claude_api_key.strip(), "anthropic-version": "2023-06-01", "content-type": "application/json"}
    for m in models:
        try:
            with httpx.Client(timeout=110) as http:
                res = http.post("https://api.anthropic.com/v1/messages", headers=headers, json={"model": m, "max_tokens": 8192, "messages": [{"role": "user", "content": prompt}]})
                if res.status_code != 200:
                    continue
                data = res.json()
                raw = "".join([blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text"]).strip()
                parsed = _extract_json_array(raw)
                if parsed:
                    return parsed
        except Exception as e:
            print(f"[Claude API {m}] {e}")
    return None


def _discover_available_gemini_models(client) -> list[str]:
    discovered = []
    try:
        for m in client.models.list():
            m_id = getattr(m, "name", "") or ""
            if m_id.startswith("models/"):
                m_id = m_id.split("/", 1)[1]
            if not m_id or "gemini" not in m_id.lower():
                continue
            if any(skip in m_id.lower() for skip in ("embedding", "imagen", "veo", "tts", "audio", "live", "aqa", "robotics", "computer")):
                continue
            methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if not methods or "generateContent" in methods:
                discovered.append(m_id)
    except Exception as e:
        print(f"[Gemini Model Discovery] {e}")
    discovered.sort(key=lambda x: (0 if "flash" in x else (1 if "pro" in x else 2), x), reverse=False)
    return discovered


_KHMER_DIGITS = str.maketrans("0123456789", "០១២៣៤៥៦៧៨៩")


def _to_kh_num(n: int) -> str:
    return str(n).translate(_KHMER_DIGITS)


_KHMER_TEXT_RE = re.compile(r"[\u1780-\u17ff]")
_ARABIC_DIGITS_MAP = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")


def _has_khmer(text: str) -> bool:
    return bool(_KHMER_TEXT_RE.search(text or ""))


def _kh_to_ar_num(text: str) -> str:
    return (text or "").translate(_ARABIC_DIGITS_MAP)


def _english_place_from_scene(scene: Optional[dict], topic: str, default_label: str = "Historical Site") -> str:
    sc = scene or {}
    # 1. Explicit English overlay fields from the storyboard JSON
    for key in ("doc_main_title", "location_label", "topic_en"):
        val = str(sc.get(key) or "").strip()
        if val and not _has_khmer(val):
            return val[:38]
    # 2. Cleaned English wiki_query (strip generic trailing words)
    wq = str(sc.get("wiki_query") or "").strip()
    if wq and not _has_khmer(wq):
        cleaned = re.sub(r"\s+\b(Cambodia|temple|lake|waterfall|photo|photography|aerial|view)\b$", "", wq, flags=re.IGNORECASE).strip()
        if cleaned:
            return cleaned[:38]
        return wq[:38]
    # 3. Known Cambodian landmark alias table -> exact English title
    try:
        en_titles, queries, _, _, _ = _build_landmark_search_spec(topic, wq)
        if en_titles:
            return en_titles[0].replace("_", " ").replace(",", "").strip()[:38]
        if queries:
            return queries[0].strip()[:38]
    except Exception:
        pass
    # 4. Raw topic if already in Latin/English
    t_clean = re.sub(r"^(?:history\s+of|story\s+of)\s*", "", (topic or "").strip(), flags=re.IGNORECASE).strip()
    if t_clean and not _has_khmer(t_clean):
        return t_clean[:38]
    return default_label


def _clean_en_year_badge(val: str) -> str:
    s = _kh_to_ar_num((val or "").strip())
    if not s:
        return "Present"
    s = s.replace("៖", ":").replace("។", ".").replace("–", "–")
    if not _has_khmer(s):
        return s
    s = s.replace("បច្ចុប្បន្ន", "Present").replace("សតវត្សទី", "Century ").replace("ស.វ.ទី", "Century ")
    s = s.replace("ឆ្នាំ", "").replace("ដល់", "–").replace("ប្រហែល", "c. ").replace("ដើម", "Early ").replace("ចុង", "Late ")
    s = re.sub(r"\s+", " ", s).strip()
    if s and not _has_khmer(s):
        return s
    nums = re.findall(r"\d{3,4}", s)
    if len(nums) >= 2:
        return f"{nums[0]} – {nums[1]}"
    if len(nums) == 1:
        return nums[0]
    return "Present"


def _clean_en_overlay(val: str, fallback: str) -> str:
    s = _kh_to_ar_num((val or "").strip())
    s = s.replace("៖", ":").replace("។", ".").replace("៕", ".").replace("«", '"').replace("»", '"')
    s = re.sub(r"\s+:", ":", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s or _has_khmer(s):
        return fallback
    return s


def _build_smart_local_scenes(topic: str, start_num: int, batch_count: int, total_cnt: int, language: str = "km", output_mode: str = "cartoon") -> list:
    clean_t = re.sub(r"\s+", " ", (topic or "").strip()) or ("ដំណើររឿងជីវិត" if language != "en" else "Everyday Story")
    short_t = clean_t[:60]

    poses = ["wave", "point", "cover_mouth", "crossed_arms", "shocked_hands", "stand", "hands_up", "sit"]
    emotions = ["excited", "happy", "shocked", "thinking", "angry", "sad", "calm"]
    nar_key = "narration" if language == "en" else "narration_km"

    is_history = (output_mode == "history_doc") or any(k in clean_t.lower() for k in ("ប្រវត្តិ", "ខេត្ត", "ស្រុក", "ប្រាសាទ", "ភ្នំ", "បុរាណ", "history", "province", "temple", "ancient", "heritage"))

    if is_history:
        km_beats = [
            "សូមស្វាគមន៍មកកាន់ដំណើរស្វែងយល់អំពី «{t}» ដែលជាទឹកដីសម្បូរទៅដោយប្រវត្តិសាស្ត្រ និងវប្បធម៌ដ៏យូរលង់របស់ខ្មែរ។",
            "តាមរយៈភស្តុតាងប្រវត្តិសាស្ត្រ តំបន់ «{t}» មានការតាំងទីលំនៅរបស់ប្រជាជនតាំងពីសម័យបុរាណកាលមកម្ល៉េះ។",
            "ភូមិសាស្ត្រនៅទីនេះមានលក្ខណៈអំណោយផលខ្លាំង ដោយមានទឹកដីមានជីជាតិ ភ្នំ និងប្រភពទឹកធម្មជាតិសម្រាប់ការរស់នៅ។",
            "នៅសម័យអង្គរ បុព្វបុរសខ្មែរបានបន្សល់ទុកនូវសំណង់ប្រាសាទបុរាណ និងសិលាចារឹកដ៏មានតម្លៃនៅក្នុងតំបន់នេះ។",
            "ប្រាង្គប្រាសាទ និងទីទួលបុរាណទាំងនោះ បង្ហាញពីទេពកោសល្យស្ថាបត្យកម្មដ៏ល្អឯក និងជំនឿសាសនារបស់ដូនតាយើង។",
            "ក្រៅពីប្រវត្តិសាស្ត្រ អ្នកស្រុកនៅ «{t}» ក៏មានរឿងនិទានប្រជាប្រិយ និងដំណាលតៗគ្នាគួរឱ្យចាប់អារម្មណ៍ផងដែរ។",
            "ឈ្មោះទីតាំង និងភូមិស្រុកនីមួយៗ សុទ្ធតែផ្សារភ្ជាប់ជាមួយប្រវត្តិដើមកំណើត និងវីរភាពរបស់អ្នកស្រុកជំនាន់មុន។",
            "ឆ្លងកាត់សម័យកាលជាច្រើន ទឹកដីនេះបានឆ្លងកាត់ការផ្លាស់ប្ដូរ និងការអភិវឌ្ឍឥតឈប់ឈរពីមួយជំនាន់ទៅមួយជំនាន់។",
            "ប្រជាពលរដ្ឋក្នុងតំបន់ប្រកបរបរកសិកម្ម ធ្វើស្រែចម្ការ និងថែរក្សាប្រពៃណីទំនៀមទម្លាប់ខ្មែរបានយ៉ាងខ្ជាប់ខ្ជួន។",
            "រដូវបុណ្យទានម្ដងៗ វត្តអារាម និងរមណីយដ្ឋានប្រវត្តិសាស្ត្រនៅទីនេះ តែងមានភាពអ៊ូអរ និងសប្បាយរីករាយ។",
            "បច្ចុប្បន្ន «{t}» បានក្លាយជាគោលដៅទេសចរណ៍វប្បធម៌ និងធម្មជាតិដ៏ទាក់ទាញសម្រាប់ភ្ញៀវជាតិ និងអន្តរជាតិ។",
            "ការសិក្សាស្វែងយល់ពីប្រវត្តិសាស្ត្រមូលដ្ឋាន ជួយឱ្យកូនខ្មែរជំនាន់ក្រោយស្គាល់ច្បាស់ពីឫសគល់ និងមោទនភាពជាតិ។",
            "ប្រសិនបើបងប្អូនមានឱកាសធ្វើដំណើរកម្សាន្ត កុំភ្លេចទៅទស្សនា និងស្វែងយល់ដោយផ្ទាល់នៅ «{t}» ណា!",
            "សូមអរគុណសម្រាប់ការតាមដានទស្សនា កុំភ្លេចចុច Like និង Share ដើម្បីចែករំលែកចំណេះដឹងប្រវត្តិសាស្ត្រខ្មែរទាំងអស់គ្នា!",
        ]
        en_beats = [
            "Welcome to our journey exploring '{t}', a land rich in ancient Cambodian history and cultural heritage.",
            "Historical records show that '{t}' has been home to thriving communities since ancient times.",
            "The geography here is naturally blessed with fertile soil, scenic hills, and vital water resources.",
            "During the Angkorian era, Khmer ancestors built enduring stone temples and left valuable inscriptions here.",
            "These ancient sanctuaries reflect remarkable architectural mastery and deep spiritual traditions.",
            "Beyond recorded history, local elders in '{t}' pass down fascinating folktales and oral legends.",
            "Every village and landmark carries a meaningful story tied to its origins and past generations.",
            "Across centuries, this region has endured challenges while steadily growing and transforming.",
            "Local residents sustain agriculture, traditional crafts, and timeless Khmer customs with pride.",
            "During traditional festivals, pagodas and historic sites come alive with community celebrations.",
            "Today, '{t}' stands out as an inspiring cultural and natural destination for visitors.",
            "Learning local history helps younger generations appreciate their roots and national identity.",
            "If you ever plan a trip, be sure to visit '{t}' and experience its heritage firsthand.",
            "Thank you for watching! Like and share to spread awareness of Cambodia's rich history.",
        ]
    else:
        km_beats = [
            "សួស្តីបងប្អូនទាំងអស់គ្នា! ថ្ងៃនេះយើងមកតាមដានរឿងរ៉ាវដ៏គួរឱ្យចាប់អារម្មណ៍អំពី «{t}»។",
            "នៅគ្រាដំបូង គ្រប់យ៉ាងហាក់ដូចជាធម្មតា ប៉ុន្តែមានរឿងមួយបានចាប់ផ្ដើមទាក់ទាញចំណាប់អារម្មណ៍គ្រប់គ្នា។",
            "តួអង្គរបស់យើងបានសង្កេតឃើញភាពខុសប្លែកគ្នា ហើយចាប់ផ្ដើមជជែកពិភាក្សាគ្នាអំពីអ្វីដែលកំពុងកើតឡើង។",
            "ភ្លាមៗនោះ ការសម្រេចចិត្តមួយបានធ្វើឱ្យស្ថានភាពទាំងមូលផ្លាស់ប្ដូរទិសដៅដោយមិននឹកស្មានដល់។",
            "ម្នាក់ៗមានគំនិត និងយោបល់ផ្សេងៗគ្នា ដែលធ្វើឱ្យការសន្ទនាកាន់តែតឹងតែង និងគួរឱ្យចង់តាមដាន។",
            "នៅពេលជួបឧបសគ្គជាក់ស្ដែង ពួកគេត្រូវរួមគ្នាគិតរកវិធីដោះស្រាយដែលឆ្លាតវៃ និងមានប្រសិទ្ធភាព។",
            "ការសាកល្បងលើកទីមួយមិនទាន់ទទួលបានជោគជ័យភ្លាមៗទេ ប៉ុន្តែវាបានផ្ដល់មេរៀនដ៏សំខាន់។",
            "បន្ទាប់ពីពិចារណាឡើងវិញ តួអង្គបានរកឃើញគន្លឹះថ្មីមួយដែលគ្មាននរណាម្នាក់ធ្លាប់គិតដល់ពីមុន។",
            "គ្រប់គ្នាចាប់ផ្ដើមសហការគ្នាដោយភាពជឿជាក់ ដើម្បីប្រែក្លាយគំនិតនោះឱ្យទៅជាការពិត។",
            "លទ្ធផលដែលទទួលបានពិតជាធ្វើឱ្យគ្រប់គ្នាភ្ញាក់ផ្អើល និងរំភើបរីករាយយ៉ាងខ្លាំង។",
            "តាមរយៈដំណើររឿង «{t}» នេះ យើងអាចមើលឃើញយ៉ាងច្បាស់ពីតម្លៃនៃការតស៊ូ និងការយោគយល់គ្នា។",
            "ជារឿយៗ បញ្ហាធំៗតែងមានដំណោះស្រាយ ប្រសិនបើយើងហ៊ានប្រឈមមុខ និងគិតដោយវិជ្ជមាន។",
            "តើបងប្អូនយល់យ៉ាងណាដែរចំពោះរឿងរ៉ាវនេះ? កុំភ្លេចបញ្ចេញមតិយោបល់នៅខាងក្រោមផងណា!",
            "អរគុណបងប្អូនដែលបានទស្សនាពីដើមដល់ចប់ សូមជួយចុច Like និង Share ដើម្បីទទួលបានវីដេអូថ្មីៗបន្តទៀត!",
        ]
        en_beats = [
            "Hello everyone! Today we are exploring an engaging story all about '{t}'.",
            "At first everything seemed ordinary, until an unexpected moment caught everyone's attention.",
            "Our characters noticed something unusual and immediately began discussing what was happening.",
            "Suddenly, a bold decision shifted the entire direction of events in a surprising way.",
            "Everyone shared different viewpoints, making the conversation livelier and full of curiosity.",
            "Faced with a real challenge, they had to think carefully to find a practical solution.",
            "The first attempt did not succeed right away, yet it revealed a crucial lesson.",
            "After rethinking their approach, they discovered a fresh idea nobody had considered before.",
            "Working together with renewed confidence, they put their new plan into action.",
            "The outcome surprised everyone and brought genuine excitement to the whole group.",
            "Through '{t}', we clearly see the value of patience, teamwork, and creative thinking.",
            "Even tough obstacles become manageable when we stay calm and look from a new angle.",
            "What do you think about this story? Share your thoughts in the comments below!",
            "Thank you for watching until the end—please like and share for more stories!",
        ]

    backdrops = [
        ("#BAE6FD", "#4ADE80", "#FDE047", "temple"),
        ("#FEF3C7", "#86EFAC", "#FDBA74", "village"),
        ("#E0E7FF", "#CBD5E1", "#FDE047", "city"),
        ("#FCE7F3", "#FDE68A", "#93C5FD", "market"),
        ("#CCFBF1", "#A7F3D0", "#FBCFE8", "nature"),
        ("#FEF9C3", "#86EFAC", "#F97316", "village"),
        ("#E0F2FE", "#4ADE80", "#FACC15", "city"),
    ]

    def _svg(kind: str, sky: str, ground: str, sun: str) -> str:
        base = f"<rect x='0' y='0' width='1280' height='720' fill='{sky}'/><circle cx='1060' cy='130' r='52' fill='{sun}' stroke='#1E293B' stroke-width='4'/>"
        if kind == "temple":
            mid = "<polygon points='160,490 250,270 340,490' fill='#D97706' stroke='#1E293B' stroke-width='4'/><polygon points='250,490 360,210 470,490' fill='#F59E0B' stroke='#1E293B' stroke-width='4'/>"
        elif kind == "city":
            mid = "<rect x='130' y='230' width='140' height='260' rx='8' fill='#94A3B8' stroke='#1E293B' stroke-width='4'/><rect x='295' y='180' width='160' height='310' rx='8' fill='#64748B' stroke='#1E293B' stroke-width='4'/>"
        elif kind == "market":
            mid = "<rect x='140' y='310' width='220' height='180' rx='8' fill='#FFFBEB' stroke='#1E293B' stroke-width='4'/><rect x='125' y='275' width='250' height='40' rx='8' fill='#EF4444' stroke='#1E293B' stroke-width='4'/>"
        elif kind == "nature":
            mid = "<polygon points='110,490 290,250 470,490' fill='#15803D' stroke='#1E293B' stroke-width='4'/><polygon points='780,490 980,230 1180,490' fill='#166534' stroke='#1E293B' stroke-width='4'/>"
        else:
            mid = "<rect x='150' y='290' width='200' height='200' rx='10' fill='#FFFFFF' stroke='#1E293B' stroke-width='4'/><polygon points='135,290 250,200 365,290' fill='#EF4444' stroke='#1E293B' stroke-width='4'/>"
        fg = f"<rect x='0' y='490' width='1280' height='230' fill='{ground}' stroke='#1E293B' stroke-width='4'/>"
        return base + mid + fg

    out = []
    for k in range(batch_count):
        n = start_num + k
        km_line = km_beats[(n - 1) % len(km_beats)].format(t=short_t)
        en_line = en_beats[(n - 1) % len(en_beats)].format(t=short_t)
        sky, ground, sun, kind = backdrops[(n - 1) % len(backdrops)]
        is_fem = (n % 2 == 0)
        shirt = ["#0284C7", "#16A34A", "#7C3AED", "#D97706"][(n - 1) % 4]
        doc_ch_titles_km = [
            "ទីតាំងភូមិសាស្ត្រ និងប្រភពដើម",
            "ប្រវត្តិសាស្ត្រសម័យបុរាណ",
            "សំណង់ប្រាសាទ និងសិលាចារឹក",
            "ស្ថាបត្យកម្ម និងជំនឿសាសនា",
            "រឿងនិទានប្រជាប្រិយ និងដំណាល",
            "ប្រភពឈ្មោះ និងវីរភាពមូលដ្ឋាន",
            "ការវិវត្តន៍ឆ្លងកាត់សម័យកាល",
            "ជីវភាព និងវប្បធម៌ប្រពៃណី",
            "ពិធីបុណ្យ និងទំនៀមទម្លាប់",
            "សក្ដានុពលទេសចរណ៍វប្បធម៌",
            "មោទនភាព និងការអភិរក្ស",
            "សារអប់រំសម្រាប់អ្នកជំនាន់ក្រោយ",
        ]
        doc_ch_titles_en = [
            "Geography & Ancient Origins",
            "Early Historical Foundations",
            "Ancient Temples & Inscriptions",
            "Architecture & Spiritual Beliefs",
            "Local Folktales & Legends",
            "Origins of Names & Heritage",
            "Transformation Across Eras",
            "Community Life & Traditions",
            "Cultural Festivals & Customs",
            "Modern Cultural Tourism",
            "Preservation & National Pride",
            "Legacy for Future Generations",
        ]
        short_place = re.sub(r"^(?:ប្រវត្តិ(?:សាស្ត្រ)?|រឿងរ៉ាវ|history\s+of)\s*", "", short_t, flags=re.IGNORECASE).strip() or short_t
        en_place = _english_place_from_scene({}, clean_t, default_label="Cambodia Heritage") if language == "en" else short_place
        if language == "en" and _has_khmer(short_t):
            en_line = en_beats[(n - 1) % len(en_beats)].format(t=en_place)
        ch_title = doc_ch_titles_en[(n - 1) % len(doc_ch_titles_en)] if language == "en" else doc_ch_titles_km[(n - 1) % len(doc_ch_titles_km)]
        out.append({
            "scene_number": n,
            "location_label": en_place[:32] if language == "en" else short_place[:32],
            "distance_label": "Cambodia" if language == "en" else "ប្រទេសកម្ពុជា",
            "year_badge": "Present" if language == "en" else "បច្ចុប្បន្ន",
            "source_label": "Source: Geographic Archive" if language == "en" else "ប្រភព៖ ឯកសារភូមិសាស្ត្រ",
            "doc_header_tag": f"Historical Documentary | {en_place[:28]}" if language == "en" else f"ឯកសារប្រវត្តិសាស្ត្រ | {short_place[:28]}",
            "doc_kicker": "History & Verified Chronicles" if language == "en" else "ប្រវត្តិ និងរឿងរ៉ាវទាក់ទាញ",
            "doc_main_title": en_place[:36] if language == "en" else short_place[:36],
            "doc_sub_title": "Cultural Heritage & Chronicles" if language == "en" else "វប្បធម៌ និងបេតិកភណ្ឌប្រវត្តិសាស្ត្រ",
            "outro_kicker": "Cultural Heritage & Legacy" if language == "en" else "ប្រវត្តិសាស្ត្រ និងមរតកជាតិ",
            "outro_sub_title": "Kingdom of Cambodia" if language == "en" else "ព្រះរាជាណាចក្រកម្ពុជា",
            "chapter_label": f"Chapter {n}" if language == "en" else f"ជំពូកទី {_to_kh_num(n)}",
            "chapter_title": ch_title,
            "setting_en": f"Scene {n} in {kind} setting for {short_t}",
            "bgm_mood": "calm" if is_history else ("funny" if n % 2 == 1 else "calm"),
            "narration_km": km_line,
            "narration_en": en_line,
            nar_key: en_line if language == "en" else km_line,
            "scene_svg": _svg(kind, sky, ground, sun),
            "characters": [
                {
                    "gender": "female" if is_fem else "male",
                    "age": "adult",
                    "shirt_color": "#EC4899" if is_fem else shirt,
                    "pants_color": "#1E293B",
                    "skirt": is_fem,
                    "neckwear": "none" if is_fem else "krama",
                    "headgear": "none" if is_fem else "beanie",
                    "hand_prop": "basket" if is_fem else "none",
                    "pose": poses[(n - 1) % len(poses)],
                    "emotion": emotions[(n - 1) % len(emotions)],
                    "speaking": True,
                    "x_pos": 430,
                },
                {
                    "gender": "male" if is_fem else "female",
                    "age": "adult",
                    "shirt_color": shirt if is_fem else "#EC4899",
                    "pants_color": "#1E293B",
                    "skirt": not is_fem,
                    "neckwear": "krama" if is_fem else "none",
                    "headgear": "none",
                    "hand_prop": "none",
                    "pose": poses[n % len(poses)],
                    "emotion": emotions[n % len(emotions)],
                    "speaking": False,
                    "x_pos": 780,
                },
            ],
            "image_prompt_en": f"Scene {n} in {kind} setting about {short_t}",
        })
    return out


def _call_gemini_storyboard_batch(client, prompt: str, temperature: float = 0.85) -> list:
    from google.genai import types

    last_err = None
    models_to_try = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-3-flash-preview",
    ]
    tried = set()
    idx = 0
    while idx < len(models_to_try):
        m_name = models_to_try[idx]
        idx += 1
        if m_name in tried:
            continue
        tried.add(m_name)

        for attempt, delay in enumerate([1.5, 4.0]):
            try:
                res = client.models.generate_content(
                    model=m_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=temperature,
                    ),
                )
                raw = (res.text or "").strip()
                parsed = _extract_json_array(raw)
                if parsed and len(parsed) >= 1:
                    return parsed
                last_err = f"Invalid JSON list from {m_name}"
            except Exception as e:
                last_err = e
                es = str(e)
                print(f"[Gemini Storyboard {m_name} attempt={attempt}] {es[:220]}")
                if "API_KEY_INVALID" in es or ("400" in es and "API key" in es):
                    raise ValueError(f"GEMINI_KEY_INVALID: {es[:120]}")
                if "404" in es or "NOT_FOUND" in es:
                    for disc_m in _discover_available_gemini_models(client):
                        if disc_m not in tried and disc_m not in models_to_try:
                            models_to_try.append(disc_m)
                    break
                if "429" in es or "RESOURCE_EXHAUSTED" in es:
                    if attempt == 0:
                        time.sleep(5)
                        continue
                    # Try next model in list (e.g. flash-lite has separate quota!)
                    break
                time.sleep(delay)
    raise ValueError(f"GEMINI_UNAVAILABLE: {last_err}")


def generate_storyboard(gemini_api_key: str, topic: str, duration_minutes: int, language: str = "km", character_preset: str = "auto_story", claude_api_key: Optional[str] = None, status_note_out: Optional[dict] = None, output_mode: str = "cartoon") -> list:
    from google import genai
    total_scenes = max(7, min(65, duration_minutes * 7))
    om = (output_mode or "cartoon").strip().lower()
    cast_guide = CHARACTER_GROUP_GUIDES.get(character_preset, CHARACTER_GROUP_GUIDES["auto_story"])
    lang_inst = (
        "natural, lively conversational ENGLISH storytelling/explainer dialogue (22-32 words per scene, ~8 seconds per scene)"
        if language == "en"
        else "natural, lively conversational KHMER storytelling/explainer dialogue (24-36 Khmer words per scene, ~8 seconds per scene, spoken naturally like a viral Khmer 2D cartoon story/explainer channel, write numbers in Khmer or digits cleanly)"
    )
    nar_key = "narration" if language == "en" else "narration_km"
    ex_km = "បងប្អូនធ្លាប់ឆ្ងល់អត់ថា ពេលមានរឿងនឹកស្មានមិនដល់កើតឡើងភ្លាមៗ តើមនុស្សម្នាក់ៗនឹងដោះស្រាយបែបណា? តោះមកតាមដានទាំងអស់គ្នា!"
    ex_en = "Have you ever noticed how quickly life changes when a big surprise arrives? Let us see what happened right from the start!"
    ex_1 = ex_en if language == "en" else ex_km

    def _build_batch_prompt(batch_count: int, start_num: int, total_cnt: int, prev_lines: list[str], prev_titles: Optional[list[str]] = None) -> str:
        if prev_lines:
            history_bullets = "\n".join([f"  - Scene {i+1}: {line}" for i, line in enumerate(prev_lines)])
            cont_note = (
                f"\nALREADY NARRATED IN PREVIOUS SCENES (DO NOT REPEAT OR PARAPHRASE ANY OF THESE FACTS/LINES):\n"
                f"{history_bullets}\n"
                f"Now continue directly with NEW historical facts, new chapters, new events, and fresh narration for Scenes {start_num} to {start_num + batch_count - 1}."
            )
        else:
            cont_note = ""

        if om == "map_explainer":
            map_lang = (
                "clear, authoritative ENGLISH geographic & historical explainer narration (22-32 words per scene, ~8 seconds per scene, Vox / documentary style)"
                if language == "en"
                else "clear, engaging KHMER geographic & historical explainer narration (24-36 Khmer words per scene, ~8 seconds per scene, PhumiScope documentary style with real geography, distances, years, and facts)"
            )
            ending_map = (
                "\nIn the final 1-2 scenes, summarize the present-day significance of the location and invite viewers to like and share."
                if (start_num + batch_count - 1) >= total_cnt
                else "\nProgress logically: Exact Location & Coordinates -> Distance & Surrounding Geography -> Historical Timeline & Key Years -> Modern Importance."
            )
            if language == "en":
                return f"""You are a Geographic & Historical Documentary Director (Vox / BBC Map Explainer style) creating a satellite-map explainer video in {map_lang} about:
"{topic}"

Generate scenes {start_num} through {start_num + batch_count - 1} out of {total_cnt} total scenes.{cont_note}{ending_map}

STRICT GEOGRAPHIC, FACTUAL & ENGLISH-ONLY RULES:
1. Provide REAL, ACCURATE GPS coordinates (`lat`, `lng`) in Cambodia (or the exact real-world location of "{topic}"). Vary `zoom` across scenes (e.g., 10 for province overview, 12-13 for district/reservoir/town, 14-15 for close-up landmark).
2. NEVER invent fake temples, fake kings, or fake dates. Use verified geographic facts, distances, communes/districts, and real historical years.
3. **ENGLISH-ONLY ON-SCREEN TEXT (CRITICAL):** Write `"location_label"`, `"distance_label"`, `"year_badge"`, `"source_label"`, `"chapter_title"`, `"narration_en"`, and `"narration"` STRICTLY in English (Latin script + Arabic numerals 0-9). NEVER include Khmer script or Khmer numerals in any of those fields — even if the input topic "{topic}" is written in Khmer, translate/romanize the place name naturally into English!
4. `"location_label"`: Short English place pin label shown on the satellite map (e.g. `"Kamping Puoy Lake • Banan"`).
5. `"distance_label"`: Short English distance/geography callout badge (e.g. `"32 km from Battambang"` or `"Battambang Province"`).
6. `"year_badge"`: English/Arabic year or era shown on the Timeline Bar (e.g. `"1976 – 1977"`, `"Year 2010"`, `"Present"`).
7. `"source_label"`: Short English source citation pill at top-right (e.g. `"Source: Geographic Archive"`).
8. `"chapter_title"`: Concise English scene heading (3 to 7 words).
9. `"wiki_query"`: A precise 2-5 word English Wikipedia/Wikimedia Commons search query for REAL photographs of THIS exact location/scene in Cambodia (e.g. `"Governor's Residence Battambang"`, `"Angkor Wat Cambodia"`, `"Kamping Puoy lake"`, `"Sangker River Battambang"`).
10. Include `"narration_en"` and `"narration"` in clear English (and also include `"narration_km"` with an accurate Khmer translation in case the user manually turns on dual subtitles).

Return ONLY a valid JSON array of {batch_count} scene objects:
[
  {{
    "scene_number": {start_num},
    "lat": 13.0957,
    "lng": 103.2022,
    "zoom": 13,
    "location_label": "English Place Name",
    "distance_label": "Cambodia",
    "year_badge": "Present",
    "source_label": "Source: Geographic Archive",
    "chapter_title": "Geographic Location",
    "bgm_mood": "calm",
    "narration_km": "ទីតាំងនេះស្ថិតនៅក្នុងទឹកដីប្រទេសកម្ពុជា...",
    "narration_en": "This landmark is located in northwestern Cambodia...",
    "narration": "This landmark is located in northwestern Cambodia...",
    "wiki_query": "English Place Name Cambodia",
    "image_prompt_en": "Crisp daylight DSLR landscape photograph of this exact location in Cambodia, natural colors, clear blue sky, no hikers, no text"
  }}
]"""
            return f"""You are a Geographic & Historical Documentary Director (PhumiScope / Vox Map Explainer style) creating a satellite-map explainer video in {map_lang} about:
"{topic}"

Generate scenes {start_num} through {start_num + batch_count - 1} out of {total_cnt} total scenes.{cont_note}{ending_map}

STRICT GEOGRAPHIC & FACTUAL ACCURACY RULES:
1. Provide REAL, ACCURATE GPS coordinates (`lat`, `lng`) in Cambodia (or the exact real-world location of "{topic}"). Vary `zoom` across scenes (e.g., 10 for province overview, 12-13 for district/reservoir/town, 14-15 for close-up landmark).
2. NEVER invent fake temples, fake kings, or fake dates. Use verified geographic facts, distances, communes/districts, and real historical years.
3. `"location_label"`: Short Khmer/English place pin label shown on the satellite map (e.g. `"អាងកំពីងពួយ • ស្រុកបាណន់"`).
4. `"distance_label"`: Short distance/geography callout badge (e.g. `"៣២ គ.ម. ពីក្រុងបាត់ដំបង"` or `"ខេត្តបាត់ដំបង"`).
5. `"year_badge"`: Historical year or era shown on the Timeline Bar (e.g. `"១៩៧៦ – ១៩៧៧"`, `"ឆ្នាំ ២០១០"`, `"បច្ចុប្បន្ន"`).
6. `"source_label"`: Short source citation pill at top-right (e.g. `"ប្រភព៖ ឯកសារភូមិសាស្ត្រកម្ពុជា"`).
7. `"chapter_title"`: Concise scene heading (3 to 7 words).
8. `"wiki_query"`: A precise 2-5 word English Wikipedia/Wikimedia Commons search query for REAL photographs of THIS exact location/scene in Cambodia (e.g. `"Governor's Residence Battambang"`, `"Angkor Wat Cambodia"`, `"Kamping Puoy lake"`, `"Sangker River Battambang"`).
9. BILINGUAL SUBTITLE RULE: Include BOTH `"narration_km"` AND `"narration_en"`.

Return ONLY a valid JSON array of {batch_count} scene objects:
[
  {{
    "scene_number": {start_num},
    "lat": 13.0957,
    "lng": 103.2022,
    "zoom": 13,
    "location_label": "{topic[:30]}",
    "distance_label": "ប្រទេសកម្ពុជា",
    "year_badge": "បច្ចុប្បន្ន",
    "source_label": "ប្រភព៖ ឯកសារភូមិសាស្ត្រ",
    "chapter_title": "ទីតាំងភូមិសាស្ត្រ",
    "bgm_mood": "calm",
    "narration_km": "ទីតាំងនេះស្ថិតនៅក្នុងទឹកដីប្រទេសកម្ពុជា...",
    "narration_en": "This location is situated in Cambodia...",
    "{nar_key}": "ទីតាំងនេះស្ថិតនៅក្នុងទឹកដីប្រទេសកម្ពុជា...",
    "wiki_query": "{topic[:35]} Cambodia",
    "image_prompt_en": "Crisp daylight DSLR landscape photograph of {topic[:40]} in Cambodia, natural colors, clear blue sky, no hikers, no text"
  }}
]"""

        if om == "history_doc":
            doc_lang = (
                "authoritative, engaging ENGLISH historical documentary narration (22-32 words per scene, ~8-10 seconds per scene, National Geographic / BBC documentary tone)"
                if language == "en"
                else "authoritative, warm KHMER historical documentary narration (24-34 Khmer words per scene, ~8-10 seconds per scene, rich verified historical facts, eras, geography, engineering, and cultural heritage in natural formal-yet-accessible Khmer)"
            )
            ending_doc = (
                "\nIn the final chapter(s), summarize the verified significance and legacy of the subject and invite viewers to visit, like, and share."
                if (start_num + batch_count - 1) >= total_cnt
                else "\nDo NOT conclude yet—each chapter must advance to a brand-new historical, architectural, engineering, or cultural dimension."
            )
            prev_ch_block = ""
            if prev_titles:
                pt_lines = "\n".join([f"  - Chapter {i+1}: {t}" for i, t in enumerate(prev_titles)])
                prev_ch_block = f"\nALREADY USED CHAPTER TITLES (NEVER REPEAT OR REPHRASE THESE TOPICS):\n{pt_lines}\n"

            if language == "en":
                return f"""You are a master Cambodian Historical Documentary Director & Fact-Checked Researcher writing a BBC / National Geographic grade documentary in {doc_lang} about:
"{topic}"

Generate chapters/scenes {start_num} through {start_num + batch_count - 1} out of {total_cnt} total scenes.{prev_ch_block}{cont_note}{ending_doc}

STRICT HISTORICAL ACCURACY, ENGLISH-ONLY & ANTI-HALLUCINATION RULES:
1. STAY TRUE TO "{topic}" AND ITS REAL CATEGORY:
   - If "{topic}" is a **natural resort, waterfall, mountain, forest, river, or eco-tourism site** (e.g. Samlout, waterfalls, mountains, forests): talk ONLY about real geography, waterfalls, mountains, rivers, forests, wildlife, agriculture, and eco-tourism. Do NOT invent ancient temples, kings, or statues that do not exist there.
   - If "{topic}" IS an **ancient temple, baray/reservoir, or historical monument**: use ONLY well-established historical facts (century/era, monarch if verified, religion, layout, dimensions, inscriptions, architecture).
2. **NO FABRICATED NAMES OR AGES (CRITICAL):**
   - NEVER invent river names, lake names, king names, temple names, or exact dates you are unsure of.
   - NEVER confuse a temple/monument name with a river name (for example, "Mebon" is a TEMPLE, NEVER a river — never write "Mebon River"!). When unsure of a specific tributary/canal name, write accurately in general terms (e.g. "a network of canals and natural streams from nearby hills/rivers").
   - Check time spans accurately! Angkorian monuments from the 9th–13th centuries (such as West Baray / West Mebon from the 11th century) are roughly **~900–1,000 years old** (about one millennium), NOT "thousands of years"!
   - Do NOT confuse sibling sites: e.g., **West Baray / West Mebon** (11th c., island temple inside reservoir water, reclining Vishnu bronze) is distinct from **East Baray / East Mebon** (10th c., brick temple standing on dry land) and from **Ta Prohm** (jungle tree roots).
3. **ZERO REPETITION — DISTINCT 14-CHAPTER PROGRESSION:**
   Follow a non-overlapping sequence adapted strictly to "{topic}":
   Ch 1: Exact Location, Geography & Dimensions | Ch 2: Historical Era & Founding Purpose | Ch 3: Construction Methods & Engineering Scale | Ch 4: Main Monument / Central Sanctuary | Ch 5: Notable Sculptures, Inscriptions or Artifacts | Ch 6: Functional System | Ch 7: Impact on Agriculture, Economy & Daily Life in Its Era | Ch 8: Distinctiveness vs Nearby/Earlier Landmarks | Ch 9: Transformation After Its Founding Era | Ch 10: Archaeological Survey & Modern Restoration | Ch 11: Present-Day Local Communities Around the Site | Ch 12: Modern Tourism & Visitor Experience | Ch 13: Environmental & Heritage Preservation Challenges | Ch 14: Enduring Legacy & Viewer Invitation.
   (If fewer than 14 scenes, pick the most essential distinct chapters. NEVER repeat a topic.)
4. **ENGLISH-ONLY ON-SCREEN METADATA (CRITICAL):**
   Write ALL of these fields STRICTLY in English (Latin script + Arabic numerals 0-9). NEVER use Khmer script or Khmer numerals in them — even if "{topic}" is written in Khmer, translate/romanize it naturally into English!
   - `"doc_header_tag"`: Short English badge (e.g. `"Historical Documentary | West Baray"` or `"Nature & Eco-Tourism | Samlout"`).
   - `"doc_kicker"`: Intro title card top line (e.g. `"History & Verified Chronicles"`).
   - `"doc_main_title"`: Short English name of "{topic}".
   - `"doc_sub_title"`: English province / era / theme (e.g. `"Cultural Heritage & History"`).
   - `"outro_kicker"`: English outro line summarizing REAL highlights of "{topic}".
   - `"outro_sub_title"`: e.g. `"Kingdom of Cambodia"`.
   - `"chapter_label"`: `"Chapter {start_num}"`, `"Chapter {start_num + 1}"`...
   - `"chapter_title"`: Concise unique English title for THIS chapter (3 to 7 words).
5. **PRECISE `"wiki_query"` FOR REAL PHOTOGRAPHS:**
   - Every scene's `"wiki_query"` MUST contain the **exact real-world English landmark name** (2–5 words), e.g. `"West Baray Angkor"`, `"West Mebon temple"`, `"Governor's Residence Battambang"`, `"Bokor Palace Hotel"`, `"Angkor Wat Cambodia"`.
   - FORBIDDEN vague queries like `"Cambodia tourism"`, `"local life"`, `"future work"`, `"irrigation system"`, or `"heritage conservation"` without the exact landmark name!
6. **CONCISE, ALIGNED BILINGUAL NARRATION:**
   - Write **EXACTLY 2 crisp, natural sentences** per scene in BOTH `"narration_en"` (and copy to `"narration"`) and `"narration_km"`, translated 1-to-1 sentence-for-sentence. Keep sentences concise for slim 1–2 line subtitles.
7. **`"image_prompt_en"`**: Accurate real-world English description (avoid fog, mist, text, logos, watermarks, or wrong architectural styles; for colonial buildings explicitly note "NO Buddhist pagoda, NO red curved temple roof").

Return ONLY a valid JSON array of {batch_count} scene objects:
[
  {{
    "scene_number": {start_num},
    "doc_header_tag": "Historical Documentary | Landmark Name",
    "doc_kicker": "History & Verified Chronicles",
    "doc_main_title": "English Landmark Name",
    "doc_sub_title": "Cultural Heritage & History",
    "outro_kicker": "Cultural Heritage & Legacy",
    "outro_sub_title": "Kingdom of Cambodia",
    "chapter_label": "Chapter {start_num}",
    "chapter_title": "Location, Geography & Scale",
    "setting_en": "Clear daylight real photograph of the landmark in Cambodia",
    "bgm_mood": "calm",
    "narration_km": "ប្រយោគទីមួយខ្លី និងច្បាស់លាស់។ ប្រយោគទីពីរផ្ដល់ព័ត៌មានប្រវត្តិសាស្ត្រពិតប្រាកដ។",
    "narration_en": "A crisp and accurate first sentence. A second sentence sharing verified historical facts.",
    "narration": "A crisp and accurate first sentence. A second sentence sharing verified historical facts.",
    "wiki_query": "English Landmark Name Cambodia",
    "image_prompt_en": "Real daylight photograph of the landmark in Cambodia, natural colors, clear sky, no text, no watermark"
  }}
]"""

            return f"""You are a master Cambodian Historical Documentary Director & Fact-Checked Researcher writing a BBC / National Geographic grade documentary in {doc_lang} about:
"{topic}"

Generate chapters/scenes {start_num} through {start_num + batch_count - 1} out of {total_cnt} total scenes.{prev_ch_block}{cont_note}{ending_doc}

STRICT HISTORICAL ACCURACY & ANTI-HALLUCINATION RULES:
1. STAY TRUE TO "{topic}" AND ITS REAL CATEGORY:
   - If "{topic}" is a **natural resort, waterfall, mountain, forest, river, or eco-tourism site** (e.g. ស្រុកសំឡូត, ទឹកធ្លាក់, ភ្នំ, ព្រៃឈើ): talk ONLY about real geography, waterfalls, mountains, rivers, forests, wildlife, agriculture, and eco-tourism. Do NOT invent ancient temples, kings, or statues that do not exist there.
   - If "{topic}" IS an **ancient temple, baray/reservoir, or historical monument**: use ONLY well-established historical facts (century/era, monarch if verified, religion, layout, dimensions, inscriptions, architecture).
2. **NO FABRICATED NAMES OR AGES (CRITICAL):**
   - NEVER invent river names, lake names, king names, temple names, or exact dates you are unsure of.
   - NEVER confuse a temple/monument name with a river name (for example, "មេបុណ្យ / Mebon" is a TEMPLE, NEVER a river — never write "ទន្លេមេប៊ុន"!). When unsure of a specific tributary/canal name, write accurately in general terms (e.g. "ប្រព័ន្ធប្រឡាយ និងប្រភពទឹកធម្មជាតិពីតំបន់ភ្នំ/ស្ទឹងជិតខាង").
   - Check time spans accurately! Angkorian monuments from the 9th–13th centuries (such as West Baray / West Mebon from the 11th century) are roughly **~900–1,000 years old** (about one millennium), NOT "រាប់ពាន់ឆ្នាំ" ("thousands of years")!
   - Do NOT confuse sibling sites: e.g., **West Baray / West Mebon** (11th c., island temple inside reservoir water, reclining Vishnu bronze) is completely distinct from **East Baray / East Mebon** (10th c., brick temple standing on dry land) and from **Ta Prohm** (jungle tree roots).
3. **ZERO REPETITION — DISTINCT 14-CHAPTER PROGRESSION:**
   Follow a non-overlapping sequence adapted strictly to "{topic}":
   Ch 1: Exact Location, Geography & Dimensions | Ch 2: Historical Era & Founding Purpose | Ch 3: Construction Methods & Engineering Scale | Ch 4: Main Monument / Central Sanctuary | Ch 5: Notable Sculptures, Inscriptions or Artifacts | Ch 6: Functional System (e.g., water intake/sluices for reservoirs, defensive moat/layout for temples, ecosystem for nature) | Ch 7: Impact on Agriculture, Economy & Daily Life in Its Era | Ch 8: Distinctiveness vs Nearby/Earlier Landmarks | Ch 9: Transformation After Its Founding Era | Ch 10: Archaeological Survey & Modern Restoration | Ch 11: Present-Day Local Communities Around the Site | Ch 12: Modern Tourism & Visitor Experience | Ch 13: Environmental & Heritage Preservation Challenges | Ch 14: Enduring Legacy & Viewer Invitation.
   (If fewer than 14 scenes, pick the most essential distinct chapters. NEVER cover irrigation twice, NEVER cover the central temple twice, and NEVER repeat the conservation message twice.)
4. **METRIC FIELDS (match the real category of "{topic}"):**
   - `"doc_header_tag"`: Short badge (e.g. `"ឯកសារប្រវត្តិសាស្ត្រ | ..."` or `"ឯកសារធម្មជាតិ និងទេសចរណ៍ | ..."`).
   - `"doc_kicker"`: Intro title card top line (e.g. `"ប្រវត្តិ និងរឿងរ៉ាវពិត"`).
   - `"doc_main_title"`: Intro title card big title (short name of "{topic}").
   - `"doc_sub_title"`: Intro title card subtitle (province / era / theme).
   - `"outro_kicker"`: Outro top line summarizing REAL highlights of "{topic}" (no temples if it is a nature/colonial site).
   - `"outro_sub_title"`: e.g. `"ព្រះរាជាណាចក្រកម្ពុជា"`.
   - `"chapter_label"`: `"ជំពូកទី ១"`, `"ជំពូកទី ២"`... (Khmer numerals for Khmer, `"Chapter 1"`... for English) matching `scene_number`.
   - `"chapter_title"`: Concise unique title for THIS chapter (3 to 7 words).
5. **PRECISE `"wiki_query"` FOR REAL PHOTOGRAPHS (CRITICAL):**
   - Every scene's `"wiki_query"` MUST contain the **exact real-world English landmark name** (2–5 words), e.g. `"West Baray Angkor"`, `"West Mebon temple"`, `"West Baray lake"`, `"Governor's Residence Battambang"`, `"Bokor Palace Hotel"`, `"Angkor Wat Cambodia"`.
   - If a specific chapter discusses a distinct sub-monument (e.g. West Mebon island temple inside West Baray), put that sub-monument's exact name in `"wiki_query"` (`"West Mebon temple"`).
   - **FORBIDDEN vague queries:** NEVER write `"Cambodia tourism"`, `"local life"`, `"modern development"`, `"future work"`, `"irrigation system"`, or `"heritage conservation"` without the exact landmark name!
6. **CONCISE, ALIGNED BILINGUAL NARRATION (for clean 1–2 line subtitles):**
   - Write **EXACTLY 2 crisp, natural sentences** per scene in BOTH `"narration_km"` and `"narration_en"`, translated 1-to-1 sentence-for-sentence so Subtitle Line 1 & Page 1 align cleanly between Khmer and English!
   - Keep each sentence concise (not run-on paragraphs) so subtitles stay compact and easy to read.
7. **`"image_prompt_en"`**: Accurate real-world description matching this exact chapter (kept for reference only; avoid fog, mist, text, logos, watermarks, or wrong architectural styles; for colonial buildings explicitly note "NO Buddhist pagoda, NO red curved temple roof").

Return ONLY a valid JSON array of {batch_count} scene objects:
[
  {{
    "scene_number": {start_num},
    "doc_header_tag": "ឯកសារប្រវត្តិសាស្ត្រ | {topic[:24]}",
    "doc_kicker": "ប្រវត្តិ និងរឿងរ៉ាវពិត",
    "doc_main_title": "{topic[:30]}",
    "doc_sub_title": "វប្បធម៌ និងបេតិកភណ្ឌប្រវត្តិសាស្ត្រ",
    "outro_kicker": "ប្រវត្តិសាស្ត្រ និងមរតកវប្បធម៌",
    "outro_sub_title": "ព្រះរាជាណាចក្រកម្ពុជា",
    "chapter_label": "ជំពូកទី {_to_kh_num(start_num)}",
    "chapter_title": "ទីតាំងភូមិសាស្ត្រ និងទំហំ",
    "setting_en": "Archival historical documentary frame of {topic[:45]} in Cambodia, period-accurate lighting and architecture",
    "bgm_mood": "calm",
    "narration_km": "ប្រយោគទីមួយខ្លី និងច្បាស់លាស់។ ប្រយោគទីពីរផ្ដល់ព័ត៌មានប្រវត្តិសាស្ត្រពិតប្រាកដ។",
    "narration_en": "A crisp and accurate first sentence. A second sentence sharing verified historical facts.",
    "{nar_key}": "ប្រយោគទីមួយខ្លី និងច្បាស់លាស់។ ប្រយោគទីពីរផ្ដល់ព័ត៌មានប្រវត្តិសាស្ត្រពិតប្រាកដ។",
    "wiki_query": "{topic[:35]} Cambodia",
    "image_prompt_en": "Real daylight photograph of {topic[:40]} in Cambodia, natural colors, clear sky, no text, no watermark"
  }}
]"""

        ending_note = (
            "\nIn the final 1-2 scenes, wrap up the story/lesson naturally and invite viewers to comment, like, and share."
            if (start_num + batch_count - 1) >= total_cnt
            else "\nDo NOT end the story yet—progress through new locations, historical facts, twists, characters, and actions."
        )
        return f"""You are a 2D cartoon animation director & scriptwriter creating a dynamic, unrestricted 2D vector animated video in {lang_inst} based on this prompt:
"{topic}"

CHARACTER GROUP DIRECTIVE: {cast_guide}

Generate scenes {start_num} through {start_num + batch_count - 1} out of {total_cnt} total scenes.{cont_note}{ending_note}

UNRESTRICTED DYNAMIC SCENE & CHARACTER RULES:
1. Design each scene's environment, character poses, emotions, and dialogue from scratch so EVERY SINGLE SCENE presents brand-new facts, new story progression, and completely fresh wording around "{topic}" with ZERO repeated sentences or recycled phrasing, matching the Character Group Directive above.
2. `"scene_svg"`: Write a COMPLETE, rich 2D flat vector cartoon background as valid SVG elements on a `1280x720` coordinate system (8 to 14 SVG shapes: `<rect>`, `<circle>`, `<ellipse>`, `<polygon>`, `<path>`, `<line>`).
- Layer 1 MUST be a full-canvas sky/wall `<rect x='0' y='0' width='1280' height='720' fill='...'/>`.
  - Layer 2 MUST include detailed midground scenery, buildings, windows, trees, clouds, furniture, vehicles, or story props with bold dark cartoon outlines (`stroke='#1E293B' stroke-width='4'`) and vibrant flat colors.
  - Layer 3 MUST include a ground/floor/road/water surface (`y='490'` to `720`).
  - Do NOT include `<svg>`, `<text>`, `<tspan>`, `<script>`, or human characters inside `scene_svg`.
1. `"characters"`: A dynamic list of **2 to 4 characters** (or 1 for close-up solo moments) who belong in THIS exact scene:
- `"gender"`: `"male"` or `"female"`
  - `"age"`: `"kid"` | `"adult"` | `"elder"`
  - `"shirt_color"`: vibrant hex color fitting their role (e.g. `"#EC4899"`, `"#0284C7"`, `"#F97316"`, `"#FFFFFF"`, `"#16A34A"`, `"#7C3AED"`, `"#FACC15"`)
  - `"pants_color"`: hex color (e.g. `"#1E293B"`, `"#6D28D9"`, `"#1E3A8A"`, `"#334155"`)
  - `"skirt"`: `true` or `false` (for women/girls wearing traditional sampot/skirt)
  - `"neckwear"`: `"none"` | `"krama"` | `"tie"` | `"stethoscope"`
  - `"headgear"`: `"none"` | `"beanie"` | `"bun"` | `"cap"` | `"hat"` | `"crown"` | `"helmet"`
  - `"hand_prop"`: `"none"` | `"basket"` | `"book"` | `"phone"` | `"bag"`
  - `"pose"`: `"stand"` | `"sit"` | `"point"` | `"wave"` | `"hands_up"` | `"cover_mouth"` | `"crossed_arms"` | `"shocked_hands"`
  - `"emotion"`: `"happy"` | `"shocked"` | `"angry"` | `"sad"` | `"thinking"` | `"excited"`
  - `"speaking"`: `true` for the character speaking the narration in this scene, `false` for other characters listening/reacting.
  - `"x_pos"`: horizontal position from `200` to `1050` (space multiple characters apart by at least 220px).
1. `"image_prompt_en"`: short English description of this scene's background (used only if user toggles AI photo mode).

IMPORTANT BILINGUAL SUBTITLE RULE: Every scene MUST include BOTH `"narration_km"` (natural spoken Khmer) AND `"narration_en"` (accurate English translation of that exact same line) so dual-language subtitles work seamlessly.

Return ONLY a valid JSON array of {batch_count} scene objects:
[
  {{
    "scene_number": {start_num},
    "setting_en": "short description of the custom setting",
    "bgm_mood": "funny",
    "narration_km": "{ex_km}",
    "narration_en": "{ex_en}",
    "{nar_key}": "{ex_1}",
    "scene_svg": "<rect x='0' y='0' width='1280' height='720' fill='#BAE6FD'/><circle cx='1060' cy='130' r='55' fill='#FDE047' stroke='#1E293B' stroke-width='4'/><rect x='0' y='500' width='1280' height='220' fill='#4ADE80' stroke='#1E293B' stroke-width='4'/>",
    "characters": [
      {{"gender":"female","age":"adult","shirt_color":"#EC4899","pants_color":"#1E293B","skirt":true,"neckwear":"none","headgear":"none","hand_prop":"basket","pose":"point","emotion":"excited","speaking":true,"x_pos":380}},
      {{"gender":"male","age":"adult","shirt_color":"#0284C7","pants_color":"#1E293B","skirt":false,"neckwear":"krama","headgear":"none","hand_prop":"none","pose":"stand","emotion":"happy","speaking":false,"x_pos":760}}
    ],
    "image_prompt_en": "2D flat vector cartoon background matching the scene"
  }}
]"""

    all_scenes = []
    # Use batch_size=14 for history_doc so 1-2 min videos stay cohesive with ZERO repeated chapters!
    batch_size = 14 if om == "history_doc" else 7
    client = genai.Client(api_key=gemini_api_key) if gemini_api_key else None
    used_fallback_reason = ""
    if not client and not (claude_api_key and claude_api_key.strip()):
        used_fallback_reason = "មិនទាន់បានដាក់ Gemini API Key"

    while len(all_scenes) < total_scenes:
        rem = total_scenes - len(all_scenes)
        cnt = min(batch_size, rem)
        prev_lines = [
            re.sub(r"\s+", " ", str(s.get(nar_key) or s.get("narration_km") or s.get("narration") or "")).strip()[:160]
            for s in all_scenes
        ]
        prev_titles = [
            re.sub(r"\s+", " ", str(s.get("chapter_title") or "")).strip()
            for s in all_scenes
            if s.get("chapter_title")
        ]
        prompt = _build_batch_prompt(cnt, len(all_scenes) + 1, total_scenes, prev_lines, prev_titles=prev_titles)

        batch_res = None
        if claude_api_key and claude_api_key.strip():
            batch_res = _call_claude_storyboard(claude_api_key, prompt)
        if not batch_res and client:
            try:
                batch_res = _call_gemini_storyboard_batch(client, prompt, temperature=(0.35 if om == "map_explainer" else (0.30 if om == "history_doc" else 0.85)))
            except Exception as gem_ex:
                # If a 14-scene history_doc batch failed parsing/limit, retry once with smaller batch_size=7
                if om == "history_doc" and cnt > 7 and "GEMINI_KEY_INVALID" not in str(gem_ex):
                    print(f"[History Batch 14 fallback -> 7] {str(gem_ex)[:140]}")
                    batch_size = 7
                    cnt = min(batch_size, rem)
                    prompt = _build_batch_prompt(cnt, len(all_scenes) + 1, total_scenes, prev_lines, prev_titles=prev_titles)
                    try:
                        batch_res = _call_gemini_storyboard_batch(client, prompt, temperature=0.30)
                    except Exception as gem_ex2:
                        gem_ex = gem_ex2
                if not batch_res:
                    err_s = str(gem_ex)
                    print(f"[Storyboard Fallback to Local Scenes] {err_s}")
                    if "GEMINI_KEY_INVALID" in err_s:
                        used_fallback_reason = "Gemini API Key មិនត្រឹមត្រូវ"
                    elif "429" in err_s or "RESOURCE_EXHAUSTED" in err_s:
                        used_fallback_reason = "Gemini API Key អស់កូតា (429)"
                    else:
                        used_fallback_reason = "Gemini API រអាក់រអួលបណ្ដោះអាសន្ន"
                    batch_res = _build_smart_local_scenes(topic, len(all_scenes) + 1, cnt, total_scenes, language=language, output_mode=om)
        if not batch_res:
            batch_res = _build_smart_local_scenes(topic, len(all_scenes) + 1, cnt, total_scenes, language=language, output_mode=om)
        all_scenes.extend(batch_res)

    if status_note_out is not None and used_fallback_reason:
        status_note_out["fallback_reason"] = used_fallback_reason

    final_scenes = []
    for idx, sc in enumerate(all_scenes[:total_scenes]):
        if not isinstance(sc, dict):
            continue
        item = dict(sc)
        chars = item.get("characters")
        if not isinstance(chars, list) or len(chars) == 0:
            item["characters"] = [
                {
                    "gender": "female" if idx % 2 == 0 else "male",
                    "age": "adult",
                    "shirt_color": "#EC4899" if idx % 2 == 0 else "#0284C7",
                    "pants_color": "#1E293B",
                    "skirt": idx % 2 == 0,
                    "neckwear": "none" if idx % 2 == 0 else "krama",
                    "headgear": "none",
                    "hand_prop": "basket" if idx % 2 == 0 else "none",
                    "pose": "point",
                    "emotion": "happy",
                    "speaking": True,
                    "x_pos": 420,
                },
                {
                    "gender": "male" if idx % 2 == 0 else "female",
                    "age": "adult",
                    "shirt_color": "#0284C7" if idx % 2 == 0 else "#F97316",
                    "pants_color": "#1E293B",
                    "skirt": idx % 2 != 0,
                    "neckwear": "krama" if idx % 2 == 0 else "none",
                    "headgear": "none",
                    "hand_prop": "none",
                    "pose": "stand",
                    "emotion": "happy",
                    "speaking": False,
                    "x_pos": 780,
                },
            ]
        if om == "history_doc":
            item["scene_number"] = idx + 1
            item["chapter_label"] = f"Chapter {idx + 1}" if language == "en" else f"ជំពូកទី {_to_kh_num(idx + 1)}"
            wq_val = str(item.get("wiki_query") or "").strip()
            generic_wq_tokens = {"cambodia", "khmer", "tourism", "modern", "local", "life", "history", "culture", "future", "work", "development", "people", "conservation", "heritage", "irrigation", "water", "landscape", "nature", "view", "photo", "ancient", "old", "new", "story"}
            wq_toks = [t for t in re.split(r"[^a-z0-9]+", wq_val.lower()) if t]
            if not wq_val or (wq_toks and all(t in generic_wq_tokens for t in wq_toks)):
                item["wiki_query"] = f"{topic[:35]} Cambodia"
            if language == "en":
                en_place = _english_place_from_scene(item, topic, default_label="Historical Site")
                item["doc_main_title"] = _clean_en_overlay(str(item.get("doc_main_title") or ""), en_place)
                item["doc_header_tag"] = _clean_en_overlay(str(item.get("doc_header_tag") or ""), f"Historical Documentary | {en_place[:28]}")
                item["doc_kicker"] = _clean_en_overlay(str(item.get("doc_kicker") or ""), "History & Verified Chronicles")
                item["doc_sub_title"] = _clean_en_overlay(str(item.get("doc_sub_title") or ""), "Cultural Heritage & History")
                item["outro_kicker"] = _clean_en_overlay(str(item.get("outro_kicker") or ""), "Cultural Heritage & Legacy")
                item["outro_sub_title"] = _clean_en_overlay(str(item.get("outro_sub_title") or ""), "Kingdom of Cambodia")
                item["chapter_title"] = _clean_en_overlay(str(item.get("chapter_title") or ""), "Historical Overview")
                en_nar = str(item.get("narration_en") or "").strip()
                raw_nar = str(item.get("narration") or "").strip()
                if en_nar and not _has_khmer(en_nar):
                    item["narration"] = en_nar
                elif raw_nar and not _has_khmer(raw_nar):
                    item["narration_en"] = raw_nar
        elif om == "map_explainer":
            item["scene_number"] = idx + 1
            if language == "en":
                en_place = _english_place_from_scene(item, topic, default_label="Cambodia Landmark")
                item["location_label"] = _clean_en_overlay(str(item.get("location_label") or ""), en_place)
                item["distance_label"] = _clean_en_overlay(str(item.get("distance_label") or ""), "Cambodia")
                item["year_badge"] = _clean_en_year_badge(str(item.get("year_badge") or ""))
                item["source_label"] = _clean_en_overlay(str(item.get("source_label") or ""), "Source: Geographic Archive")
                item["chapter_title"] = _clean_en_overlay(str(item.get("chapter_title") or ""), en_place)
                en_nar = str(item.get("narration_en") or "").strip()
                raw_nar = str(item.get("narration") or "").strip()
                if en_nar and not _has_khmer(en_nar):
                    item["narration"] = en_nar
                elif raw_nar and not _has_khmer(raw_nar):
                    item["narration_en"] = raw_nar
        final_scenes.append(item)
    return final_scenes


def _sanitize_custom_scene_svg(svg_raw: str, vb_w: int, vb_h: int, seed_idx: int = 0) -> str:
    palettes = [
        ("#BAE6FD", "#4ADE80", "#FEF08A"),
        ("#FCE7F3", "#FDE68A", "#93C5FD"),
        ("#FEF3C7", "#86EFAC", "#FDBA74"),
        ("#E0E7FF", "#CBD5E1", "#FDE047"),
        ("#CCFBF1", "#A7F3D0", "#FBCFE8"),
    ]
    sky_c, ground_c, accent_c = palettes[seed_idx % len(palettes)]
    fallback_base = f"""
    <rect x="0" y="0" width="{vb_w}" height="{vb_h}" fill="{sky_c}"/>
    <circle cx="{int(vb_w*0.82)}" cy="{int(vb_h*0.18)}" r="48" fill="{accent_c}" stroke="#1E293B" stroke-width="4"/>
    <rect x="0" y="{int(vb_h*0.69)}" width="{vb_w}" height="{int(vb_h*0.31)}" fill="{ground_c}" stroke="#1E293B" stroke-width="4"/>
    """
    if not svg_raw or not isinstance(svg_raw, str):
        return fallback_base

    cleaned = re.sub(r"<\s*/?\s*(?:svg|script|style|text|tspan|image|foreignObject|iframe|object|embed)[^>]*>", "", svg_raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"\son[a-z]+\s*=\s*(['\"]).*?\1", "", cleaned, flags=re.IGNORECASE)
    allowed_tags = re.findall(r"<(?:rect|circle|ellipse|polygon|polyline|path|line|g)\b[^>]*?(?:/?>|>[\s\S]*?</(?:g)>)", cleaned, flags=re.IGNORECASE)
    if len(allowed_tags) < 2:
        return fallback_base

    joined = "\n".join(allowed_tags[:26])
    if vb_w != 1280 or vb_h != 720:
        sx = vb_w / 1280.0
        sy = vb_h / 720.0
        return f'<rect x="0" y="0" width="{vb_w}" height="{vb_h}" fill="{sky_c}"/><g transform="scale({sx:.4f}, {sy:.4f})">{joined}</g>'
    return f'<rect x="0" y="0" width="1280" height="720" fill="{sky_c}"/>\n{joined}'


def _build_dynamic_character_svg(cid: str, char_cfg: dict, cx: int, cy: int, scale_val: float, art_style: str = "modern_2d") -> str:
    gender = str(char_cfg.get("gender", "male")).strip().lower()
    age = str(char_cfg.get("age", "adult")).strip().lower()
    pose = str(char_cfg.get("pose", "stand")).strip().lower()
    emotion = str(char_cfg.get("emotion", "happy")).strip().lower()
    headgear = str(char_cfg.get("headgear", "none")).strip().lower()
    neckwear = str(char_cfg.get("neckwear", "none")).strip().lower()
    hand_prop = str(char_cfg.get("hand_prop", "none")).strip().lower()
    style = (art_style or "modern_2d").strip().lower()

    is_fem = gender == "female"
    is_elder = age == "elder"
    is_kid = age == "kid"
    has_skirt = bool(char_cfg.get("skirt", is_fem))

    shirt_c = str(char_cfg.get("shirt_color") or ("#EC4899" if is_fem else "#0284C7")).strip()
    if not re.match(r"^#[0-9a-fA-F]{3,8}$", shirt_c):
        shirt_c = "#EC4899" if is_fem else "#0284C7"
    pants_c = str(char_cfg.get("pants_color") or "#1E293B").strip()
    if not re.match(r"^#[0-9a-fA-F]{3,8}$", pants_c):
        pants_c = "#1E293B"

    # Distinct skin tones, hair colors, eye/brow styles per character index so faces never look identical
    c_seed = sum(ord(ch) for ch in (cid + shirt_c + headgear + emotion))
    skin_palette_m = ["#F59E0B", "#EAB308", "#FDBA74", "#D97706", "#FDE68A"]
    skin_palette_f = ["#FDBA74", "#FED7AA", "#F59E0B", "#FBBF24", "#FECDD3"]
    hair_palette = ["#1E293B", "#451A03", "#312E81", "#7C2D12", "#111827"]
    hair_c = "#CBD5E1" if is_elder else hair_palette[c_seed % len(hair_palette)]
    skin_c = (skin_palette_f if is_fem else skin_palette_m)[(c_seed // 3) % 5]

    hair_back = f'<path d="M74 118 C74 52, 226 52, 226 118 L222 214 Q150 232 78 214 Z" fill="{hair_c}" stroke="#1E293B" stroke-width="5"/>' if is_fem else ""

    headgear_svg = ""
    if headgear == "beanie":
        cap_c = "#EC4899" if is_fem else "#F97316"
        headgear_svg = f'<path d="M80 104 C82 50, 218 50, 220 104 Z" fill="{cap_c}" stroke="#1E293B" stroke-width="5"/><rect x="78" y="94" width="144" height="18" rx="9" fill="#FDBA74" stroke="#1E293B" stroke-width="4"/>'
    elif headgear == "bun" or (is_elder and is_fem):
        headgear_svg = f'<circle cx="150" cy="48" r="24" fill="{hair_c}" stroke="#1E293B" stroke-width="4.5"/><path d="M78 112 C78 52, 222 52, 222 112 C200 82, 100 82, 78 112 Z" fill="{hair_c}" stroke="#1E293B" stroke-width="4.5"/>'
    elif headgear == "cap":
        headgear_svg = '<path d="M80 102 C84 54, 216 54, 220 102 Z" fill="#2563EB" stroke="#1E293B" stroke-width="4.5"/><rect x="80" y="94" width="168" height="15" rx="7" fill="#1D4ED8" stroke="#1E293B" stroke-width="4"/>'
    elif headgear == "hat":
        headgear_svg = '<ellipse cx="150" cy="96" rx="96" ry="18" fill="#FDE047" stroke="#1E293B" stroke-width="4.5"/><path d="M98 94 C104 54, 196 54, 202 94 Z" fill="#FACC15" stroke="#1E293B" stroke-width="4.5"/>'
    elif headgear == "crown":
        headgear_svg = '<polygon points="94,86 110,46 132,72 150,38 168,72 190,46 206,86" fill="#FACC15" stroke="#1E293B" stroke-width="4.5" stroke-linejoin="round"/>'
    elif headgear == "helmet":
        headgear_svg = '<path d="M76 112 C76 46, 224 46, 224 112 Z" fill="#FACC15" stroke="#1E293B" stroke-width="5"/><rect x="70" y="102" width="160" height="15" rx="7" fill="#EAB308" stroke="#1E293B" stroke-width="4"/>'
    else:
        headgear_svg = f'<path d="M78 112 C78 52, 222 52, 222 112 C200 82, 100 82, 78 112 Z" fill="{hair_c}" stroke="#1E293B" stroke-width="4.5"/>'

    neck_svg = ""
    if neckwear == "krama" or (is_elder and neckwear == "none"):
        neck_svg = '<path d="M104 196 Q150 228 196 196 L202 222 Q150 252 98 222 Z" fill="#EF4444" stroke="#1E293B" stroke-width="4.5"/><path d="M118 204 L118 226 M140 210 L140 234 M160 210 L160 234 M182 204 L182 226" stroke="#FFFFFF" stroke-width="3" opacity="0.8"/>'
    elif neckwear == "tie":
        neck_svg = '<polygon points="150,202 141,254 150,268 159,254" fill="#FACC15" stroke="#1E293B" stroke-width="3.5"/>'
    elif neckwear == "stethoscope":
        neck_svg = '<path d="M124 202 Q124 256 150 256 Q176 256 176 202" stroke="#334155" stroke-width="5" fill="none"/><circle cx="150" cy="264" r="10" fill="#94A3B8" stroke="#1E293B" stroke-width="3.5"/>'

    glasses_svg = '<g stroke="#1E293B" stroke-width="3.5" fill="none"><circle cx="126" cy="130" r="18"/><circle cx="174" cy="130" r="18"/><line x1="144" y1="130" x2="156" y2="130"/></g>' if (is_elder and not is_fem) else ""

    if emotion == "angry":
        brows = '<line x1="110" y1="100" x2="140" y2="110" stroke="#1E293B" stroke-width="5" stroke-linecap="round"/><line x1="190" y1="100" x2="160" y2="110" stroke="#1E293B" stroke-width="5" stroke-linecap="round"/>'
        mouth_closed = f'<path id="{cid}-mouth-closed" d="M132 170 Q150 156 168 170" stroke="#1E293B" stroke-width="5" fill="none" stroke-linecap="round"/>'
    elif emotion == "sad":
        brows = '<line x1="110" y1="110" x2="140" y2="102" stroke="#1E293B" stroke-width="5" stroke-linecap="round"/><line x1="190" y1="110" x2="160" y2="102" stroke="#1E293B" stroke-width="5" stroke-linecap="round"/>'
        mouth_closed = f'<path id="{cid}-mouth-closed" d="M134 170 Q150 158 166 170" stroke="#1E293B" stroke-width="5" fill="none" stroke-linecap="round"/>'
    elif emotion == "thinking":
        brows = '<path d="M112 103 Q126 95 140 103" stroke="#1E293B" stroke-width="4.5" fill="none" stroke-linecap="round"/><line x1="160" y1="106" x2="188" y2="96" stroke="#1E293B" stroke-width="4.5" stroke-linecap="round"/>'
        mouth_closed = f'<path id="{cid}-mouth-closed" d="M136 166 Q148 160 162 167" stroke="#1E293B" stroke-width="4.5" fill="none" stroke-linecap="round"/>'
    elif emotion in ("shocked", "excited"):
        brows = '<path d="M112 100 Q126 88 142 100" stroke="#1E293B" stroke-width="4.5" fill="none" stroke-linecap="round"/><path d="M158 100 Q174 88 188 100" stroke="#1E293B" stroke-width="4.5" fill="none" stroke-linecap="round"/>'
        mouth_closed = f'<ellipse id="{cid}-mouth-closed" cx="150" cy="166" rx="13" ry="10" fill="#DC2626" stroke="#1E293B" stroke-width="4"/>'
    else:
        brows = '<path d="M112 104 Q126 96 140 104" stroke="#1E293B" stroke-width="4.5" fill="none" stroke-linecap="round"/><path d="M160 104 Q174 96 188 104" stroke="#1E293B" stroke-width="4.5" fill="none" stroke-linecap="round"/>'
        mouth_closed = f'<path id="{cid}-mouth-closed" d="M134 162 Q150 176 166 162" stroke="#1E293B" stroke-width="5" fill="none" stroke-linecap="round"/>'

    if pose == "sit":
        legs_svg = f"""
        <g id="{cid}-leg-left" transform="translate(128, 296)">
          <rect x="-26" y="-2" width="38" height="44" rx="12" fill="{pants_c}" stroke="#1E293B" stroke-width="4.5"/>
          <ellipse cx="-12" cy="46" rx="18" ry="10" fill="#92400E" stroke="#1E293B" stroke-width="4"/>
        </g>
        <g id="{cid}-leg-right" transform="translate(172, 296)">
          <rect x="-12" y="-2" width="38" height="44" rx="12" fill="{pants_c}" stroke="#1E293B" stroke-width="4.5"/>
          <ellipse cx="12" cy="46" rx="18" ry="10" fill="#92400E" stroke="#1E293B" stroke-width="4"/>
        </g>
        """
    else:
        legs_svg = f"""
        <g id="{cid}-leg-left" transform="translate(128, 296)">
          <rect x="-14" y="0" width="28" height="62" rx="10" fill="{pants_c}" stroke="#1E293B" stroke-width="4.5"/>
          <ellipse cx="-2" cy="66" rx="18" ry="10" fill="#92400E" stroke="#1E293B" stroke-width="4"/>
        </g>
        <g id="{cid}-leg-right" transform="translate(172, 296)">
          <rect x="-14" y="0" width="28" height="62" rx="10" fill="{pants_c}" stroke="#1E293B" stroke-width="4.5"/>
          <ellipse cx="2" cy="66" rx="18" ry="10" fill="#92400E" stroke="#1E293B" stroke-width="4"/>
        </g>
        """

    skirt_svg = f'<path id="{cid}-skirt" d="M104 260 L196 260 L204 308 L96 308 Z" fill="#6D28D9" stroke="#1E293B" stroke-width="4.5"/>' if has_skirt else ""

    prop_hand_svg = ""
    if hand_prop == "basket":
        prop_hand_svg = """
        <g transform="translate(-14, 76)">
          <circle cx="-8" cy="-4" r="10" fill="#22C55E" stroke="#1E293B" stroke-width="3.5"/>
          <circle cx="8" cy="-4" r="10" fill="#EF4444" stroke="#1E293B" stroke-width="3.5"/>
          <polygon points="-22,0 22,0 16,28 -16,28" fill="#F59E0B" stroke="#1E293B" stroke-width="4"/>
        </g>"""
    elif hand_prop == "book":
        prop_hand_svg = '<rect x="-28" y="64" width="32" height="26" rx="4" fill="#38BDF8" stroke="#1E293B" stroke-width="3.5"/>'
    elif hand_prop == "phone":
        prop_hand_svg = '<rect x="-22" y="60" width="20" height="32" rx="4" fill="#1E293B" stroke="#1E293B" stroke-width="3"/>'
    elif hand_prop == "bag":
        prop_hand_svg = '<rect x="-26" y="70" width="30" height="28" rx="6" fill="#D97706" stroke="#1E293B" stroke-width="4"/>'
    elif hand_prop == "map":
        prop_hand_svg = '<g transform="translate(-26, 42)"><rect x="-24" y="-16" width="48" height="34" rx="4" fill="#86EFAC" stroke="#1E293B" stroke-width="3.5"/><path d="M-12 -4 L4 6 L14 -8" stroke="#DC2626" stroke-width="3" fill="none"/></g>'

    kid_note = "<!-- kid -->" if is_kid else ""

    # Distinct visual styling per art_style: modern_2d | modern_3d | chibi_cute | comic_bold
    defs_svg = ""
    head_fill = skin_c
    torso_fill = shirt_c
    outline_c = "#1E293B"
    stroke_w = "5"
    stroke_arm = "4.5"
    head_shape = f'<circle cx="150" cy="126" r="70" fill="{head_fill}" stroke="{outline_c}" stroke-width="{stroke_w}"/>'
    head_gloss = ""
    torso_gloss = ""
    head_scale_wrap_open = ""
    head_scale_wrap_close = ""
    eye_r = "16"
    pupil_r = "5.5"
    eye_extra = ""
    cheek_rx, cheek_ry, cheek_op = "9", "5", "0.4"
    root_filter = ""

    if style == "modern_3d":
        defs_svg = f"""
        <defs>
          <radialGradient id="{cid}-skin3d" cx="35%" cy="30%" r="72%">
            <stop offset="0%" stop-color="#FFF7ED" stop-opacity="0.72"/>
            <stop offset="35%" stop-color="{skin_c}"/>
            <stop offset="100%" stop-color="#9A3412" stop-opacity="0.88"/>
          </radialGradient>
          <linearGradient id="{cid}-shirt3d" x1="15%" y1="0%" x2="85%" y2="100%">
            <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.32"/>
            <stop offset="28%" stop-color="{shirt_c}"/>
            <stop offset="100%" stop-color="#0F172A" stop-opacity="0.78"/>
          </linearGradient>
          <filter id="{cid}-shadow3d" x="-20%" y="-15%" width="140%" height="140%">
            <feDropShadow dx="4" dy="8" stdDeviation="6" flood-color="#0F172A" flood-opacity="0.32"/>
          </filter>
        </defs>"""
        head_fill = f"url(#{cid}-skin3d)"
        torso_fill = f"url(#{cid}-shirt3d)"
        outline_c = "#334155"
        stroke_w = "2.6"
        stroke_arm = "2.4"
        root_filter = f' filter="url(#{cid}-shadow3d)"'
        head_shape = (
            f'<circle cx="150" cy="126" r="70" fill="{skin_c}"/>'
            f'<circle cx="150" cy="126" r="70" fill="{head_fill}" stroke="{outline_c}" stroke-width="{stroke_w}"/>'
        )
        head_gloss = (
            '<ellipse cx="122" cy="92" rx="26" ry="13" transform="rotate(-24 122 92)" fill="#FFFFFF" opacity="0.34"/>'
            '<path d="M96 164 Q150 202 204 164" stroke="#7C2D12" stroke-width="6" fill="none" opacity="0.22" stroke-linecap="round"/>'
        )
        torso_gloss = (
            f'<rect x="104" y="196" width="92" height="106" rx="28" fill="{shirt_c}"/>'
            f'<rect x="104" y="196" width="92" height="106" rx="28" fill="{torso_fill}" stroke="{outline_c}" stroke-width="{stroke_w}"/>'
            '<ellipse cx="126" cy="222" rx="14" ry="26" fill="#FFFFFF" opacity="0.20"/>'
        )
        eye_r = "17"
        pupil_r = "6.5"
        eye_extra = '<circle cx="122" cy="135" r="2.2" fill="#FFFFFF" opacity="0.85"/><circle cx="168" cy="135" r="2.2" fill="#FFFFFF" opacity="0.85"/>'
        cheek_rx, cheek_ry, cheek_op = "12", "7", "0.48"
    elif style == "chibi_cute":
        outline_c = "#3B1D2A"
        stroke_w = "4.2"
        stroke_arm = "3.8"
        head_scale_wrap_open = '<g transform="translate(150, 192) scale(1.22, 1.18) translate(-150, -192)">'
        head_scale_wrap_close = "</g>"
        head_shape = f'<ellipse cx="150" cy="128" rx="74" ry="66" fill="{skin_c}" stroke="{outline_c}" stroke-width="{stroke_w}"/>'
        head_gloss = '<ellipse cx="124" cy="94" rx="18" ry="8" transform="rotate(-18 124 94)" fill="#FFFFFF" opacity="0.4"/>'
        torso_gloss = f'<rect x="112" y="204" width="76" height="94" rx="32" fill="{shirt_c}" stroke="{outline_c}" stroke-width="{stroke_w}"/>'
        eye_r = "19"
        pupil_r = "8.2"
        eye_extra = (
            '<circle cx="131" cy="124" r="3.6" fill="#FFFFFF"/>'
            '<circle cx="123" cy="135" r="2.1" fill="#FFFFFF"/>'
            '<circle cx="177" cy="124" r="3.6" fill="#FFFFFF"/>'
            '<circle cx="169" cy="135" r="2.1" fill="#FFFFFF"/>'
        )
        cheek_rx, cheek_ry, cheek_op = "14", "8", "0.62"
    elif style == "comic_bold":
        outline_c = "#090D16"
        stroke_w = "6.5"
        stroke_arm = "5.8"
        head_shape = (
            f'<path d="M84 114 C84 56, 216 56, 216 114 L212 156 Q150 206 88 156 Z" fill="{skin_c}" stroke="{outline_c}" stroke-width="{stroke_w}" stroke-linejoin="round"/>'
            '<path d="M168 68 C202 78, 216 106, 212 156 Q186 182 158 190 C182 162, 186 106, 168 68 Z" fill="#0F172A" opacity="0.16"/>'
        )
        torso_gloss = (
            f'<rect x="100" y="196" width="100" height="106" rx="14" fill="{shirt_c}" stroke="{outline_c}" stroke-width="{stroke_w}"/>'
            '<polygon points="164,198 198,198 198,300 152,300" fill="#0F172A" opacity="0.22"/>'
        )
        eye_r = "15"
        pupil_r = "5.0"
        cheek_op = "0.2"
    else:
        torso_gloss = f'<rect x="104" y="196" width="92" height="106" rx="24" fill="{shirt_c}" stroke="{outline_c}" stroke-width="{stroke_w}"/>'

    return f"""
  {kid_note}
  {defs_svg}
  <g id="{cid}-root" transform="translate({cx}, {cy}) scale({scale_val:.2f})"{root_filter}>
    <ellipse cx="150" cy="370" rx="54" ry="12" fill="rgba(15,23,42,0.22)"/>
    {legs_svg}
    <g id="{cid}-torso" transform="translate(150, 298)">
      <g transform="translate(-150, -298)">
        {torso_gloss}
        {skirt_svg}
        {neck_svg}
        <g id="{cid}-arm-left" transform="translate(106, 214)">
          <rect x="-26" y="0" width="28" height="40" rx="13" fill="{shirt_c}" stroke="{outline_c}" stroke-width="{stroke_arm}"/>
          <g id="{cid}-forearm-left" transform="translate(-12, 36)">
            <rect x="-12" y="0" width="24" height="38" rx="11" fill="{skin_c}" stroke="{outline_c}" stroke-width="4"/>
            <circle cx="0" cy="40" r="14" fill="{skin_c}" stroke="{outline_c}" stroke-width="4"/>
            {prop_hand_svg}
          </g>
        </g>
        <g id="{cid}-arm-right" transform="translate(194, 214)">
          <rect x="-2" y="0" width="28" height="40" rx="13" fill="{shirt_c}" stroke="{outline_c}" stroke-width="{stroke_arm}"/>
          <g id="{cid}-forearm-right" transform="translate(12, 36)">
            <rect x="-12" y="0" width="24" height="38" rx="11" fill="{skin_c}" stroke="{outline_c}" stroke-width="4"/>
            <circle cx="0" cy="40" r="14" fill="{skin_c}" stroke="{outline_c}" stroke-width="4"/>
          </g>
        </g>
        <g id="{cid}-head" transform="translate(150, 196)">
          <g transform="translate(-150, -196)">
            {head_scale_wrap_open}
            {hair_back}
            {head_shape}
            {head_gloss}
            {headgear_svg}
            {brows}
            <g id="{cid}-eyes-open">
              <circle cx="126" cy="130" r="{eye_r}" fill="#FFFFFF" stroke="{outline_c}" stroke-width="4"/>
              <circle id="{cid}-pupil-l" cx="128" cy="130" r="{pupil_r}" fill="#1E293B"/>
              <circle cx="130" cy="128" r="2" fill="#FFFFFF"/>
              <circle cx="174" cy="130" r="{eye_r}" fill="#FFFFFF" stroke="{outline_c}" stroke-width="4"/>
              <circle id="{cid}-pupil-r" cx="172" cy="130" r="{pupil_r}" fill="#1E293B"/>
              <circle cx="174" cy="128" r="2" fill="#FFFFFF"/>
              {eye_extra}
            </g>
            <g id="{cid}-eyes-blink" style="display:none;">
              <line x1="112" y1="130" x2="142" y2="130" stroke="{outline_c}" stroke-width="5" stroke-linecap="round"/>
              <line x1="158" y1="130" x2="188" y2="130" stroke="{outline_c}" stroke-width="5" stroke-linecap="round"/>
            </g>
            {glasses_svg}
            <ellipse cx="104" cy="148" rx="{cheek_rx}" ry="{cheek_ry}" fill="#FB7185" opacity="{cheek_op}"/>
            <ellipse cx="196" cy="148" rx="{cheek_rx}" ry="{cheek_ry}" fill="#FB7185" opacity="{cheek_op}"/>
            {mouth_closed}
            <ellipse id="{cid}-mouth-open" cx="150" cy="166" rx="16" ry="12" fill="#DC2626" stroke="{outline_c}" stroke-width="4" style="display:none;"/>
            {head_scale_wrap_close}
          </g>
        </g>
      </g>
    </g>
  </g>"""


def _build_svg_motion_html(width: int, height: int, characters: list, custom_scene_svg: str = "", scene_idx: int = 0, bg_img_b64: Optional[str] = None, hide_svg_chars: bool = False, art_style: str = "modern_2d") -> str:
    is_v = height > width
    vb_w, vb_h = (720, 1280) if is_v else (1280, 720)

    if bg_img_b64:
        bg_layer = f'<image href="data:image/jpeg;base64,{bg_img_b64}" x="0" y="0" width="{vb_w}" height="{vb_h}" preserveAspectRatio="xMidYMid slice"/>'
    else:
        bg_layer = _sanitize_custom_scene_svg(custom_scene_svg, vb_w, vb_h, seed_idx=scene_idx)

    chars = (characters or [])[:4]
    if not chars:
        chars = [{"gender": "male", "age": "adult", "pose": "wave", "emotion": "happy", "speaking": True, "x_pos": 540}]

    if not any(bool(c.get("speaking")) for c in chars):
        chars[0]["speaking"] = True

    chars_svg_parts = []
    js_chars = []
    n_c = len(chars)
    for idx_c, c_cfg in enumerate(chars):
        cid = f"ch{idx_c}"
        age = str(c_cfg.get("age", "adult")).strip().lower()
        pose = str(c_cfg.get("pose", "stand")).strip().lower()
        speaking = bool(c_cfg.get("speaking", False))

        if is_v:
            base_s = 1.15 if n_c == 1 else (0.96 if n_c == 2 else 0.80)
            if age == "kid":
                base_s *= 0.84
            step_x = vb_w / (n_c + 1)
            cx = int(step_x * (idx_c + 1) - 150 * base_s)
            cy = int(590 + (1.15 - base_s) * 260)
        else:
            base_s = 1.12 if n_c == 1 else (1.02 if n_c == 2 else 0.90)
            if age == "kid":
                base_s *= 0.84
            raw_x = c_cfg.get("x_pos")
            if isinstance(raw_x, (int, float)) and 120 <= raw_x <= 1120 and n_c > 1:
                cx = int(raw_x - 150 * base_s)
            else:
                step_x = vb_w / (n_c + 1)
                cx = int(step_x * (idx_c + 1) - 150 * base_s)
            cy = int(230 + (1.12 - base_s) * 290)

        chars_svg_parts.append(_build_dynamic_character_svg(cid, c_cfg, cx, cy, base_s, art_style=art_style))
        js_chars.append({
            "id": cid,
            "x": cx,
            "y": cy,
            "s": base_s,
            "speaking": speaking,
            "pose": pose,
            "phase": idx_c * 17,
        })

    chars_svg = "" if hide_svg_chars else "\n".join(chars_svg_parts)
    chars_json = json.dumps(js_chars)

    js_template = """
const VB_W = __VB_W__, VB_H = __VB_H__;
const CHARS = __HIDE_CHARS__ ? [] : __CHARS_JSON__;

window.setFrame = function(f, amp) {
  const t = f / 16.0;
  const z = 1.0 + Math.min(0.04, t * 0.008);
  // Smooth, steady Camera Zoom & Pan (no rapid audio-amp shake)
  const speaker = CHARS.find(ch => ch.speaking) || CHARS[0];
  const camZoom = 1.03 + Math.min(0.04, t * 0.006);
  const focusX = speaker ? (speaker.x + 150 * speaker.s) : (VB_W * 0.5);
  const focusY = speaker ? (speaker.y + 165 * speaker.s) : (VB_H * 0.45);
  const panX = (VB_W * 0.5 - focusX) * 0.14;
  const panY = (VB_H * 0.48 - focusY) * 0.08;
  const stageEl = document.getElementById("stage");
  if (stageEl) {
    stageEl.setAttribute("transform", `translate(${(VB_W * 0.5 + panX).toFixed(1)}, ${(VB_H * 0.5 + panY).toFixed(1)}) scale(${camZoom.toFixed(3)}) translate(${(-VB_W * 0.5).toFixed(1)}, ${(-VB_H * 0.5).toFixed(1)})`);
  }
  const bgEl = document.getElementById("bg-layer");
  if (bgEl) {
    if (CHARS.length === 0) {
      const pX = (Math.sin(t * 0.7) * 18).toFixed(1);
      const pY = (Math.cos(t * 0.5) * 10).toFixed(1);
      const bZ = (1.03 + Math.min(0.05, t * 0.008)).toFixed(3);
      bgEl.setAttribute("transform", `translate(${(VB_W * 0.5 + parseFloat(pX)).toFixed(1)}, ${(VB_H * 0.5 + parseFloat(pY)).toFixed(1)}) scale(${bZ}) translate(${(-VB_W * 0.5).toFixed(1)}, ${(-VB_H * 0.5).toFixed(1)})`);
    } else {
      bgEl.setAttribute("transform", "translate(0, 0)");
    }
  }

  CHARS.forEach((c, idx) => {
    const ct = (f + c.phase) / 16.0;
    const stepCycle = Math.sin(ct * 6.2);
    const bounce = Math.abs(Math.sin(ct * 5.8)) * (c.speaking ? (4.0 + amp * 10.0) : 2.2);
    const walkShift = Math.sin(ct * 1.15) * (c.speaking ? 26 : 14);
    const root = document.getElementById(c.id + '-root');
    if (root) root.setAttribute('transform', `translate(${(c.x + walkShift).toFixed(1)}, ${(c.y - bounce).toFixed(1)}) scale(${c.s.toFixed(2)})`);
    const torsoLean = c.speaking ? (Math.sin(ct * 3.4) * 3.5) : (Math.cos(ct * 2.2) * 1.8);
    const torsoEl = document.getElementById(c.id + '-torso');
    if (torsoEl) torsoEl.setAttribute('transform', `translate(150, 298) rotate(${torsoLean.toFixed(1)})`);
    const legL_ang = c.pose === 'sit' ? 0 : (stepCycle * (c.speaking ? 11 : 6));
    const legR_ang = c.pose === 'sit' ? 0 : (-stepCycle * (c.speaking ? 11 : 6));
    const legL = document.getElementById(c.id + '-leg-left');
    const legR = document.getElementById(c.id + '-leg-right');
    if (legL) legL.setAttribute('transform', `translate(128, 296) rotate(${legL_ang.toFixed(1)})`);
    if (legR) legR.setAttribute('transform', `translate(172, 296) rotate(${legR_ang.toFixed(1)})`);
    const nod = Math.sin(ct * 4.8) * (c.speaking ? (3.0 + amp * 6.5) : 1.8);
    const tilt = Math.cos(ct * 2.5) * (c.speaking ? 4.0 : 2.5);
    const head = document.getElementById(c.id + '-head');
    if (head) head.setAttribute('transform', `translate(150, 196) rotate(${(nod + tilt).toFixed(1)})`);
    const gazeX = Math.sin(ct * 2.1) * 3.2;
    const gazeY = Math.cos(ct * 1.7) * 1.8;
    const pL = document.getElementById(c.id + '-pupil-l');
    const pR = document.getElementById(c.id + '-pupil-r');
    if (pL) { pL.setAttribute('cx', (128 + gazeX).toFixed(1)); pL.setAttribute('cy', (130 + gazeY).toFixed(1)); }
    if (pR) { pR.setAttribute('cx', (172 + gazeX).toFixed(1)); pR.setAttribute('cy', (130 + gazeY).toFixed(1)); }
    let armR_ang = c.speaking ? -18 - Math.sin(ct * 5.2) * (14 + amp * 32) : -8 - Math.sin(ct * 3.0) * 8;
    let armL_ang = c.speaking ? 14 + Math.cos(ct * 4.5) * (12 + amp * 24) : 8 + Math.cos(ct * 3.0) * 8;
    let foreR_ang = c.speaking ? -28 - Math.cos(ct * 6.4) * (18 + amp * 22) : -14 - Math.sin(ct * 3.4) * 10;
    let foreL_ang = c.speaking ? -22 + Math.sin(ct * 5.8) * (16 + amp * 20) : -12 + Math.cos(ct * 3.4) * 10;
    let armR_x = 194, armR_y = 214, armL_x = 106, armL_y = 214;
    if (c.pose === 'cover_mouth') {
      armR_x = 180; armR_y = 204; armL_x = 120; armL_y = 206;
      armR_ang = -105 + Math.sin(ct * 8.5) * 6; armL_ang = 95 + Math.cos(ct * 7.0) * 5;
      foreR_ang = -32; foreL_ang = 28;
    } else if (c.pose === 'crossed_arms') {
      armR_x = 178; armR_y = 224; armL_x = 122; armL_y = 224;
      armR_ang = -52 + Math.sin(ct * 3.5) * 3; armL_ang = 52 - Math.sin(ct * 3.5) * 3;
      foreR_ang = -68; foreL_ang = 68;
    } else if (c.pose === 'shocked_hands' || c.pose === 'hands_up') {
      armR_x = 196; armR_y = 208; armL_x = 104; armL_y = 208;
      armR_ang = -128 - Math.sin(ct * 8.0) * 10; armL_ang = 128 + Math.sin(ct * 8.0) * 10;
      foreR_ang = -20; foreL_ang = 20;
    } else if (c.speaking && (c.pose === 'wave' || c.pose === 'point')) {
      armR_ang = -72 - Math.sin(ct * 8.0) * (15 + amp * 16);
      foreR_ang = -35 - Math.cos(ct * 8.0) * 16;
    }
    const armR = document.getElementById(c.id + '-arm-right');
    const armL = document.getElementById(c.id + '-arm-left');
    const foreR = document.getElementById(c.id + '-forearm-right');
    const foreL = document.getElementById(c.id + '-forearm-left');
    if (armR) armR.setAttribute('transform', `translate(${armR_x}, ${armR_y}) rotate(${armR_ang.toFixed(1)})`);
    if (armL) armL.setAttribute('transform', `translate(${armL_x}, ${armL_y}) rotate(${armL_ang.toFixed(1)})`);
    if (foreR) foreR.setAttribute('transform', `translate(12, 36) rotate(${foreR_ang.toFixed(1)})`);
    if (foreL) foreL.setAttribute('transform', `translate(-12, 36) rotate(${foreL_ang.toFixed(1)})`);
    const blink = ((f + c.phase) % 68) < 3;
    const eOpen = document.getElementById(c.id + '-eyes-open');
    const eBlink = document.getElementById(c.id + '-eyes-blink');
    if (eOpen && eBlink) { eOpen.style.display = blink ? 'none' : 'inline'; eBlink.style.display = blink ? 'inline' : 'none'; }
    const mOpen = document.getElementById(c.id + '-mouth-open');
    const mClosed = document.getElementById(c.id + '-mouth-closed');
    if (mOpen && mClosed) {
      if (c.speaking && amp > 0.06) {
        mOpen.style.display = 'inline'; mClosed.style.display = 'none';
        mOpen.setAttribute('ry', (6 + amp * 13).toFixed(1));
        mOpen.setAttribute('rx', (13 + amp * 5).toFixed(1));
      } else {
        mOpen.style.display = 'none'; mClosed.style.display = 'inline';
      }
    }
  });
};
"""
    js_code = (
        js_template.replace("__VB_W__", str(vb_w))
        .replace("__VB_H__", str(vb_h))
        .replace("__CHARS_JSON__", chars_json).replace("__HIDE_CHARS__", "true" if hide_svg_chars else "false")
    )

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><style>
html,body{{margin:0;padding:0;width:{width}px;height:{height}px;overflow:hidden;background:#000;}}
svg#stage{{width:{width}px;height:{height}px;display:block;}}
</style></head>
<body>
<svg id="stage" viewBox="0 0 {vb_w} {vb_h}" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
  <g id="bg-layer">{bg_layer}</g>
  {chars_svg}
</svg>
<script>
{js_code}
</script>
</body></html>"""


# One scene at a time across all jobs: parallel Chromium renders run out of memory on a 1 GB instance.
_RENDER_SLOTS = threading.Semaphore(max(1, int(os.getenv("RENDER_WORKERS", "1"))))


def _with_scene_error(render, scene_meta: dict, label: str):
    try:
        with _RENDER_SLOTS:
            return render(scene_meta)
    except Exception as e:
        raise RuntimeError(f"{label} បរាជ័យនៅឈុតទី {scene_meta['idx'] + 1}: {type(e).__name__}: {e}") from e


def _require_ffmpeg_output(proc, out_path: str, min_bytes: int) -> None:
    rc = proc.wait()
    if rc != 0:
        err_tail = (proc.stderr.read() or b"").decode("utf-8", errors="ignore")[-300:]
        raise RuntimeError(f"ffmpeg rc={rc}: {err_tail}")
    if not os.path.exists(out_path) or os.path.getsize(out_path) <= min_bytes:
        raise RuntimeError("ffmpeg produced no video")


def render_svg_motion_scene(audio_path: str, ass_path: Optional[str], out_path: str, duration: float, width: int, height: int, characters: list, custom_scene_svg: str = "", scene_idx: int = 0, logo_path: Optional[str] = None, logo_position: str = "top-right", bg_img_path: Optional[str] = None, hide_svg_chars: bool = False, art_style: str = "modern_2d") -> bool:
    try:
        from playwright.sync_api import sync_playwright
        fps = 16
        total_frames = max(1, int(math.ceil(duration * fps)))
        amp_env = extract_audio_envelope(audio_path, total_frames, fps)
        bg_b64 = base64.b64encode(Path(bg_img_path).read_bytes()).decode("utf-8") if (bg_img_path and os.path.exists(bg_img_path)) else None
        html_str = _build_svg_motion_html(width, height, characters, custom_scene_svg=custom_scene_svg, scene_idx=scene_idx, bg_img_b64=bg_b64, hide_svg_chars=hide_svg_chars, art_style=art_style)

        sf = max(width, height) / 1280.0
        has_logo, has_sub = bool(logo_path and os.path.exists(logo_path)), bool(ass_path and os.path.exists(ass_path))
        cmd = ["ffmpeg", "-y", "-f", "image2pipe", "-vcodec", "mjpeg", "-r", str(fps), "-i", "pipe:0", "-i", audio_path]
        if has_logo:
            cmd.extend(["-i", logo_path])
        mxy = max(16, int(round(28 * sf)))
        fc = []
        if has_logo:
            xy = {"top-right": f"W-w-{mxy}:{mxy}", "top-left": f"{mxy}:{mxy}", "bottom-right": f"W-w-{mxy}:H-h-{mxy}", "bottom-left": f"{mxy}:H-h-{mxy}"}.get(logo_position, f"W-w-{mxy}:{mxy}")
            fc.append(f"[0:v][2:v]overlay={xy}:eof_action=repeat{f',ass={ass_path}' if has_sub else ''}[v]")
        else:
            fc.append(f"[0:v]ass={ass_path}[v]" if has_sub else "[0:v]null[v]")
        cmd.extend(["-filter_complex", ";".join(fc), "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-t", str(duration), out_path])

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
            page = browser.new_page(viewport={"width": width, "height": height})
            page.set_content(html_str, wait_until="load")
            for f in range(total_frames):
                amp = amp_env[f] if f < len(amp_env) else 0.0
                page.evaluate(f"window.setFrame({f}, {amp:.4f})")
                jpg_bytes = page.screenshot(type="jpeg", quality=88)
                if proc.stdin:
                    try:
                        proc.stdin.write(jpg_bytes)
                    except BrokenPipeError:
                        break
            browser.close()
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        _require_ffmpeg_output(proc, out_path, 5000)
        return True
    except Exception as e:
        print(f"[SVG Motion Render Error] {e}")
        traceback.print_exc()
        raise


def _split_doc_caption_pages(text: str, language: str = "km", is_wide: bool = False, max_chars_override: Optional[int] = None) -> list[str]:
    clean = re.sub(r"\s+", " ", re.sub(r"\[LAUGH\]", "", text or "", flags=re.IGNORECASE)).strip()
    if not clean:
        return [""]
    if max_chars_override is not None:
        max_page = max(24, int(max_chars_override))
    else:
        max_page = (108 if language == "en" else 78) if is_wide else (82 if language == "en" else 60)

    def _clen(s: str) -> int:
        return len(_khmer_clusters(s))

    def _balanced_break(seg: str, limit: int) -> list[str]:
        if _clen(seg) <= limit:
            return [seg]
        # 1. Try clause punctuation first (, ; ៖ — –)
        clauses = [c.strip() for c in re.split(r"(?<=[,;៖—–])\s+", seg) if c.strip()]
        if len(clauses) > 1:
            packed, cur = [], ""
            for cl in clauses:
                cand = f"{cur} {cl}".strip() if cur else cl
                if _clen(cand) <= limit:
                    cur = cand
                else:
                    if cur:
                        packed.append(cur)
                    cur = cl
            if cur:
                packed.append(cur)
            if len(packed) > 1 and all(_clen(p) <= limit for p in packed):
                return packed

        # 2. Balanced word split (no orphan 1-2 word trailing page!)
        words = [w for w in seg.split(" ") if w]
        if len(words) <= 1:
            return [seg]
        total_c = _clen(seg)
        n_parts = max(2, math.ceil(total_c / float(limit)))
        target = total_c / float(n_parts)
        parts, cur_w, cur_c = [], [], 0
        for wi, w in enumerate(words):
            wc = _clen(w)
            rem_words = len(words) - wi
            rem_slots = n_parts - len(parts)
            # Only cut if we already have >= 2 words (avoid single orphan word at start/end) and we are near target
            if cur_w and rem_slots > 1 and (cur_c + 1 + wc > limit or (len(cur_w) >= 2 and abs((cur_c + 1 + wc) - target) > abs(cur_c - target) and rem_words >= rem_slots - 1)):
                parts.append(" ".join(cur_w))
                cur_w, cur_c = [w], wc
            else:
                cur_w.append(w)
                cur_c += (1 + wc) if len(cur_w) > 1 else wc
        if cur_w:
            parts.append(" ".join(cur_w))
        return parts

    # Split at real sentence boundaries first (Khmer ។/៕/?/! or English ./.?!/! followed by whitespace+capital/quote/non-abbr)
    if language == "en":
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(])", clean) if s.strip()]
    else:
        sents = [s.strip() for s in re.split(r"(?<=[។៕?!.])\s+", clean) if s.strip()]
    if not sents:
        sents = [clean]

    pages: list[str] = []
    cur = ""
    for sent in sents:
        s_len = _clen(sent)
        if s_len > max_page:
            if cur:
                pages.append(cur)
                cur = ""
            pages.extend(_balanced_break(sent, max_page))
        elif not cur:
            cur = sent
        elif _clen(cur) + 1 + s_len <= max_page:
            cur = f"{cur} {sent}"
        else:
            pages.append(cur)
            cur = sent
    if cur:
        pages.append(cur)

    # Rebalance tiny trailing orphan page (<= 2 words or < 24% of max_page) if it safely fits or splits evenly
    if len(pages) >= 2:
        last_words = pages[-1].split(" ")
        if len(last_words) <= 2 or _clen(pages[-1]) < max(12, int(max_page * 0.24)):
            merged = f"{pages[-2]} {pages[-1]}"
            if _clen(merged) <= int(max_page * 1.18):
                pages[-2] = merged
                pages.pop()
            else:
                reb = _balanced_break(merged, int(max_page * 1.05))
                if len(reb) == 2:
                    pages[-2], pages[-1] = reb[0], reb[1]
    return pages or [clean]


def _build_history_doc_html(
    width: int,
    height: int,
    scene: dict,
    scene_idx: int,
    total_scenes: int,
    topic: str,
    language: str = "km",
    enable_subtitle: bool = True,
    enable_dual_subtitle: bool = True,
    bg_img_b64: Optional[str] = None,
) -> str:
    import html as _html
    is_wide = width > height
    is_last_scene = (scene_idx == max(0, total_scenes - 1))
    # Height-aware scaling so 16:9 1080p subtitle box stays sleek (~8-12% of frame) instead of ballooning to 31%!
    h_sf = height / 1080.0
    card_sf = min(width, height) / 960.0

    clean_t = re.sub(r"\s+", " ", (topic or "").strip()) or ("Khmer History" if language == "en" else "ប្រវត្តិសាស្ត្រខ្មែរ")
    short_place = re.sub(r"^(?:ប្រវត្តិ(?:សាស្ត្រ)?|រឿងរ៉ាវ|history\s+of)\s*", "", clean_t, flags=re.IGNORECASE).strip() or clean_t

    if language == "en":
        _n_en = str(scene.get("narration_en") or "").strip()
        _n_raw = str(scene.get("narration") or "").strip()
        main_nar = _n_en if (_n_en and not _has_khmer(_n_en)) else (_n_raw if (_n_raw and not _has_khmer(_n_raw)) else (_n_en or _n_raw or str(scene.get("narration_km") or "").strip()))
        sec_nar = str(scene.get("narration_km") or "").strip() if enable_dual_subtitle else ""
        en_place = _english_place_from_scene(scene, clean_t, default_label="Historical Site")
        _era_ui = _detect_historical_era(clean_t, str(scene.get("wiki_query") or ""), main_nar)
        _era_badge = _era_ui.get("badge_en") or ""
        _base_hdr = _clean_en_overlay(str(scene.get("doc_header_tag") or ""), f"Historical Documentary | {en_place[:28]}")
        header_tag = f"{_base_hdr} • {_era_badge}" if (_era_badge and _era_badge not in _base_hdr) else _base_hdr
        kicker_txt = _clean_en_overlay(str(scene.get("doc_kicker") or ""), "History & Verified Chronicles")
        main_title = _clean_en_overlay(str(scene.get("doc_main_title") or ""), en_place[:36])
        sub_title = _clean_en_overlay(str(scene.get("doc_sub_title") or ""), "Cultural Heritage & History")
        outro_kicker = _clean_en_overlay(str(scene.get("outro_kicker") or ""), "Cultural Heritage & Legacy")
        outro_sub = _clean_en_overlay(str(scene.get("outro_sub_title") or ""), "Kingdom of Cambodia")
        ch_label = _clean_en_overlay(str(scene.get("chapter_label") or ""), f"Chapter {scene_idx + 1}")
        ch_title = _clean_en_overlay(str(scene.get("chapter_title") or ""), "Historical Overview")
        ch_prefix = f"{_html.escape(ch_label)}:"
        html_lang = "en"
        font_stack = "'Noto Sans','Kantumruy Pro','Noto Sans Khmer',sans-serif"
    else:
        main_nar = str(scene.get("narration_km") or scene.get("narration") or "").strip()
        sec_nar = str(scene.get("narration_en") or "").strip() if enable_dual_subtitle else ""
        _era_ui = _detect_historical_era(clean_t, str(scene.get("wiki_query") or ""), main_nar)
        _era_badge = _era_ui.get("badge_km") or ""
        _base_hdr = str(scene.get("doc_header_tag") or f"ឯកសារប្រវត្តិសាស្ត្រ | {short_place[:28]}").strip()
        header_tag = f"{_base_hdr} • {_era_badge}" if (_era_badge and _era_badge not in _base_hdr) else _base_hdr
        kicker_txt = str(scene.get("doc_kicker") or "ប្រវត្តិ និងរឿងរ៉ាវពិត").strip()
        main_title = str(scene.get("doc_main_title") or short_place[:36]).strip()
        sub_title = str(scene.get("doc_sub_title") or "វប្បធម៌ និងបេតិកភណ្ឌប្រវត្តិសាស្ត្រ").strip()
        outro_kicker = str(scene.get("outro_kicker") or "ប្រវត្តិសាស្ត្រ និងមរតកវប្បធម៌").strip()
        outro_sub = str(scene.get("outro_sub_title") or "ព្រះរាជាណាចក្រកម្ពុជា").strip()
        ch_label = str(scene.get("chapter_label") or f"ជំពូកទី {_to_kh_num(scene_idx + 1)}").strip()
        ch_title = str(scene.get("chapter_title") or "ទិដ្ឋភាពប្រវត្តិសាស្ត្រ").strip()
        ch_prefix = f"{_html.escape(ch_label)} ៖"
        html_lang = "km"
        font_stack = "'Kantumruy Pro','Noto Sans Khmer','Noto Sans',sans-serif"

    # Slightly tighter page caps so subtitles fit cleanly in 1-2 slim lines (no tall black box!)
    m_limit = (96 if language == "en" else 74) if is_wide else (68 if language == "en" else 56)
    s_limit = (112 if language != "en" else 108) if is_wide else (80 if language != "en" else 76)
    main_pages = _split_doc_caption_pages(main_nar, language=language, is_wide=is_wide, max_chars_override=m_limit)
    sec_pages = _split_doc_caption_pages(sec_nar, language=("km" if language == "en" else "en"), is_wide=is_wide, max_chars_override=s_limit) if sec_nar else []

    if bg_img_b64:
        bg_html = f'<img id="bg-img" src="data:image/jpeg;base64,{bg_img_b64}" alt=""/>'
    else:
        bg_html = """
        <div id="bg-img" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;background:#111318;color:#fbbf24;font-size:28px;font-weight:700;padding:40px;text-align:center;">
          NO VERIFIED ARCHIVE PHOTO FOUND FOR THIS SCENE (FAIL-CLOSED)
        </div>"""

    if is_wide:
        pad_xy = max(16, int(round(24 * h_sf)))
        sub_bottom = max(12, int(round(18 * h_sf)))
        sub_pad_v = max(8, int(round(11 * h_sf)))
        sub_pad_h = max(16, int(round(24 * h_sf)))
        hdr_fs = max(14, int(round(21 * h_sf)))
        ch_fs = max(15, int(round(22 * h_sf)))
        cap_fs = max(17, int(round(26 * h_sf)))
        sec_cap_fs = max(12, int(round(18 * h_sf)))
        kicker_fs = max(20, int(round(30 * h_sf)))
        title_fs = max(34, int(round(56 * h_sf)))
        sub_t_fs = max(16, int(round(24 * h_sf)))
        sub_max_lr = max(34, int(round(72 * h_sf)))
    else:
        pad_xy = max(16, int(round(22 * card_sf)))
        sub_bottom = max(14, int(round(20 * card_sf)))
        sub_pad_v = max(9, int(round(12 * card_sf)))
        sub_pad_h = max(14, int(round(18 * card_sf)))
        hdr_fs = max(13, int(round(18 * card_sf)))
        ch_fs = max(14, int(round(19 * card_sf)))
        cap_fs = max(17, int(round(23 * card_sf)))
        sec_cap_fs = max(12, int(round(16 * card_sf)))
        kicker_fs = max(19, int(round(27 * card_sf)))
        title_fs = max(32, int(round(50 * card_sf)))
        sub_t_fs = max(15, int(round(21 * card_sf)))
        sub_max_lr = pad_xy

    border_w = max(1, int(round(1.5 * min(1.3, max(0.9, h_sf)))))

    return f"""<!DOCTYPE html>
<html lang="{html_lang}"><head><meta charset="utf-8"/>
<link href="https://fonts.googleapis.com/css2?family=Kantumruy+Pro:wght@600;700&family=Noto+Sans+Khmer:wght@500;700;800&family=Noto+Sans:wght@500;700;800&display=swap" rel="stylesheet"/>
<style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:{font_stack};}}
html,body{{width:{width}px;height:{height}px;overflow:hidden;background:#090b10;position:relative;}}
#bg-wrap{{position:absolute;inset:0;transform-origin:center center;will-change:transform;}}
#bg-img{{width:100%;height:100%;object-fit:cover;display:block;}}
.vignette{{position:absolute;inset:0;background:linear-gradient(180deg,rgba(8,10,15,0.34) 0%,rgba(8,10,15,0.03) 34%,rgba(8,10,15,0.06) 72%,rgba(8,10,15,0.44) 100%);pointer-events:none;}}

/* Top-Left Documentary Header & Chapter Pill (leaves safe space for top-right logo) */
.top-stack{{position:absolute;top:{pad_xy}px;left:{pad_xy}px;max-width:78%;display:flex;flex-direction:column;align-items:flex-start;gap:{max(6, int(round(9 * min(1.3, h_sf))))}px;z-index:10;}}
.doc-pill{{background:rgba(12,15,22,0.82);border:{border_w}px solid #d97706;border-radius:{max(7, int(round(9 * min(1.3, h_sf))))}px;padding:{max(5, int(round(8 * min(1.3, h_sf))))}px {max(11, int(round(16 * min(1.3, h_sf))))}px;box-shadow:0 5px 18px rgba(0,0,0,0.48);backdrop-filter:blur(4px);}}
.hdr-text{{color:#facc15;font-size:{hdr_fs}px;font-weight:700;letter-spacing:0.2px;text-shadow:0 2px 4px rgba(0,0,0,0.85);}}
.ch-row{{display:flex;align-items:center;flex-wrap:wrap;gap:{max(5, int(round(8 * min(1.3, h_sf))))}px;font-size:{ch_fs}px;font-weight:700;line-height:1.38;}}
.ch-num{{color:#facc15;white-space:nowrap;}}
.ch-name{{color:#ffffff;text-wrap:balance;}}

/* Center Intro / Outro Title Card */
#center-card{{position:absolute;left:{max(22, int(round(56 * h_sf)))}px;right:{max(22, int(round(56 * h_sf)))}px;top:50%;transform:translateY(-50%);background:rgba(12,15,22,0.84);border:{border_w}px solid #d97706;border-radius:{max(11, int(round(14 * min(1.3, h_sf))))}px;padding:{max(20, int(round(32 * min(1.3, h_sf))))}px {max(18, int(round(28 * min(1.3, h_sf))))}px;text-align:center;box-shadow:0 16px 46px rgba(0,0,0,0.72);backdrop-filter:blur(6px);z-index:12;display:none;}}
.card-kicker{{color:#ffffff;font-size:{kicker_fs}px;font-weight:700;line-height:1.45;margin-bottom:{max(5, int(round(8 * min(1.3, h_sf))))}px;text-shadow:0 2px 6px rgba(0,0,0,0.9);text-wrap:balance;}}
.card-title{{color:#f59e0b;font-size:{title_fs}px;font-weight:800;line-height:1.32;margin-bottom:{max(6, int(round(10 * min(1.3, h_sf))))}px;text-shadow:0 4px 14px rgba(0,0,0,0.95);text-wrap:balance;}}
.card-sub{{color:#ffffff;font-size:{sub_t_fs}px;font-weight:700;line-height:1.4;opacity:0.95;text-wrap:balance;}}

/* Sleek Compact Bottom Subtitle Box (keeps photography unobstructed & prevents orphan words!) */
#sub-box{{position:absolute;left:{max(18, pad_xy)}px;right:{max(18, pad_xy)}px;bottom:{max(28, sub_bottom + 14)}px;background:rgba(12,15,22,0.88);border:{border_w}px solid rgba(217,119,6,0.95);border-radius:{max(10, int(round(12 * min(1.3, h_sf))))}px;padding:{sub_pad_v}px {sub_pad_h}px;text-align:center;box-shadow:0 10px 28px rgba(0,0,0,0.65);z-index:11;}}
.cap-main{{color:#ffffff;font-size:{cap_fs}px;font-weight:700;line-height:1.46;text-shadow:0 1px 4px rgba(0,0,0,0.92);text-wrap:balance;}}
.cap-sec{{color:#fde68a;font-size:{sec_cap_fs}px;font-weight:600;line-height:1.34;margin-top:{max(2, int(round(4 * min(1.3, h_sf))))}px;opacity:0.92;text-wrap:balance;}}
</style></head>
<body>
  <div id="bg-wrap">{bg_html}</div>
  <div class="vignette"></div>

  <div class="top-stack">
    <div class="doc-pill"><div class="hdr-text">{_html.escape(header_tag)}</div></div>
    <div id="chapter-pill" class="doc-pill">
      <div class="ch-row"><span class="ch-num">{ch_prefix}</span><span class="ch-name">{_html.escape(ch_title)}</span></div>
    </div>
  </div>

  <div id="center-card">
    <div id="card-kicker" class="card-kicker">{_html.escape(kicker_txt)}</div>
    <div id="card-title" class="card-title">{_html.escape(main_title)}</div>
    <div id="card-sub" class="card-sub">{_html.escape(sub_title)}</div>
  </div>

  <div id="sub-box" style="display:{'block' if enable_subtitle else 'none'};">
    <div id="cap-main" class="cap-main"></div>
    <div id="cap-sec" class="cap-sec" style="display:{'block' if sec_pages else 'none'};"></div>
  </div>

<script>
const SCENE_IDX = {scene_idx};
const IS_LAST_SCENE = {"true" if is_last_scene else "false"};
const MAIN_PAGES = {json.dumps(main_pages, ensure_ascii=False)};
const SEC_PAGES = {json.dumps(sec_pages, ensure_ascii=False)};
const SHOW_SUB = {"true" if enable_subtitle else "false"};
const DIR_SIGN = (SCENE_IDX % 2 === 0) ? 1 : -1;
const INTRO_KICKER = {json.dumps(kicker_txt, ensure_ascii=False)};
const INTRO_SUB = {json.dumps(sub_title, ensure_ascii=False)};
const OUTRO_KICKER = {json.dumps(outro_kicker, ensure_ascii=False)};
const OUTRO_SUB = {json.dumps(outro_sub, ensure_ascii=False)};

window.setDocFrame = function(f, totalFrames) {{
  const prog = totalFrames > 1 ? (f / (totalFrames - 1)) : 0;
  const t = f / 16.0;
  const totalDur = totalFrames / 16.0;
  const remT = totalDur - t;

  // Serene documentary Ken Burns zoom & gentle pan
  const z = 1.01 + prog * 0.065;
  const tx = (DIR_SIGN * (prog - 0.5) * 22).toFixed(2);
  const ty = ((prog - 0.5) * -12).toFixed(2);
  const bg = document.getElementById("bg-wrap");
  if (bg) bg.style.transform = `translate(${{tx}}px, ${{ty}}px) scale(${{z.toFixed(4)}})`;

  const cardEl = document.getElementById("center-card");
  const chEl = document.getElementById("chapter-pill");
  const subEl = document.getElementById("sub-box");

  // 1) Scene 0 Opening Intro Card (first 3.2s)
  if (SCENE_IDX === 0 && t < 3.2) {{
    const fade = t > 2.7 ? Math.max(0, 1 - (t - 2.7) / 0.5) : 1;
    if (cardEl) {{
      document.getElementById("card-kicker").textContent = INTRO_KICKER;
      document.getElementById("card-sub").textContent = INTRO_SUB;
      cardEl.style.display = "block";
      cardEl.style.opacity = fade.toFixed(2);
    }}
    if (chEl) chEl.style.display = "none";
    if (subEl && SHOW_SUB) subEl.style.display = "none";
    return;
  }}

  // 2) Final Scene Closing Outro Card (last 3.8s)
  if (IS_LAST_SCENE && totalDur > 7.5 && remT < 3.8) {{
    const fadeIn = Math.min(1, (3.8 - remT) / 0.45);
    if (cardEl) {{
      document.getElementById("card-kicker").textContent = OUTRO_KICKER;
      document.getElementById("card-sub").textContent = OUTRO_SUB;
      cardEl.style.display = "block";
      cardEl.style.opacity = fadeIn.toFixed(2);
    }}
    if (chEl) chEl.style.display = "none";
    if (subEl && SHOW_SUB) subEl.style.display = "none";
    return;
  }}

  // 3) Normal Chapter State: Chapter Pill + Subtitle Box with smooth fade-out in last 1.0s
  if (cardEl) cardEl.style.display = "none";
  if (chEl) {{
    chEl.style.display = "inline-block";
    chEl.style.opacity = "1";
  }}

  if (subEl && SHOW_SUB) {{
    const activeStart = (SCENE_IDX === 0) ? 3.2 : 0.0;
    const activeEnd = IS_LAST_SCENE ? Math.max(activeStart + 1.0, totalDur - 3.8) : Math.max(activeStart + 1.0, totalDur - 1.0);
    if (t >= activeEnd) {{
      subEl.style.display = "none";
    }} else {{
      const fadeInSub = Math.min(1, (t - activeStart) / 0.35);
      const fadeOutSub = Math.min(1, (activeEnd - t) / 0.35);
      subEl.style.display = "block";
      subEl.style.opacity = Math.max(0, Math.min(fadeInSub, fadeOutSub)).toFixed(2);

      if (MAIN_PAGES.length > 0) {{
        const subProg = Math.max(0, Math.min(0.9999, (t - activeStart) / Math.max(0.2, activeEnd - activeStart)));
        const pIdx = Math.min(MAIN_PAGES.length - 1, Math.floor(subProg * MAIN_PAGES.length));
        const mEl = document.getElementById("cap-main");
        if (mEl && mEl.textContent !== MAIN_PAGES[pIdx]) mEl.textContent = MAIN_PAGES[pIdx];
        if (SEC_PAGES.length > 0) {{
          const sIdx = Math.min(SEC_PAGES.length - 1, Math.floor(subProg * SEC_PAGES.length));
          const sEl = document.getElementById("cap-sec");
          if (sEl && sEl.textContent !== SEC_PAGES[sIdx]) sEl.textContent = SEC_PAGES[sIdx];
        }}
      }}
    }}
  }}
}};
</script>
</body></html>"""


def render_history_doc_scene(
    audio_path: str,
    out_path: str,
    duration: float,
    width: int,
    height: int,
    scene: dict,
    scene_idx: int,
    total_scenes: int,
    topic: str,
    language: str = "km",
    enable_subtitle: bool = True,
    enable_dual_subtitle: bool = True,
    logo_path: Optional[str] = None,
    logo_position: str = "top-right",
    bg_img_path: Optional[str] = None,
) -> bool:
    proc = None
    try:
        from playwright.sync_api import sync_playwright
        fps = 16
        total_frames = max(1, int(math.ceil(duration * fps)))
        bg_b64 = base64.b64encode(Path(bg_img_path).read_bytes()).decode("utf-8") if (bg_img_path and os.path.exists(bg_img_path)) else None
        html_str = _build_history_doc_html(
            width,
            height,
            scene,
            scene_idx,
            total_scenes,
            topic,
            language=language,
            enable_subtitle=enable_subtitle,
            enable_dual_subtitle=enable_dual_subtitle,
            bg_img_b64=bg_b64,
        )

        sf = max(width, height) / 1280.0
        has_logo = bool(logo_path and os.path.exists(logo_path))
        cmd = ["ffmpeg", "-y", "-f", "image2pipe", "-vcodec", "mjpeg", "-r", str(fps), "-i", "pipe:0", "-i", audio_path]
        if has_logo:
            cmd.extend(["-i", logo_path])
        mxy = max(16, int(round(26 * sf)))
        if has_logo:
            xy = {"top-right": f"W-w-{mxy}:{mxy}", "top-left": f"{mxy}:{mxy}", "bottom-right": f"W-w-{mxy}:H-h-{mxy}", "bottom-left": f"{mxy}:H-h-{mxy}"}.get(logo_position, f"W-w-{mxy}:{mxy}")
            cmd.extend(["-filter_complex", f"[0:v][2:v]overlay={xy}:eof_action=repeat[v]", "-map", "[v]"])
        else:
            cmd.extend(["-map", "0:v"])
        cmd.extend(["-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-t", str(duration), out_path])

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
            page = browser.new_page(viewport={"width": width, "height": height})
            page.set_content(html_str, wait_until="load")
            for f in range(total_frames):
                page.evaluate(f"window.setDocFrame({f}, {total_frames})")
                jpg_bytes = page.screenshot(type="jpeg", quality=95)
                if proc.stdin:
                    try:
                        proc.stdin.write(jpg_bytes)
                    except BrokenPipeError:
                        break
            browser.close()
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        _require_ffmpeg_output(proc, out_path, 5000)
        return True
    except Exception as e:
        print(f"[History Doc Render Error] {e}")
        traceback.print_exc()
        if proc and proc.poll() is None:
            proc.kill()
            proc.wait()
        print(f"[History Doc Fallback s={scene_idx}] rendering a still frame with Pillow/ffmpeg")
        return _render_history_doc_fallback(
            audio_path, out_path, duration, width, height, scene, scene_idx, topic,
            language=language, enable_subtitle=enable_subtitle, enable_dual_subtitle=enable_dual_subtitle,
            logo_path=logo_path, logo_position=logo_position, bg_img_path=bg_img_path,
        )


def _render_history_doc_fallback(
    audio_path: str,
    out_path: str,
    duration: float,
    width: int,
    height: int,
    scene: dict,
    scene_idx: int,
    topic: str,
    language: str = "km",
    enable_subtitle: bool = True,
    enable_dual_subtitle: bool = True,
    logo_path: Optional[str] = None,
    logo_position: str = "top-right",
    bg_img_path: Optional[str] = None,
) -> bool:
    """Documentary scene without a browser: Pillow draws the background, libass draws the (Khmer) text."""
    from PIL import Image, ImageDraw, ImageEnhance, ImageOps

    if bg_img_path and os.path.exists(bg_img_path):
        bg = ImageOps.fit(Image.open(bg_img_path).convert("RGB"), (width, height))
        bg = ImageEnhance.Brightness(bg).enhance(0.6)
    else:
        bg = Image.new("RGB", (width, height))
        draw = ImageDraw.Draw(bg)
        for y in range(height):
            t = y / height
            draw.line([(0, y), (width, y)], fill=(int(34 - 24 * t), int(24 - 14 * t), int(30 - 16 * t)))
        for y in (int(height * 0.28), int(height * 0.60)):
            draw.rectangle([int(width * 0.2), y, int(width * 0.8), y + 3], fill=(245, 158, 11))
    bg_png, ass_path = out_path + ".bg.png", out_path + ".ass"
    bg.save(bg_png)

    def clean(value) -> str:
        return re.sub(r"[{}\\\s]+", " ", str(value or "")).strip()

    def stamp(sec: float) -> str:
        cs = int(round(sec * 100))
        return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"

    place = re.sub(r"^(?:ប្រវត្តិ(?:សាស្ត្រ)?|history\s+of)\s*", "", clean(topic), flags=re.IGNORECASE) or clean(topic)
    if language == "en":
        main = scene.get("narration_en") or scene.get("narration") or scene.get("narration_km")
        second = scene.get("narration_km")
    else:
        main = scene.get("narration_km") or scene.get("narration")
        second = scene.get("narration_en")
    title = clean(scene.get("doc_main_title")) or place[:36]
    chapter = clean(scene.get("chapter_title"))
    unit = min(width, height)
    wide = width > height

    def style(name: str, size: int, colour: str, align: int, margin_v: int) -> str:
        return f"Style: {name},Noto Sans Khmer,{size},{colour},&H000000FF,&H00101010,&H80000000,1,0,0,0,100,100,0,0,1,2,1,{align},30,30,{margin_v},1"

    events = []

    def event(start: float, end: float, name: str, text: str) -> None:
        events.append(f"Dialogue: 0,{stamp(start)},{stamp(end)},{name},,0,0,0,,{text}")

    event(0, duration, "Title", title)
    if chapter:
        event(0, duration, "Chapter", chapter)
    if enable_subtitle:
        for text, name, limit in ((main, "Caption", 60 if wide else 34), (second if enable_dual_subtitle else "", "Second", 80 if wide else 44)):
            pages = _split_doc_caption_pages(clean(text), language=language, is_wide=wide, max_chars_override=limit) if clean(text) else []
            total = sum(len(p) for p in pages) or 1
            start = 0.0
            for page in pages:
                end = start + duration * len(page) / total
                event(start, end, name, clean(page))
                start = end

    ass = "\n".join(
        ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}", "", "[V4+ Styles]",
         "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
         style("Title", unit // 14, "&H000B9EF5", 5, 0),
         style("Chapter", unit // 28, "&H00FFFFFF", 8, height // 14),
         style("Caption", unit // 22, "&H00FFFFFF", 2, height // 8),
         style("Second", unit // 32, "&H008AE6FD", 2, height // 20),
         "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"] + events
    )
    Path(ass_path).write_text(ass, encoding="utf-8")

    cmd = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "16", "-i", bg_png, "-i", audio_path]
    graph = f"[0:v]ass={ass_path}[v]"
    if logo_path and os.path.exists(logo_path):
        cmd.extend(["-i", logo_path])
        x = "20" if logo_position.endswith("left") else "W-w-20"
        y = "20" if logo_position.startswith("top") else "H-h-20"
        graph = f"[0:v]ass={ass_path}[t];[t][2:v]overlay={x}:{y}[v]"
    cmd.extend(["-filter_complex", graph, "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast",
                "-tune", "stillimage", "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                "-t", str(duration), out_path])
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, err = proc.communicate(timeout=600)
    if proc.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(f"ffmpeg rc={proc.returncode}: {err.decode('utf-8', errors='ignore')[-300:]}")
    return True


def _build_map_explainer_html(
    width: int,
    height: int,
    scene: dict,
    scene_idx: int,
    total_scenes: int,
    topic: str,
    language: str = "km",
    enable_subtitle: bool = True,
    enable_dual_subtitle: bool = True,
    popup_img_b64: Optional[str] = None,
) -> str:
    import html as _html
    sf = max(width, height) / 1080.0
    is_wide = width > height

    try:
        lat = float(scene.get("lat", 12.5657))
        lng = float(scene.get("lng", 104.9910))
        zoom = int(scene.get("zoom", 13))
    except Exception:
        lat, lng, zoom = 12.5657, 104.9910, 13
    zoom = max(7, min(16, zoom))

    clean_t = re.sub(r"\s+", " ", (topic or "").strip()) or ("Cambodia" if language == "en" else "ប្រទេសកម្ពុជា")

    if language == "en":
        en_place = _english_place_from_scene(scene, clean_t, default_label="Cambodia Landmark")
        loc_label = _clean_en_overlay(str(scene.get("location_label") or ""), en_place[:32])
        dist_label = _clean_en_overlay(str(scene.get("distance_label") or ""), "Cambodia")
        year_badge = _clean_en_year_badge(str(scene.get("year_badge") or ""))
        src_label = _clean_en_overlay(str(scene.get("source_label") or ""), "Source: Geographic Archive")
        ch_title = _clean_en_overlay(str(scene.get("chapter_title") or ""), loc_label)
        _n_en = str(scene.get("narration_en") or "").strip()
        _n_raw = str(scene.get("narration") or "").strip()
        main_nar = _n_en if (_n_en and not _has_khmer(_n_en)) else (_n_raw if (_n_raw and not _has_khmer(_n_raw)) else (_n_en or _n_raw or str(scene.get("narration_km") or "").strip()))
        sec_nar = str(scene.get("narration_km") or "").strip() if enable_dual_subtitle else ""
        html_lang = "en"
        font_stack = "'Noto Sans','Kantumruy Pro','Noto Sans Khmer',sans-serif"
    else:
        loc_label = str(scene.get("location_label") or clean_t[:32]).strip()
        dist_label = str(scene.get("distance_label") or "ព្រះរាជាណាចក្រកម្ពុជា").strip()
        year_badge = str(scene.get("year_badge") or "បច្ចុប្បន្ន").strip()
        src_label = str(scene.get("source_label") or "ប្រភព៖ ឯកសារភូមិសាស្ត្រ").strip()
        ch_title = str(scene.get("chapter_title") or loc_label).strip()
        main_nar = str(scene.get("narration_km") or scene.get("narration") or "").strip()
        sec_nar = str(scene.get("narration_en") or "").strip() if enable_dual_subtitle else ""
        html_lang = "km"
        font_stack = "'Kantumruy Pro','Noto Sans Khmer','Noto Sans',sans-serif"

    main_pages = _split_doc_caption_pages(main_nar, language=language, is_wide=is_wide)
    sec_pages = _split_doc_caption_pages(sec_nar, language=("km" if language == "en" else "en"), is_wide=is_wide) if sec_nar else []

    # Show photo card on all scenes that have a photo (Scene 0 shows glowing route first, then photo pops in at 2.2s; other scenes pop in at 0.4s!)
    show_photo_popup = bool(popup_img_b64)

    pad = max(18, int(round(26 * sf)))
    fs_title = max(16, int(round(21 * sf)))
    fs_badge = max(13, int(round(16 * sf)))
    fs_pin = max(15, int(round(20 * sf)))
    fs_year = max(17, int(round(22 * sf)))
    fs_cap = max(21, int(round(28 * sf)))
    fs_sec = max(14, int(round(19 * sf)))
    card_w = "54%" if is_wide else "84%"
    card_h = max(200, int(round((305 if is_wide else 330) * sf)))

    # Dynamic glowing SVG route path coordinates (alternates entry direction per scene so it feels alive)
    route_paths = [
        "M -40,760 C 180,680 310,590 420,520 S 520,440 540,420",
        "M 1120,760 C 890,690 760,570 650,500 S 560,440 540,420",
        "M -40,260 C 160,310 300,360 410,395 S 510,415 540,420",
        "M 1120,240 C 880,290 740,350 640,390 S 565,415 540,420",
    ]
    r_path = route_paths[scene_idx % len(route_paths)]

    popup_card_html = ""
    if show_photo_popup:
        popup_card_html = f"""
  <div id="photo-popup-card">
    <div class="pp-top-pill">📸 {_html.escape(ch_title)}</div>
    <div class="pp-img-wrap">
      <img src="data:image/jpeg;base64,{popup_img_b64}" alt=""/>
      <div class="pp-loc-badge">📍 {_html.escape(loc_label)} • {_html.escape(dist_label)}</div>
    </div>
  </div>"""

    return f"""<!DOCTYPE html>
<html lang="{html_lang}"><head><meta charset="utf-8"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Kantumruy+Pro:wght@600;700;800&family=Noto+Sans+Khmer:wght@500;700;800&family=Noto+Sans:wght@500;700;800&display=swap" rel="stylesheet"/>
<style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:{font_stack};}}
html,body{{width:{width}px;height:{height}px;overflow:hidden;background:#0b1320;position:relative;}}
#map-stage{{position:absolute;inset:-8%;width:116%;height:116%;transform-origin:center center;will-change:transform;background:radial-gradient(circle at 50% 50%,#1b3a4b 0%,#0b1320 100%);}}
#map{{width:100%;height:100%;}}
.leaflet-control-container{{display:none !important;}}
.vignette{{position:absolute;inset:0;background:linear-gradient(180deg,rgba(7,12,22,0.48) 0%,rgba(7,12,22,0.04) 26%,rgba(7,12,22,0.08) 70%,rgba(7,12,22,0.74) 100%);pointer-events:none;z-index:400;}}

/* Animated Glowing Route Line & Target Zone SVG Layer (PhumiScope Style) */
#route-svg{{position:absolute;inset:0;width:100%;height:100%;z-index:430;pointer-events:none;}}

/* PhumiScope Navy-Blue Pill Badges */
.ps-pill{{background:rgba(13,34,68,0.92);border:2px solid #93c5fd;border-radius:999px;padding:{max(5,int(round(8*sf)))}px {max(14,int(round(20*sf)))}px;color:#ffffff;font-weight:800;box-shadow:0 6px 20px rgba(0,0,0,0.62),0 0 14px rgba(56,189,248,0.35);white-space:nowrap;}}

/* Glowing Target Pin & Concentric Radar */
#pin-overlay{{position:absolute;left:50%;top:42%;transform:translate(-50%,-50%);z-index:445;pointer-events:none;display:flex;flex-direction:column;align-items:center;}}
.radar-wrap{{position:relative;width:{max(115,int(round(160*sf)))}px;height:{max(115,int(round(160*sf)))}px;display:flex;align-items:center;justify-content:center;}}
.radar-ring-outer{{position:absolute;inset:0;border-radius:50%;border:2.5px solid rgba(56,189,248,0.75);box-shadow:0 0 26px rgba(56,189,248,0.75);}}
.radar-ring-mid{{position:absolute;inset:18%;border-radius:50%;border:2.5px solid rgba(250,204,21,0.85);background:rgba(56,189,248,0.14);box-shadow:0 0 20px rgba(250,204,21,0.55);}}
.radar-dot{{width:{max(16,int(round(20*sf)))}px;height:{max(16,int(round(20*sf)))}px;border-radius:50%;background:#ffffff;border:4px solid #38bdf8;box-shadow:0 0 18px #38bdf8,0 0 28px #facc15;z-index:2;}}
.pin-tag{{margin-bottom:{max(8,int(round(12*sf)))}px;font-size:{fs_pin}px;}}
.pin-dist{{margin-top:{max(8,int(round(12*sf)))}px;font-size:{fs_badge}px;border-color:#facc15;color:#fef08a;}}

/* Clean PhumiScope White-Bordered Photo Card */
#photo-popup-card{{position:absolute;left:50%;top:{47 if is_wide else 48}%;transform:translate(-50%,-50%) scale(0.90);width:{card_w};z-index:480;opacity:0;will-change:transform,opacity;display:flex;flex-direction:column;align-items:center;}}
.pp-top-pill{{background:rgba(13,34,68,0.95);border:2px solid #93c5fd;border-radius:999px;padding:{max(5,int(round(7*sf)))}px {max(16,int(round(24*sf)))}px;color:#ffffff;font-size:{fs_title}px;font-weight:800;margin-bottom:-{max(12,int(round(16*sf)))}px;z-index:2;box-shadow:0 6px 18px rgba(0,0,0,0.65);max-width:92%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
.pp-img-wrap{{position:relative;width:100%;height:{card_h}px;border-radius:{max(14,int(round(18*sf)))}px;overflow:hidden;border:{max(3,int(round(4*sf)))}px solid #f8fafc;box-shadow:0 20px 52px rgba(0,0,0,0.85),0 0 28px rgba(56,189,248,0.32);background:#090d16;}}
.pp-img-wrap img{{width:100%;height:100%;object-fit:cover;display:block;}}
.pp-loc-badge{{position:absolute;left:12px;bottom:12px;background:rgba(13,34,68,0.88);border:1.5px solid #93c5fd;border-radius:999px;padding:4px 12px;color:#ffffff;font-size:{fs_badge}px;font-weight:700;}}

/* Top HUD */
.top-hud{{position:absolute;top:{pad}px;left:{pad}px;right:{pad}px;display:flex;justify-content:space-between;align-items:center;gap:12px;z-index:500;}}
.hud-pill{{font-size:{fs_title}px;}}
.hud-pill span{{color:#facc15;}}
.src-pill{{background:rgba(10,16,28,0.78);border:1px solid rgba(147,197,253,0.6);border-radius:999px;padding:{max(4,int(round(6*sf)))}px {max(10,int(round(14*sf)))}px;color:#e0f2fe;font-size:{fs_badge}px;font-weight:600;white-space:nowrap;}}

/* Timeline Year Bar */
.timeline-bar{{position:absolute;left:{pad}px;right:{pad}px;bottom:{max(115,int(round(146*sf)))}px;z-index:500;display:flex;align-items:center;gap:12px;}}
.year-pill{{background:linear-gradient(135deg,#facc15,#d97706);color:#0f172a;font-size:{fs_year}px;font-weight:800;padding:{max(5,int(round(7*sf)))}px {max(14,int(round(20*sf)))}px;border-radius:999px;white-space:nowrap;box-shadow:0 6px 20px rgba(234,179,8,0.45);}}
.tl-track{{flex:1;height:{max(6,int(round(8*sf)))}px;background:rgba(255,255,255,0.22);border-radius:999px;overflow:hidden;}}
.tl-fill{{height:100%;width:{int(((scene_idx+1)/max(1,total_scenes))*100)}%;background:linear-gradient(90deg,#38bdf8,#facc15);border-radius:999px;}}

/* Clean Floating PhumiScope Subtitle */
#sub-box{{position:absolute;left:{pad}px;right:{pad}px;bottom:{pad}px;padding:{max(8,int(round(10*sf)))}px {max(14,int(round(18*sf)))}px;text-align:center;z-index:510;}}
.cap-main{{color:#ffffff;font-size:{fs_cap}px;font-weight:800;line-height:1.5;text-shadow:0 3px 8px rgba(0,0,0,0.98),0 0 14px rgba(0,0,0,0.95);}}
.cap-sec{{color:#fde68a;font-size:{fs_sec}px;font-weight:700;line-height:1.4;margin-top:4px;text-shadow:0 2px 6px rgba(0,0,0,0.95);}}
</style></head>
<body>
  <div id="map-stage"><div id="map"></div></div>
  <div class="vignette"></div>

  <!-- Glowing Animated Route Line & Target Area Outline -->
  <svg id="route-svg" viewBox="0 0 1080 1000" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <filter id="neonGold" x="-30%" y="-30%" width="160%" height="160%">
        <feGaussianBlur stdDeviation="7" result="blur"/>
        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
      <filter id="neonCyan" x="-30%" y="-30%" width="160%" height="160%">
        <feGaussianBlur stdDeviation="6" result="blur"/>
        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
    </defs>
    <!-- Glowing Target Region Polygon (PhumiScope style highlighted zone) -->
    <polygon id="target-zone" points="455,370 535,340 625,375 640,455 575,500 475,490 435,430"
      fill="rgba(250,204,21,0.18)" stroke="#facc15" stroke-width="4.5" stroke-linejoin="round" filter="url(#neonGold)" opacity="0"/>
    <!-- Animated Glowing Fire/Gold Route Line leading to target -->
    <path id="route-glow" d="{r_path}" fill="none" stroke="#facc15" stroke-width="11" stroke-linecap="round" filter="url(#neonGold)" opacity="0.85"/>
    <path id="route-core" d="{r_path}" fill="none" stroke="#fef9c3" stroke-width="4.5" stroke-linecap="round"/>
    <!-- Moving Glowing Spark Head -->
    <circle id="route-spark" cx="540" cy="420" r="11" fill="#ffffff" stroke="#facc15" stroke-width="5" filter="url(#neonGold)" opacity="0"/>
  </svg>

  <div class="top-hud">
    <div class="ps-pill hud-pill">🗺️ <span>{_html.escape(loc_label)}</span></div>
    <div class="src-pill">{_html.escape(src_label)}</div>
  </div>

  <div id="pin-overlay">
    <div class="ps-pill pin-tag">📍 {_html.escape(loc_label)}</div>
    <div id="radar-wrap" class="radar-wrap">
      <div id="radar-outer" class="radar-ring-outer"></div>
      <div id="radar-mid" class="radar-ring-mid"></div>
      <div class="radar-dot"></div>
    </div>
    <div class="ps-pill pin-dist">📏 {_html.escape(dist_label)}</div>
  </div>

  {popup_card_html}

  <div class="timeline-bar">
    <div class="year-pill">📅 {_html.escape(year_badge)}</div>
    <div class="tl-track"><div class="tl-fill"></div></div>
  </div>

  <div id="sub-box" style="display:{'block' if enable_subtitle else 'none'};">
    <div id="cap-main" class="cap-main"></div>
    <div id="cap-sec" class="cap-sec" style="display:{'block' if sec_pages else 'none'};"></div>
  </div>

<script>
const MAIN_PAGES = {json.dumps(main_pages, ensure_ascii=False)};
const SEC_PAGES = {json.dumps(sec_pages, ensure_ascii=False)};
const SHOW_SUB = {"true" if enable_subtitle else "false"};
const SCENE_IDX = {scene_idx};
const DIR_SIGN = (SCENE_IDX % 2 === 0) ? 1 : -1;

try {{
  const map = L.map('map', {{zoomControl:false, attributionControl:false, fadeAnimation:false}}).setView([{lat:.5f}, {lng:.5f}], {zoom});
  L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{maxZoom:18}}).addTo(map);
  L.tileLayer('https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{{z}}/{{y}}/{{x}}', {{maxZoom:18, opacity:0.85}}).addTo(map);
}} catch(e) {{}}

const routeGlow = document.getElementById("route-glow");
const routeCore = document.getElementById("route-core");
const routeSpark = document.getElementById("route-spark");
const targetZone = document.getElementById("target-zone");
let pathLen = 1000;
try {{
  if (routeCore) {{
    pathLen = routeCore.getTotalLength() || 1000;
    routeGlow.style.strokeDasharray = pathLen;
    routeCore.style.strokeDasharray = pathLen;
  }}
}} catch(e) {{}}

window.setMapFrame = function(f, totalFrames) {{
  const prog = totalFrames > 1 ? (f / (totalFrames - 1)) : 0;
  const t = f / 16.0;

  // 1. Smooth 2.5D Satellite Map Tilt + Slow Cinematic Zoom & Drift
  const z = 1.02 + prog * 0.11;
  const tx = (DIR_SIGN * (prog - 0.5) * 26).toFixed(2);
  const ty = ((prog - 0.5) * -14).toFixed(2);
  const stage = document.getElementById("map-stage");
  if (stage) {{
    stage.style.transform = `perspective(1100px) rotateX(18deg) translate(${{tx}}px, ${{ty}}px) scale(${{z.toFixed(4)}})`;
  }}

  // 2. Animated Glowing Route Line drawing into the target (0.0s -> 1.8s)
  const drawProg = Math.max(0, Math.min(1, t / 1.8));
  const easeDraw = 1 - Math.pow(1 - drawProg, 3);
  const dashOff = (pathLen * (1 - easeDraw)).toFixed(1);
  if (routeGlow) routeGlow.style.strokeDashoffset = dashOff;
  if (routeCore) routeCore.style.strokeDashoffset = dashOff;
  if (routeSpark && routeCore) {{
    try {{
      const pt = routeCore.getPointAtLength(pathLen * easeDraw);
      routeSpark.setAttribute("cx", pt.x.toFixed(1));
      routeSpark.setAttribute("cy", pt.y.toFixed(1));
      routeSpark.setAttribute("opacity", drawProg < 0.99 ? "1" : (0.5 + 0.5 * Math.sin(f * 0.4)).toFixed(2));
    }} catch(e) {{}}
  }}
  if (targetZone) {{
    const zOp = Math.max(0, Math.min(1, (t - 0.9) / 0.7));
    targetZone.setAttribute("opacity", (zOp * (0.75 + 0.25 * Math.sin(f * 0.25))).toFixed(2));
  }}

  // 3. Radar pulse
  const rOut = document.getElementById("radar-outer");
  if (rOut) {{
    const p1 = 0.92 + 0.18 * ((f % 24) / 24);
    rOut.style.transform = `scale(${{p1.toFixed(3)}})`;
    rOut.style.opacity = (1 - (f % 24) / 24).toFixed(2);
  }}

  // 4. Photo Popup Card (Scene 0 waits 2.1s so viewer sees glowing route first; other scenes pop in at 1.2s)
  const pop = document.getElementById("photo-popup-card");
  const pinEl = document.getElementById("pin-overlay");
  if (pop) {{
    const popStart = (SCENE_IDX === 0) ? 2.1 : 1.1;
    const popProg = Math.max(0, Math.min(1, (t - popStart) / 0.5));
    const ease = 1 - Math.pow(1 - popProg, 3);
    const sc = 0.88 + ease * 0.12;
    pop.style.opacity = ease.toFixed(3);
    pop.style.transform = `translate(-50%, -50%) scale(${{sc.toFixed(4)}})`;
    if (pinEl) pinEl.style.opacity = (1.0 - ease * 0.65).toFixed(2);
  }}

  // 5. Subtitle pages
  if (SHOW_SUB && MAIN_PAGES.length > 0) {{
    const pIdx = Math.min(MAIN_PAGES.length - 1, Math.floor(prog * MAIN_PAGES.length));
    const mEl = document.getElementById("cap-main");
    if (mEl && mEl.textContent !== MAIN_PAGES[pIdx]) mEl.textContent = MAIN_PAGES[pIdx];
    if (SEC_PAGES.length > 0) {{
      const sIdx = Math.min(SEC_PAGES.length - 1, Math.floor(prog * SEC_PAGES.length));
      const sEl = document.getElementById("cap-sec");
      if (sEl && sEl.textContent !== SEC_PAGES[sIdx]) sEl.textContent = SEC_PAGES[sIdx];
    }}
  }}
}};
</script>
</body></html>"""


def render_map_explainer_scene(
    audio_path: str,
    out_path: str,
    duration: float,
    width: int,
    height: int,
    scene: dict,
    scene_idx: int,
    total_scenes: int,
    topic: str,
    language: str = "km",
    enable_subtitle: bool = True,
    enable_dual_subtitle: bool = True,
    logo_path: Optional[str] = None,
    logo_position: str = "top-right",
    bg_img_path: Optional[str] = None,
) -> bool:
    try:
        from playwright.sync_api import sync_playwright
        fps = 16
        total_frames = max(1, int(math.ceil(duration * fps)))
        popup_b64 = base64.b64encode(Path(bg_img_path).read_bytes()).decode("utf-8") if (bg_img_path and os.path.exists(bg_img_path)) else None
        html_str = _build_map_explainer_html(
            width,
            height,
            scene,
            scene_idx,
            total_scenes,
            topic,
            language=language,
            enable_subtitle=enable_subtitle,
            enable_dual_subtitle=enable_dual_subtitle,
            popup_img_b64=popup_b64,
        )

        sf = max(width, height) / 1280.0
        has_logo = bool(logo_path and os.path.exists(logo_path))
        cmd = ["ffmpeg", "-y", "-f", "image2pipe", "-vcodec", "mjpeg", "-r", str(fps), "-i", "pipe:0", "-i", audio_path]
        if has_logo:
            cmd.extend(["-i", logo_path])
        mxy = max(16, int(round(26 * sf)))
        if has_logo:
            xy = {"top-right": f"W-w-{mxy}:{mxy}", "top-left": f"{mxy}:{mxy}", "bottom-right": f"W-w-{mxy}:H-h-{mxy}", "bottom-left": f"{mxy}:H-h-{mxy}"}.get(logo_position, f"W-w-{mxy}:{mxy}")
            cmd.extend(["-filter_complex", f"[0:v][2:v]overlay={xy}:eof_action=repeat[v]", "-map", "[v]"])
        else:
            cmd.extend(["-map", "0:v"])
        cmd.extend(["-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-t", str(duration), out_path])

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
            page = browser.new_page(viewport={"width": width, "height": height})
            try:
                page.set_content(html_str, wait_until="networkidle", timeout=20000)
                page.wait_for_timeout(1000)
            except Exception:
                page.set_content(html_str, wait_until="load", timeout=15000)
                page.wait_for_timeout(1800)
            for f in range(total_frames):
                page.evaluate(f"window.setMapFrame({f}, {total_frames})")
                jpg_bytes = page.screenshot(type="jpeg", quality=94)
                if proc.stdin:
                    try:
                        proc.stdin.write(jpg_bytes)
                    except BrokenPipeError:
                        break
            browser.close()
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        _require_ffmpeg_output(proc, out_path, 5000)
        return True
    except Exception as e:
        print(f"[Map Explainer Render Error] {e}")
        traceback.print_exc()
        raise


def _is_suspect_graphic_or_false_color(pil_im) -> bool:
    # Fast low-res pixel check rejecting white-background infographics/posters & pink/purple false-color Landsat satellite images
    try:
        import numpy as np
        small = pil_im.resize((96, 96))
        arr = np.asarray(small, dtype=np.int16)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        # 1) Reject mostly pure-white slide/poster/infographic graphics (> 55% near-pure white)
        white_frac = float(np.mean((r > 244) & (g > 244) & (b > 244)))
        if white_frac > 0.55:
            print(f"[Photo Reject] white-background graphic frac={white_frac:.2f}")
            return True
        # 2) Reject false-color pink/magenta/purple satellite images (strong R + strong B with suppressed G)
        magenta_frac = float(np.mean((r > 120) & (b > 110) & (g < (0.65 * r)) & (g < (0.65 * b))))
        if magenta_frac > 0.22:
            print(f"[Photo Reject] false-color magenta/purple frac={magenta_frac:.2f}")
            return True
    except Exception:
        pass
    return False


def _save_valid_image_bytes(raw_bytes: bytes, out_path: str, width: int, height: int, polish_photo: bool = False, strict_photo_check: bool = False) -> bool:
    from PIL import Image, ImageEnhance
    try:
        if not raw_bytes or len(raw_bytes) < 4000:
            return False
        raw_im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        src_w, src_h = raw_im.size
        min_w, min_h = (420, 280) if strict_photo_check else (200, 200)
        if src_w < min_w or src_h < min_h:
            return False
        src_ar = src_w / float(max(1, src_h))
        if strict_photo_check and (src_ar < 0.42 or src_ar > 2.6):
            return False
        if strict_photo_check and _is_suspect_graphic_or_false_color(raw_im):
            return False
        # Center-crop to target aspect ratio before resizing so images never stretch/distort
        target_ar = width / float(max(1, height))
        if abs(src_ar - target_ar) > 0.04:
            if src_ar > target_ar:
                new_w = int(round(src_h * target_ar))
                left = max(0, (src_w - new_w) // 2)
                raw_im = raw_im.crop((left, 0, left + new_w, src_h))
            else:
                new_h = int(round(src_w / target_ar))
                top = max(0, (src_h - new_h) // 2)
                raw_im = raw_im.crop((0, top, src_w, top + new_h))
        im_out = raw_im.resize((width, height), Image.Resampling.LANCZOS)
        if polish_photo:
            im_out = ImageEnhance.Sharpness(im_out).enhance(1.18)
            im_out = ImageEnhance.Contrast(im_out).enhance(1.06)
            im_out = ImageEnhance.Color(im_out).enhance(1.07)
        im_out.save(out_path, "JPEG", quality=96)
        return os.path.exists(out_path) and os.path.getsize(out_path) > 4000
    except Exception:
        return False


def _generate_gemini_image_sync(gemini_api_key: str, prompt: str, out_path: str, width: int, height: int, aspect_ratio_str: str) -> bool:
    if not gemini_api_key or not gemini_api_key.strip():
        return False
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=gemini_api_key.strip())

        # 1. Try Gemini native image generation models (gemini-2.5-flash-image / gemini-2.0-flash-exp-image-generation)
        gem_img_models = ["gemini-2.5-flash-image", "gemini-2.0-flash-exp-image-generation"]
        try:
            for m in client.models.list():
                mid = (getattr(m, "name", "") or "").split("/")[-1]
                if "image" in mid.lower() and "gemini" in mid.lower() and mid not in gem_img_models:
                    gem_img_models.append(mid)
        except Exception:
            pass

        for m_name in gem_img_models[:3]:
            try:
                cfg_kwargs = {"response_modalities": ["IMAGE"]}
                try:
                    cfg_kwargs["image_config"] = types.ImageConfig(aspect_ratio=aspect_ratio_str)
                except Exception:
                    pass
                res = client.models.generate_content(
                    model=m_name,
                    contents=[prompt[:650]],
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                candidates = getattr(res, "candidates", None) or []
                for cand in candidates:
                    parts = getattr(getattr(cand, "content", None), "parts", None) or []
                    for part in parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            raw = inline.data
                            if isinstance(raw, str):
                                raw = base64.b64decode(raw)
                            if _save_valid_image_bytes(raw, out_path, width, height):
                                return True
            except Exception as e:
                print(f"[Gemini Image {m_name}] {str(e)[:180]}")

        # 2. Try Google Imagen 3 models
        for im_model in ["imagen-3.0-generate-002", "imagen-3.0-fast-generate-001"]:
            try:
                res = client.models.generate_images(
                    model=im_model,
                    prompt=prompt[:480],
                    config=types.GenerateImagesConfig(
                        number_of_images=1,
                        aspect_ratio=aspect_ratio_str,
                        output_mime_type="image/jpeg",
                    ),
                )
                gen_imgs = getattr(res, "generated_images", None) or []
                for gi in gen_imgs:
                    im_obj = getattr(gi, "image", None)
                    raw = getattr(im_obj, "image_bytes", None)
                    if isinstance(raw, str):
                        raw = base64.b64decode(raw)
                    if raw and _save_valid_image_bytes(raw, out_path, width, height):
                        return True
            except Exception as e:
                print(f"[Imagen {im_model}] {str(e)[:180]}")
    except Exception as e:
        print(f"[Gemini Image Wrapper Error] {str(e)[:180]}")
    return False


_WIKI_URL_CACHE: dict[str, list[dict]] = {}
_WIKI_LOCKS: dict[int, asyncio.Lock] = {}


def _get_wiki_lock() -> asyncio.Lock:
    # Bind lock strictly to the currently running event loop (safe across Modal warm containers & asyncio.run calls)
    loop = asyncio.get_running_loop()
    lid = id(loop)
    lk = _WIKI_LOCKS.get(lid)
    if lk is None:
        if len(_WIKI_LOCKS) > 16:
            _WIKI_LOCKS.clear()
        lk = asyncio.Lock()
        _WIKI_LOCKS[lid] = lk
    return lk


_DOC_BAD_WORDS = (
    "map", "flag", "logo", "icon", "diagram", "chart", "coat_of_arms", "coat-of-arms",
    "textile", "carpet", "mat", "silk", "stamp", "coin", "signature",
    "svg", "seal", "emblem", "locator", "location_map", "commons-logo",
    "wikimedia-logo", "wikidata-logo", "wikipedia-logo", "edit-clear",
    "disambig", "ambox", "stub", "blank", "placeholder", "portal",
    "poster", "infographic", "illustration", "vector", "cartoon", "clipart",
    "comic", "flyer", "banner", "graphic", "slide", "presentation", "brochure",
    "wallpaper", "meme", "landsat", "false-color", "false_color", "sentinel",
    "radar", "infrared", "topographic", "ndvi", "blueprint", "cross-section",
    "floorplan", "screenshot", "sketch", "drawing", "painting", "lithograph",
    "watercolor", "cgi", "plaque", "ticket", "book_cover", "book-cover",
    "advertisement", "diagramme", "karte", "carte", "mapa",
    "suit", "suits", "shirt", "shirts", "pants", "trousers", "dress", "skirt",
    "jacket", "coat", "fashion", "apparel", "clothing", "garment", "outfit",
    "mannequin", "wardrobe", "store", "shop", "boutique",
)

_DOC_BAD_PHRASES = (
    "false color", "false-color", "satellite image", "satellite view", "radar image",
    "landsat", "future of work", "mental health", "youth speak", "artist impression",
    "artist's impression", "aerial radar", "site plan", "ground plan", "cross section",
    "location map", "elevation map", "distribution map", "book cover", "title card",
    "powerpoint", "presentation slide", "stock vector",
)

_GENERIC_PLACE_WORDS = {
    "cambodia", "khmer", "angkor", "siem", "reap", "battambang", "kampot", "kep",
    "takeo", "phnom", "penh", "province", "district", "temple", "mountain", "lake",
    "river", "waterfall", "forest", "nature", "landscape", "national", "park",
    "island", "beach", "old", "new", "ancient", "modern", "history", "historical",
    "heritage", "culture", "cultural", "tourism", "tourist", "local", "life",
    "water", "reservoir", "dam", "bridge", "road", "city", "town", "village",
    "view", "sunrise", "sunset", "photo", "photography", "aerial", "the", "of",
    "in", "and", "at", "near", "former", "residence", "hall", "hotel", "station",
    "hill", "palace", "wat", "pagoda", "statue", "ruins", "ruin", "relief", "bas",
}


def _is_valid_photo_url(
    u: str,
    title: str = "",
    bad_words: tuple = (),
    caption: str = "",
    bad_phrases: tuple = (),
    exclude_phrases: tuple = (),
) -> bool:
    if not u or not isinstance(u, str):
        return False
    u_norm = ("https:" + u) if u.startswith("//") else u
    if not u_norm.startswith(("http://", "https://")):
        return False
    parsed = urllib.parse.urlparse(u_norm)
    path_low = (parsed.path or "").lower()
    is_openverse_thumb = ("api.openverse.org" in (parsed.netloc or "").lower() and "/thumb" in path_low)
    if not is_openverse_thumb and not path_low.endswith((".jpg", ".jpeg", ".png", ".webp")):
        return False
    filename = urllib.parse.unquote(path_low.rsplit("/", 1)[-1])
    check_txt = f"{filename} {(title or '').lower()} {(caption or '').lower()}"
    tokens = set(re.split(r"[^a-z0-9]+", check_txt))
    if bad_words:
        for bad in bad_words:
            if "_" in bad or "-" in bad:
                if bad in check_txt:
                    return False
            else:
                if bad in tokens:
                    return False
    if bad_phrases:
        for ph in bad_phrases:
            if ph and ph in check_txt:
                return False
    if exclude_phrases:
        norm_check = re.sub(r"[^a-z0-9]+", " ", check_txt)
        for ex in exclude_phrases:
            ex_norm = re.sub(r"[^a-z0-9]+", " ", (ex or "").lower()).strip()
            if ex_norm and ex_norm in norm_check:
                return False
    return True


def _normalize_img_url(u: str) -> str:
    if not u:
        return ""
    u = u.strip()
    if u.startswith("//"):
        return "https:" + u
    return u


def _has_photo_relevance(text_blob: str, req_tokens: set[str], fallback_tokens: set[str]) -> bool:
    norm_toks = set(re.split(r"[^a-z0-9]+", (text_blob or "").lower()))
    if req_tokens:
        # Strict: must contain at least one distinctive landmark word (e.g., 'baray' or 'mebon')
        return bool(norm_toks & req_tokens)
    if fallback_tokens:
        overlap = norm_toks & fallback_tokens
        return len(overlap) >= (2 if len(fallback_tokens) >= 2 else 1)
    return True


def _build_landmark_queries_and_titles(topic: str, wiki_query: str) -> tuple[list[str], list[str], list[str]]:
    en_titles, queries, km_titles, _ex, _req = _build_landmark_search_spec(topic, wiki_query)
    return en_titles, queries, km_titles



# === HELPER_FOR_DOCUMENTARY_V8 ===
import re

_KHMER_DIGIT_MAP = str.maketrans("0123456789", "០១២៣៤៥៦៧៨៩")
_ARABIC_DIGIT_MAP = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

def _kh_to_ar(s: str) -> str:
    return s.translate(_ARABIC_DIGIT_MAP)

def _detect_historical_era_safe(topic: str, wiki_query: str = "", narration: str = "") -> dict:
    blob = f"{topic or ''} {wiki_query or ''} {narration or ''}".lower()
    years = re.findall(r"\b(1[5-9]\d{2}|20[0-2]\d)\b", _kh_to_ar(blob))
    badge_en = f"{years[0]}–{years[-1]}" if len(years) >= 2 else (years[0] if years else "")
    badge_km = badge_en.translate(_KHMER_DIGIT_MAP) if badge_en else ""
    
    if any(k in blob for k in ("khmer rouge", "pol pot", "democratic kampuchea", "ប៉ុល ពត", "កម្ពុជាប្រជាធិបតេយ្យ")):
        return {
            "era_id": "khmer_rouge",
            "badge_km": badge_km or "១៩៧៥–១៩៧៩",
            "badge_en": badge_en or "1975–1979",
            "queries": ["Cambodia 1975 1979 archive", "Democratic Kampuchea archive"],
            "titles": ["Democratic_Kampuchea"],
            "tone": "archival_bw",
            "prefer_ai_on_miss": False,
            "ai_prefix": "Archival historical documentary frame of 1975-1979 Cambodia, monochrome documentary grain",
        }
    if any(k in blob for k in ("french protectorate", "colonial", "sangkum", "អាណានិគម", "សង្គមរាស្ត្រនិយម")):
        return {
            "era_id": "colonial_sangkum",
            "badge_km": badge_km or "សម័យអាណានិគម/សង្គម",
            "badge_en": badge_en or "Colonial / Sangkum",
            "queries": ["Cambodia colonial architecture archive", "Phnom Penh 1960s archive"],
            "titles": ["French_protectorate_of_Cambodia"],
            "tone": "archival_sepia",
            "prefer_ai_on_miss": False,
            "ai_prefix": "Archival historical photograph of Cambodia heritage architecture, muted sepia documentary tone",
        }
    return {
        "era_id": "topic_driven",
        "badge_km": badge_km,
        "badge_en": badge_en,
        "queries": [],
        "titles": [],
        "tone": "natural",
        "prefer_ai_on_miss": True,
        "ai_prefix": "",
    }
def _apply_era_tone_to_photo(img_path: str, era_tone: str):
    """Apply subtle historical archival tone (only for non-modern eras) while preserving clean readability."""
    if era_tone not in ("archival_bw", "archival_sepia"):
        return
    try:
        from PIL import Image, ImageEnhance, ImageOps
        if not os.path.exists(img_path):
            return
        im = Image.open(img_path).convert("RGB")
        if era_tone == "archival_bw":
            gray = ImageOps.grayscale(im)
            im = ImageEnhance.Contrast(gray).enhance(1.18).convert("RGB")
        elif era_tone == "archival_sepia":
            gray = ImageOps.grayscale(im)
            sepia = ImageOps.colorize(gray, black="#261b12", mid="#8f6b47", white="#efe2c8")
            im = ImageEnhance.Contrast(sepia).enhance(1.08).convert("RGB")
        im.save(img_path, "JPEG", quality=94)
    except Exception as e:
        print(f"[Era Tone Err] {e}")


def _build_landmark_search_spec(topic: str, wiki_query: str) -> tuple[list[str], list[str], list[str], tuple[str, ...], set[str]]:
    t_low = (topic or "").lower()
    wq_clean = (wiki_query or "").strip()
    wq_low = wq_clean.lower()
    en_titles: list[str] = []
    queries: list[str] = []
    km_titles: list[str] = []
    exclude_phrases: list[str] = []
    required_tokens: set[str] = set()

    # Format: (match_fn, en_wiki_titles, search_queries, exclude_siblings, distinctive_req_tokens)
    alias_rules = [
        (lambda txt: ("mebon" in txt or "មេបុណ្យ" in txt) and ("west" in txt or "ខាងលិច" in txt or "លិច" in txt),
         ["West_Mebon", "West_Baray"],
         ["West Mebon", "West Mebon temple Angkor", "West Mebon West Baray"],
         ("east mebon", "east baray", "ta prohm", "pre rup", "bayon"),
         {"mebon", "baray"}),
        (lambda txt: ("baray" in txt or "បារាយណ៍" in txt) and ("west" in txt or "ខាងលិច" in txt or "លិច" in txt),
         ["West_Baray", "West_Mebon"],
         ["West Baray Angkor", "West Baray Siem Reap", "West Mebon"],
         ("east baray", "east mebon", "ta prohm", "pre rup"),
         {"baray", "mebon"}),
        (lambda txt: ("mebon" in txt or "មេបុណ្យ" in txt) and ("east" in txt or "ខាងកើត" in txt or "កើត" in txt),
         ["East_Mebon"],
         ["East Mebon temple Angkor", "East Mebon Siem Reap"],
         ("west mebon", "west baray"),
         {"mebon", "baray"}),
        (lambda txt: ("baray" in txt or "បារាយណ៍" in txt) and ("east" in txt or "ខាងកើត" in txt or "កើត" in txt),
         ["East_Baray", "East_Mebon"],
         ["East Baray Angkor", "East Mebon temple"],
         ("west baray", "west mebon"),
         {"baray", "mebon"}),
        (lambda txt: ("battambang" in txt or "បាត់ដំបង" in txt) and ("provincial hall" in txt or "សាលាខេត្ត" in txt or "governor" in txt),
         ["Governor's_Residence,_Battambang", "Battambang"],
         ["Governor's Residence Battambang", "Former Governor's Residence Battambang", "Battambang colonial architecture"],
         (),
         {"battambang", "governor", "colonial"}),
        (lambda txt: "បូកគោ" in txt or "bokor" in txt,
         ["Bokor_Hill_Station", "Preah_Monivong_Bokor_National_Park"],
         ["Bokor Palace Hotel", "Bokor Hill Station", "Preah Monivong Bokor National Park", "Old Casino Bokor"],
         (),
         {"bokor"}),
        (lambda txt: "អង្គរវត្ត" in txt or "angkor wat" in txt,
         ["Angkor_Wat"],
         ["Angkor Wat Cambodia", "Angkor Wat bas-relief", "Angkor Wat sunrise"],
         (),
         {"angkor"}),
        (lambda txt: "អង្គរធំ" in txt or "angkor thom" in txt,
         ["Angkor_Thom", "Bayon"],
         ["Angkor Thom South Gate", "Angkor Thom Cambodia"],
         (),
         {"angkor", "thom", "bayon"}),
        (lambda txt: "បាយ័ន" in txt or "bayon" in txt,
         ["Bayon", "Angkor_Thom"],
         ["Bayon temple Angkor", "Angkor Thom Cambodia"],
         (),
         {"bayon"}),
        (lambda txt: "តាព្រហ្ម" in txt or "ta prohm" in txt,
         ["Ta_Prohm"],
         ["Ta Prohm Angkor Cambodia"],
         (),
         {"prohm"}),
        (lambda txt: "បន្ទាយស្រី" in txt or "banteay srei" in txt,
         ["Banteay_Srei"],
         ["Banteay Srei temple Cambodia"],
         (),
         {"srei"}),
        (lambda txt: "បន្ទាយឆ្មារ" in txt or "banteay chhmar" in txt,
         ["Banteay_Chhmar"],
         ["Banteay Chhmar temple Cambodia"],
         (),
         {"chhmar"}),
        (lambda txt: "សម្បូរព្រៃគុក" in txt or "sambor prei kuk" in txt,
         ["Sambor_Prei_Kuk"],
         ["Sambor Prei Kuk temple Cambodia"],
         (),
         {"sambor", "kuk"}),
        (lambda txt: "ព្រះខ័ន" in txt or "preah khan" in txt,
         ["Preah_Khan"],
         ["Preah Khan temple Angkor"],
         (),
         {"khan"}),
        (lambda txt: "នាគព័ន្ធ" in txt or "neak pean" in txt,
         ["Neak_Pean"],
         ["Neak Pean temple Angkor"],
         (),
         {"neak", "pean"}),
        (lambda txt: "ស្រះស្រង់" in txt or "srah srang" in txt,
         ["Srah_Srang"],
         ["Srah Srang Angkor Cambodia"],
         (),
         {"srang", "srah"}),
        (lambda txt: "បាភួន" in txt or "baphuon" in txt,
         ["Baphuon"],
         ["Baphuon temple Angkor"],
         (),
         {"baphuon"}),
        (lambda txt: "ប្រែរូប" in txt or "pre rup" in txt,
         ["Pre_Rup"],
         ["Pre Rup temple Angkor"],
         ("west mebon", "west baray"),
         {"rup"}),
        (lambda txt: "ភ្នំបាខែង" in txt or "phnom bakheng" in txt,
         ["Phnom_Bakheng"],
         ["Phnom Bakheng temple Angkor"],
         (),
         {"bakheng"}),
        (lambda txt: "បឹងមាលា" in txt or "beng mealea" in txt,
         ["Beng_Mealea"],
         ["Beng Mealea temple Cambodia"],
         (),
         {"mealea"}),
        (lambda txt: "កោះកេរ" in txt or "koh ker" in txt,
         ["Koh_Ker"],
         ["Koh Ker temple Cambodia"],
         (),
         {"ker"}),
        (lambda txt: "ភ្នំគូលែន" in txt or "phnom kulen" in txt,
         ["Phnom_Kulen"],
         ["Phnom Kulen waterfall Cambodia"],
         (),
         {"kulen"}),
        (lambda txt: "ក្បាលស្ពាន" in txt or "kbal spean" in txt,
         ["Kbal_Spean"],
         ["Kbal Spean Cambodia"],
         (),
         {"spean", "kbal"}),
        (lambda txt: "កំពីងពួយ" in txt or "kamping puoy" in txt,
         ["Kamping_Puoy"],
         ["Kamping Puoy", "Kamping Puoy lake Battambang"],
         (),
         {"kamping", "puoy"}),
        (lambda txt: "សំឡូត" in txt or "samlout" in txt,
         ["Samlout_District", "Cardamom_Mountains"],
         ["Samlout Battambang Cambodia", "Cardamom Mountains Cambodia"],
         (),
         {"samlout", "cardamom"}),
        (lambda txt: "បាណន់" in txt or "banan" in txt,
         ["Phnom_Banan", "Wat_Banan"],
         ["Phnom Banan Battambang", "Wat Banan Cambodia"],
         (),
         {"banan"}),
        (lambda txt: "វត្តឯកភ្នំ" in txt or "ek phnom" in txt,
         ["Wat_Ek_Phnom"],
         ["Wat Ek Phnom Battambang"],
         (),
         {"ek"}),
        (lambda txt: "ភ្នំសំពៅ" in txt or "sampeou" in txt or "sampeau" in txt,
         ["Phnom_Sampeou"],
         ["Phnom Sampeou Battambang"],
         (),
         {"sampeou", "sampeau"}),
        (lambda txt: "ទន្លេបាទី" in txt or "tonle bati" in txt,
         ["Tonle_Bati"],
         ["Tonle Bati Takeo Cambodia"],
         (),
         {"bati"}),
        (lambda txt: "ភ្នំជីសូរ" in txt or "phnom chisor" in txt,
         ["Phnom_Chisor"],
         ["Phnom Chisor Takeo Cambodia"],
         (),
         {"chisor"}),
        (lambda txt: "កំពត" in txt or "kampot" in txt,
         ["Kampot"],
         ["Kampot Cambodia", "Kampot river colonial"],
         (),
         {"kampot"}),
        (lambda txt: "កែប" in txt or "kep" in txt,
         ["Kep_province", "Kep_National_Park"],
         ["Kep Cambodia beach", "Kep National Park"],
         (),
         {"kep"}),
        (lambda txt: "ព្រះវិហារ" in txt or "preah vihear" in txt,
         ["Preah_Vihear_Temple"],
         ["Preah Vihear Temple Cambodia"],
         (),
         {"vihear"}),
        (lambda txt: "ឧដុង្គ" in txt or "oudong" in txt,
         ["Oudong"],
         ["Oudong Cambodia"],
         (),
         {"oudong"}),
        (lambda txt: "វត្តភ្នំ" in txt or "wat phnom" in txt,
         ["Wat_Phnom"],
         ["Wat Phnom Phnom Penh"],
         (),
         {"wat", "phnom"}),
        (lambda txt: "វិមានឯករាជ្យ" in txt or "independence monument" in txt,
         ["Independence_Monument,_Phnom_Penh"],
         ["Independence Monument Phnom Penh"],
         (),
         {"independence", "monument"}),
        (lambda txt: "សារមន្ទីរជាតិ" in txt or "national museum" in txt,
         ["National_Museum_of_Cambodia"],
         ["National Museum of Cambodia Phnom Penh"],
         (),
         {"museum"}),
        (lambda txt: "ព្រះកែវមរកត" in txt or "silver pagoda" in txt,
         ["Silver_Pagoda,_Phnom_Penh"],
         ["Silver Pagoda Phnom Penh"],
         (),
         {"silver", "pagoda"}),
        (lambda txt: "ទួលស្លែង" in txt or "tuol sleng" in txt,
         ["Tuol_Sleng_Genocide_Museum"],
         ["Tuol Sleng Phnom Penh"],
         (),
         {"tuol", "sleng"}),
        (lambda txt: "ជើងឯក" in txt or "choeung ek" in txt,
         ["Choeung_Ek"],
         ["Choeung Ek Phnom Penh"],
         (),
         {"choeung"}),
        (lambda txt: "ភ្នំពេញ" in txt or "phnom penh" in txt,
         ["Royal_Palace,_Phnom_Penh", "Phnom_Penh"],
         ["Royal Palace Phnom Penh", "Phnom Penh Cambodia"],
         (),
         {"phnom", "penh"}),
        (lambda txt: "កោះរ៉ុង" in txt or "koh rong" in txt,
         ["Koh_Rong"],
         ["Koh Rong Cambodia"],
         (),
         {"rong"}),
        (lambda txt: "មណ្ឌលគិរី" in txt or "mondulkiri" in txt,
         ["Mondulkiri_province", "Bou_Sra_Waterfall"],
         ["Bou Sra Waterfall Mondulkiri", "Mondulkiri Cambodia"],
         (),
         {"mondulkiri", "sra"}),
        (lambda txt: "រតនគិរី" in txt or "ratanakiri" in txt,
         ["Ratanakiri_province", "Yeak_Laom"],
         ["Yeak Laom Ratanakiri", "Ratanakiri Cambodia"],
         (),
         {"ratanakiri", "laom"}),
        (lambda txt: "ទន្លេសាប" in txt or "tonle sap" in txt,
         ["Tonlé_Sap"],
         ["Tonle Sap lake Cambodia"],
         (),
         {"sap"}),
        (lambda txt: "មេគង្គ" in txt or "mekong" in txt,
         ["Mekong"],
         ["Mekong river Cambodia"],
         (),
         {"mekong"}),
        (lambda txt: "ភ្នំដា" in txt or "phnom da" in txt or "អង្គរបុរី" in txt,
         ["Angkor_Borei_and_Phnom_Da"],
         ["Phnom Da Takeo Cambodia"],
         (),
         {"borei", "da"}),
    ]

    # Pass 1: Match scene's specific wiki_query FIRST (so West Mebon scene gets West Mebon photos before West Baray!)
    scene_matched = False
    if wq_low:
        for match_fn, titles, qs, exs, reqs in alias_rules:
            try:
                if match_fn(wq_low):
                    en_titles.extend(titles)
                    queries.extend(qs)
                    exclude_phrases.extend(exs)
                    required_tokens.update(reqs)
                    scene_matched = True
            except Exception:
                pass

    # Pass 2: Match main topic (adds topic pool & ensures relevance/sibling guards apply)
    if t_low:
        for match_fn, titles, qs, exs, reqs in alias_rules:
            try:
                if match_fn(t_low):
                    en_titles.extend(titles)
                    queries.extend(qs)
                    if not scene_matched:
                        exclude_phrases.extend(exs)
                        required_tokens.update(reqs)
                    else:
                        # Keep distinctive sibling exclusions as long as they aren't the scene's own target!
                        for ex in exs:
                            if not any(ex.replace(" ", "_") in tt.lower().replace(" ", "_") for tt in en_titles[:2]):
                                exclude_phrases.append(ex)
                        required_tokens.update(reqs)
            except Exception:
                pass

    # Derive distinctive non-generic tokens from wiki_query if no alias matched
    if wq_clean and len(wq_clean) >= 3:
        queries.append(wq_clean)
        if not scene_matched and re.match(r"^[A-Za-z0-9\s\-',()]+$", wq_clean):
            en_titles.append(wq_clean.strip().replace(" ", "_"))
        if not required_tokens:
            for tok in re.split(r"[^a-z0-9]+", wq_low):
                if len(tok) >= 4 and tok not in _GENERIC_PLACE_WORDS:
                    required_tokens.add(tok)

    # Add Khmer topic directly for Khmer Wikipedia REST lookup
    t_clean = re.sub(r"^(?:ប្រវត្តិ(?:សាស្ត្រ)?|រឿងរ៉ាវ|អំពី)\s*", "", (topic or "").strip()).strip()
    if t_clean and any("\u1780" <= ch <= "\u17ff" for ch in t_clean):
        km_titles.append(t_clean[:50])

    def _dedup(seq: list[str]) -> list[str]:
        out, seen = [], set()
        for item in seq:
            k = item.lower().strip()
            if k and k not in seen:
                seen.add(k)
                out.append(item.strip())
        return out

    _t_norm = re.sub(r"\s+", " ", (topic or "").strip())
    if _t_norm and not _has_khmer(_t_norm):
        _clean_t = re.sub(r"^(?:history\s+of|story\s+of|about)\s+", "", _t_norm, flags=re.IGNORECASE).strip()
        if _clean_t:
            queries.insert(0, _clean_t)
            if not en_titles:
                en_titles.insert(0, _clean_t.replace(" ", "_"))
    return _dedup(en_titles), _dedup(queries), _dedup(km_titles), tuple(_dedup(exclude_phrases)), required_tokens


async def _http_get_json_safe(http, url: str, headers: dict, tag: str = "") -> Optional[dict]:
    for attempt in range(2):
        try:
            r = await http.get(url, headers=headers)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429 and attempt == 0:
                wait_s = 1.5
                try:
                    wait_s = min(3.5, max(0.8, float(r.headers.get("Retry-After", "1.5"))))
                except Exception:
                    pass
                print(f"[Photo API 429 {tag}] waiting {wait_s:.1f}s")
                await asyncio.sleep(wait_s)
                continue
            print(f"[Photo API {tag}] status={r.status_code} url={url[:90]}")
            return None
        except Exception as e:
            print(f"[Photo API ERR {tag}] {str(e)[:120]}")
            if attempt == 0:
                await asyncio.sleep(0.5)
    return None



async def _fetch_wikimedia_heritage_photo_verified(out_path, width, height, scene_idx, setting_en="", wiki_query="", topic="", era_info=None, **kwargs):
    # Enforce archival keywords only
    clean_query = f"{wiki_query or setting_en or topic} vintage historical photograph archive Cambodia"
    # Ensure no modern cartoon or aerial sky override
    return await _fetch_wikimedia_heritage_photo(out_path, width, height, scene_idx, setting_en=clean_query, wiki_query=wiki_query, topic=topic, era_info=era_info, **kwargs)

async def _fetch_wikimedia_heritage_photo(
    out_path: str,
    width: int,
    height: int,
    scene_idx: int,
    setting_en: str = "",
    wiki_query: str = "",
    topic: str = "",
    req_lock: Optional[asyncio.Lock] = None,
    used_urls: Optional[set[str]] = None,
    strict_mode: bool = False,
    era_info: Optional[dict] = None,
) -> bool:
    import httpx
    era = era_info or _detect_historical_era(topic, wiki_query, setting_en)
    era_id = era.get("era_id", "modern")
    en_titles, queries_to_try, km_titles, exclude_phrases, required_tokens = _build_landmark_search_spec(topic, wiki_query)

    chapter_angles = [
        "aerial overview", "architecture monument", "historic ruins", "museum artifact",
        "river valley", "village life", "agriculture harvest", "traditional ceremony",
        "old photograph", "memorial",
    ]
    scene_angle = chapter_angles[scene_idx % len(chapter_angles)]
    if era_id in ("khmer_rouge", "colonial_sangkum"):
        era_titles = list(era.get("titles") or [])
        era_queries = list(era.get("queries") or [])
        if wiki_query and not _has_khmer(wiki_query):
            era_queries.insert(0, f"{wiki_query} {era.get('badge_en', '')} {scene_angle}".strip())
        en_titles = era_titles + [t for t in en_titles if t not in era_titles]
        queries_to_try = era_queries + [q for q in queries_to_try if q not in era_queries]
        exclude_phrases = tuple(set(exclude_phrases) | {"modern", "2020", "2021", "2022", "2023", "2024", "2025", "2026", "tourist", "resort", "hotel"})
        required_tokens = set()
    elif strict_mode and queries_to_try:
        base_q = queries_to_try[0]
        queries_to_try = [f"{base_q} {scene_angle}", f"{setting_en[:40]}".strip()] + [q for q in queries_to_try if q]

    if not en_titles and not queries_to_try and not km_titles:
        return False

    fallback_query_tokens = {
        tok for tok in re.split(r"[^a-z0-9]+", " ".join(queries_to_try[:2]).lower())
        if len(tok) >= 3 and tok not in {"the", "and", "for", "with"}
    }

    wiki_headers = {
        "User-Agent": "KhmerDocVideoStudio/2.2 (educational documentary tool; python-httpx)",
        "Accept": "application/json,image/*;q=0.9,*/*;q=0.8",
    }
    ov_headers = {
        "User-Agent": "KhmerDocVideoStudio/2.2 (educational documentary tool; python-httpx)",
        "Accept": "application/json",
    }
    dl_headers_generic = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }

    lock = req_lock or _get_wiki_lock()
    # Include the leading scene title/query in cache key so sub-monuments (e.g. West Mebon) get their own dedicated pool!
    _topic_slug = re.sub(r"[^a-z0-9\u1780-\u17ff]+", "_", f"{topic}_{wiki_query}".lower()).strip("_")[:48]
    primary_cache_key = f"doc|{_topic_slug}|s{scene_idx}|{'s' if strict_mode else 'n'}|{'|'.join(queries_to_try[:2])}".lower()
    candidates: list[dict] = _WIKI_URL_CACHE.get(primary_cache_key) or []

    async def _collect_candidates(http) -> list[dict]:
        found: list[dict] = []
        seen_urls: set[str] = set()

        def _add_cand(primary_u: str, fallback_u: str = "", src_tag: str = "wiki", title: str = "", caption: str = "", enforce_rel: bool = False, is_primary: bool = False):
            pu = _normalize_img_url(primary_u)
            fu = _normalize_img_url(fallback_u)
            if enforce_rel and not _has_photo_relevance(f"{pu} {title} {caption}", required_tokens, fallback_query_tokens):
                return
            if not _is_valid_photo_url(pu, title=title, bad_words=_DOC_BAD_WORDS, caption=caption, bad_phrases=_DOC_BAD_PHRASES, exclude_phrases=exclude_phrases):
                pu = fu if _is_valid_photo_url(fu, title=title, bad_words=_DOC_BAD_WORDS, caption=caption, bad_phrases=_DOC_BAD_PHRASES, exclude_phrases=exclude_phrases) else ""
                fu = ""
            if pu and pu not in seen_urls:
                seen_urls.add(pu)
                found.append({"url": pu, "fallback": fu if fu != pu else "", "src": src_tag, "primary": is_primary})

        # --- Layer 1: English Wikipedia REST v1 Summary & Media-List CDN (highest landmark accuracy!) ---
        resolved_titles = list(en_titles[:3])
        if not resolved_titles and queries_to_try:
            s_data = await _http_get_json_safe(
                http,
                f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(queries_to_try[0])}&srlimit=3&format=json",
                wiki_headers,
                tag="enwiki-search",
            )
            if s_data:
                for hit in ((s_data.get("query") or {}).get("search") or []):
                    t_val = (hit.get("title") or "").strip().replace(" ", "_")
                    if t_val and t_val not in resolved_titles:
                        resolved_titles.append(t_val)
            await asyncio.sleep(0.2)

        for t_idx, title in enumerate(resolved_titles[:3]):
            enc_t = urllib.parse.quote(title, safe="(),'-_")
            # 1a) REST Summary (prefer crisp originalimage over small 320px thumbnail when valid!)
            sum_data = await _http_get_json_safe(
                http,
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{enc_t}",
                wiki_headers,
                tag=f"wiki-sum:{title[:18]}",
            )
            if sum_data:
                th = (sum_data.get("thumbnail") or {}).get("source") or ""
                orig = (sum_data.get("originalimage") or {}).get("source") or ""
                th_w = int((sum_data.get("thumbnail") or {}).get("width") or 0)
                if orig and th_w < 640:
                    _add_cand(orig, th, src_tag="wiki-rest-summary", title=title, is_primary=(t_idx == 0))
                elif th or orig:
                    _add_cand(th or orig, orig, src_tag="wiki-rest-summary", title=title, is_primary=(t_idx == 0))
            # 1b) REST Media-List (gives ALL real photos inside the landmark Wikipedia page, WITH caption filtering!)
            ml_data = await _http_get_json_safe(
                http,
                f"https://en.wikipedia.org/api/rest_v1/page/media-list/{enc_t}",
                wiki_headers,
                tag=f"wiki-ml:{title[:18]}",
            )
            if ml_data:
                for item in (ml_data.get("items") or []):
                    if item.get("type") != "image":
                        continue
                    it_title = str(item.get("title") or "")
                    it_cap = str((item.get("caption") or {}).get("text") or "")
                    srcset = item.get("srcset") or []
                    best_u = ""
                    alt_u = ""
                    if srcset:
                        best_u = str(srcset[-1].get("src") or "")
                        if len(srcset) > 1:
                            alt_u = str(srcset[0].get("src") or "")
                    if best_u:
                        _add_cand(best_u, alt_u, src_tag="wiki-rest-medialist", title=it_title, caption=it_cap, is_primary=(t_idx == 0))
            await asyncio.sleep(0.2)
            if len(found) >= 12:
                break

        # --- Layer 1c: Khmer Wikipedia REST Summary ---
        if len(found) < 4 and km_titles:
            for kt in km_titles[:2]:
                ks_data = await _http_get_json_safe(
                    http,
                    f"https://km.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(kt)}",
                    wiki_headers,
                    tag="kmwiki-sum",
                )
                if ks_data:
                    th = (ks_data.get("thumbnail") or {}).get("source") or ""
                    orig = (ks_data.get("originalimage") or {}).get("source") or ""
                    if orig or th:
                        _add_cand(orig or th, th, src_tag="kmwiki-summary", title=kt)

        # --- Layer 2: Openverse API v1 (category=photograph + strict landmark relevance gate!) ---
        if len(found) < 12:
            for q in queries_to_try[:3]:
                ov_url = (
                    "https://api.openverse.org/v1/images/"
                    f"?q={urllib.parse.quote(q)}&page_size=15&category=photograph&extension=jpg,jpeg,png&mature=false&license_type=commercial"
                )
                ov_data = await _http_get_json_safe(http, ov_url, ov_headers, tag=f"openverse:{q[:18]}")
                if ov_data:
                    for res in (ov_data.get("results") or []):
                        rw = res.get("width")
                        rh = res.get("height")
                        if isinstance(rw, int) and isinstance(rh, int) and (rw < 420 or rh < 280):
                            continue
                        r_title = str(res.get("title") or "")
                        r_tags = " ".join(str(t.get("name") or "") for t in (res.get("tags") or []) if isinstance(t, dict))
                        r_url = str(res.get("url") or "")
                        r_thumb = str(res.get("thumbnail") or "")
                        _add_cand(r_url or r_thumb, r_thumb, src_tag="openverse", title=r_title, caption=r_tags, enforce_rel=True)
                await asyncio.sleep(0.25)
                if len(found) >= 14:
                    break

        # --- Layer 2b: Openverse relaxed (only for non-strict map_explainer when 0 results found yet) ---
        if (not strict_mode) and len(found) == 0 and queries_to_try:
            ov_url2 = (
                "https://api.openverse.org/v1/images/"
                f"?q={urllib.parse.quote(queries_to_try[0])}&page_size=12&category=photograph&mature=false"
            )
            ov_data2 = await _http_get_json_safe(http, ov_url2, ov_headers, tag="openverse-rel")
            if ov_data2:
                for res in (ov_data2.get("results") or []):
                    r_title = str(res.get("title") or "")
                    r_url = str(res.get("url") or "")
                    r_thumb = str(res.get("thumbnail") or "")
                    _add_cand(r_url or r_thumb, r_thumb, src_tag="openverse-rel", title=r_title)

        # --- Layer 3: Wikimedia Commons Action API (mime + size + relevance filtered!) ---
        if len(found) < 8:
            for q in queries_to_try[:3]:
                cm_url = (
                    "https://commons.wikimedia.org/w/api.php?action=query&generator=search"
                    f"&gsrsearch={urllib.parse.quote(q)}&gsrnamespace=6&gsrlimit=18"
                    "&prop=imageinfo&iiprop=url|size|mime&iiurlwidth=1280&format=json"
                )
                cm_data = await _http_get_json_safe(http, cm_url, wiki_headers, tag=f"commons:{q[:18]}")
                if cm_data:
                    pages = (cm_data.get("query") or {}).get("pages") or {}
                    for p in pages.values():
                        ii = (p.get("imageinfo") or [{}])[0]
                        mime = str(ii.get("mime") or "").lower()
                        if mime and mime not in ("image/jpeg", "image/png", "image/webp"):
                            continue
                        iw = ii.get("width")
                        ih = ii.get("height")
                        if isinstance(iw, int) and isinstance(ih, int) and (iw < 480 or ih < 300):
                            continue
                        tu = str(ii.get("thumburl") or "")
                        fu = str(ii.get("url") or "")
                        ptitle = str(p.get("title") or "")
                        if tu or fu:
                            _add_cand(tu or fu, fu, src_tag="commons", title=ptitle, enforce_rel=strict_mode)
                await asyncio.sleep(0.3)
                if len(found) >= 12:
                    break

        return found

    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as http:
            if not candidates:
                async with lock:
                    candidates = _WIKI_URL_CACHE.get(primary_cache_key) or []
                    if not candidates:
                        candidates = await _collect_candidates(http)
                        if candidates:
                            _WIKI_URL_CACHE[primary_cache_key] = candidates
                            print(f"[Photo Pool] key='{primary_cache_key[:60]}' total={len(candidates)}")

            if not candidates:
                return False

            # Prefer unused real photos first for visual variety across chapters!
            n_cand = len(candidates)
            rotated = [candidates[(scene_idx + off) % n_cand] for off in range(n_cand)]
            # Prefer unused photos from the scene's primary landmark page first (e.g. West Mebon island photos for the West Mebon chapter!)
            def _cand_rank(c):
                is_used = 1 if (used_urls and c["url"] in used_urls) else 0
                is_sec = 0 if c.get("primary") else 1
                return (is_used, is_sec)
            ordered = sorted(rotated, key=_cand_rank)

            max_tries = min(8, len(ordered))
            for cand in ordered[:max_tries]:
                try_urls = [cand["url"]]
                if cand.get("fallback"):
                    try_urls.append(cand["fallback"])
                for dl_u in try_urls:
                    is_wm = ("wikimedia.org" in dl_u.lower() or "wikipedia.org" in dl_u.lower())
                    dl_hdr = wiki_headers if is_wm else dl_headers_generic
                    try:
                        async with lock:
                            im_r = await http.get(dl_u, headers=dl_hdr)
                            await asyncio.sleep(0.18 if is_wm else 0.05)
                        ctype = (im_r.headers.get("content-type") or "").lower()
                        if im_r.status_code == 200 and ("image" in ctype or im_r.content[:3] in (b"\xff\xd8\xff", b"\x89PN") or im_r.content[:4] == b"RIFF"):
                            if _save_valid_image_bytes(im_r.content, out_path, width, height, polish_photo=True, strict_photo_check=strict_mode):
                                if used_urls is not None:
                                    async with lock:
                                        used_urls.add(cand["url"])
                                print(f"[Photo OK s={scene_idx}] src={cand['src']} bytes={len(im_r.content)}")
                                return True
                        else:
                            print(f"[Photo DL skip s={scene_idx}] src={cand['src']} status={im_r.status_code} ctype={ctype[:24]}")
                    except Exception as de:
                        print(f"[Photo DL err s={scene_idx}] {str(de)[:100]}")
    except Exception as e:
        print(f"[Real Photo Search s={scene_idx}] {str(e)[:150]}")
    return False


async def generate_scene_image(prompt: str, out_path: str, fal_key: Optional[str], width: int, height: int, scene_idx: int, base_seed: int, setting_en: str = "", emotion_en: str = "", output_mode: str = "cartoon", art_style: str = "modern_2d", gemini_api_key: Optional[str] = None, wiki_query: str = "", topic: str = "", req_lock: Optional[asyncio.Lock] = None, used_urls: Optional[set[str]] = None, allow_ai_fallback: bool = True, era_info: Optional[dict] = None) -> bool:
    import httpx
    is_v = height > width
    is_4x5 = is_v and (0.72 <= (width / max(1, height)) <= 0.88)
    orient = (
        "vertical 4:5 portrait framing with clean top and bottom space for documentary titles"
        if is_4x5
        else ("vertical 9:16 portrait composition with clean bottom margin for subtitles" if is_v else "wide 16:9 horizontal composition with clean bottom margin for subtitles")
    )
    fal_size = "portrait_4_3" if is_4x5 else ("portrait_16_9" if is_v else "landscape_16_9")
    gem_ar = "3:4" if is_4x5 else ("9:16" if is_v else "16:9")
    ctx_part = f"{setting_en}, {prompt}" if setting_en and setting_en.lower() not in (prompt or "").lower() else (prompt or "")
    mood_part = f", {emotion_en} expression and body language" if emotion_en else ""

    om_l = (output_mode or "").strip().lower()
    style_l = (art_style or "modern_2d").strip().lower()
    style_desc = {
        "modern_3d": "Pixar-style 3D animated CGI render, soft volumetric cinematic lighting, smooth clay/3D textures, depth of field",
        "chibi_cute": "Adorable chibi anime cartoon illustration, pastel vibrant colors, rounded kawaii proportions, soft storybook lighting",
        "comic_bold": "Dynamic bold comic-book cel-shaded illustration, dramatic ink outlines, high-contrast action lighting",
    }.get(style_l, "Editorial 2D cartoon illustration in a refined modern storybook & social explainer style, clean dark ink linework")

    era = era_info or _detect_historical_era(topic, wiki_query, ctx_part)
    era_id = era.get("era_id", "modern")
    if om_l in ("history_doc", "map_explainer"):
        if era_id in ("khmer_rouge", "colonial_sangkum") and era.get("ai_prefix"):
            full_prompt = (
                f"{era['ai_prefix']}, depicting: {ctx_part}, {orient}, "
                f"NO text, NO letters, NO logos, NO captions, NO watermarks, NO cartoon"
            )
        else:
            full_prompt = (
                f"Ultra-sharp high-resolution DSLR editorial documentary photography in Cambodia, true-to-life natural daylight colors, "
                f"clear blue sky, neutral white balance, razor-sharp focus, authentic real-world scenery strictly depicting: {ctx_part}, {orient}, "
                f"photorealistic 8k detail, NO sepia, NO yellow tint, NO hikers, NO backpackers, NO fog, NO mist, NO blur, "
                f"NO text, NO letters, NO logos, NO captions, NO watermarks, NO cartoon"
            )
    elif om_l == "ai_poster":
        full_prompt = (
            f"High-craft editorial digital storytelling illustration ({style_desc}) with well-proportioned expressive human characters in clear narrative action, "
            f"natural facial expressions and body language, cohesive warm cinematic lighting, rich layered background scenery, "
            f"{ctx_part}{mood_part}, {orient}, no text, no letters, no captions, no watermarks"
        )
    else:
        full_prompt = (
            f"{style_desc}, expressive character poses and facial reactions, rich layered environment details, "
            f"warm atmospheric lighting and depth, {ctx_part}{mood_part}, {orient}, no text, no captions, no watermarks"
        )

    # 0. Try REAL authentic photographs from Wikipedia REST + Openverse (photograph) + Wikimedia Commons FIRST!
    if om_l == "history_doc":
        ok_real = await _fetch_wikimedia_heritage_photo(
            out_path, width, height, scene_idx,
            setting_en=ctx_part, wiki_query=wiki_query, topic=topic,
            req_lock=req_lock, used_urls=used_urls, strict_mode=False, era_info=era,
        )
        if ok_real:
            return True
        print(f"[REAL_ARCHIVE_MISS s={scene_idx}] topic={topic!r} wiki_query={wiki_query!r} -> fail-closed (no AI fabrication)")
        return False
    elif om_l == "map_explainer":
        if await _fetch_wikimedia_heritage_photo(out_path, width, height, scene_idx, setting_en=ctx_part, wiki_query=wiki_query, topic=topic, req_lock=req_lock, used_urls=used_urls, strict_mode=False):
            return True

    # 1. Fallback to AI only if no real photo was found (prevents falling back to cartoon SVG!)
    # Try Fal.ai if user provided a Fal key (use flux/dev for crisp history_doc detail, fallback to flux/schnell)
    if fal_key and fal_key.strip():
        fal_endpoints = (
            [("https://fal.run/fal-ai/flux/dev", {"prompt": full_prompt[:620], "image_size": fal_size, "num_images": 1, "num_inference_steps": 22, "guidance_scale": 3.5}),
             ("https://fal.run/fal-ai/flux/schnell", {"prompt": full_prompt[:540], "image_size": fal_size, "num_images": 1})]
            if om_l == "history_doc"
            else [("https://fal.run/fal-ai/flux/schnell", {"prompt": full_prompt[:540], "image_size": fal_size, "num_images": 1})]
        )
        for ep_url, ep_body in fal_endpoints:
            try:
                async with httpx.AsyncClient(timeout=75) as http:
                    res = await http.post(
                        ep_url,
                        headers={"Authorization": f"Key {fal_key.strip()}", "Content-Type": "application/json"},
                        json=ep_body,
                    )
                    if res.status_code == 200:
                        imgs = res.json().get("images") or []
                        if imgs and imgs[0].get("url"):
                            im_res = await http.get(imgs[0]["url"])
                            if im_res.status_code == 200 and _save_valid_image_bytes(im_res.content, out_path, width, height, polish_photo=(om_l in ("history_doc", "map_explainer"))):
                                return True
            except Exception as e:
                print(f"[Fal BG s={scene_idx} {ep_url}] {e}")

    # 2. Try Google Gemini Image / Imagen 3 using the user's Gemini API Key
    if gemini_api_key and gemini_api_key.strip():
        ok_gem = await asyncio.to_thread(_generate_gemini_image_sync, gemini_api_key, full_prompt, out_path, width, height, gem_ar)
        if ok_gem:
            return True

    # 3. Try Pollinations.ai free endpoint (DISABLED for history_doc to avoid hallucinated temples/ditches)
    if om_l == "history_doc":
        return False
    req_w, req_h = (1024, 1280) if is_4x5 else ((768, 1344) if is_v else (1344, 768))
    enc = urllib.parse.quote(full_prompt[:240])
    headers = {"User-Agent": f"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.{scene_idx % 50}.0 Safari/537.36"}
    for attempt, model_name in enumerate(["flux", "turbo"]):
        seed = base_seed + scene_idx * 31 + attempt * 97
        url = f"https://image.pollinations.ai/prompt/{enc}?width={req_w}&height={req_h}&nologo=true&seed={seed}&model={model_name}"
        try:
            async with httpx.AsyncClient(timeout=45, follow_redirects=True, headers=headers) as http:
                res = await http.get(url)
                ctype = (res.headers.get("content-type") or "").lower()
                if res.status_code == 200 and ("image" in ctype or res.content[:3] in (b"\xff\xd8\xff", b"\x89PN")):
                    if _save_valid_image_bytes(res.content, out_path, width, height, polish_photo=(om_l in ("history_doc", "map_explainer"))):
                        return True
        except Exception:
            pass
        await asyncio.sleep(1.5)

    # 4. Final fallback to real Cambodian photography from Wikimedia Commons so map photo card is NEVER empty!
    if om_l in ("history_doc", "map_explainer"):
        if await _fetch_wikimedia_heritage_photo(out_path, width, height, scene_idx, setting_en=ctx_part, wiki_query=(wiki_query or "Cambodia landscape"), topic=topic, req_lock=req_lock):
            return True
        if await _fetch_wikimedia_heritage_photo(out_path, width, height, scene_idx, setting_en="", wiki_query="Cambodia landmark nature", topic="", req_lock=req_lock):
            return True

    return False



# ==============================================================================
# ORIGINAL KHMER 2D MV STORY STUDIO ENGINE (Copyright-Free Songs + Beat-Sync)
# ==============================================================================

MV_SONG_PRESETS = {
    "khmer_acoustic_sad": {
        "name_km": "💔 អគូស្ទិកឈឺចាប់ (Heartbreak Acoustic Ballad)",
        "name_en": "Heartbreak Acoustic Ballad",
        "bpm": 72,
        "mood": "heartbreak",
        "theme": "heartbreak_village",
        "fx": "fireflies",
        "chords": [
            (146.83, 220.00, 293.66, 349.23),  # Dm
            (116.54, 174.61, 233.08, 293.66),  # Bb
            (174.61, 220.00, 261.63, 349.23),  # F
            (130.81, 196.00, 261.63, 329.63),  # C
        ],
        "melody": [587.33, 523.25, 440.00, 392.00, 349.23, 392.00, 440.00, 329.63,
                   293.66, 349.23, 440.00, 523.25, 440.00, 392.00, 349.23, 293.66],
        "style": "acoustic",
        "rain": False,
    },
    "khmer_sunset_lofi": {
        "name_km": "🌅 ថ្ងៃលិចអាឡោះអាល័យ (Sunset Lofi Chill)",
        "name_en": "Sunset Lofi Chill",
        "bpm": 78,
        "mood": "nostalgia",
        "theme": "sunset_nostalgia",
        "fx": "falling_leaves",
        "chords": [
            (110.00, 164.81, 220.00, 261.63),  # Am
            (174.61, 220.00, 261.63, 329.63),  # Fmaj7
            (130.81, 196.00, 261.63, 329.63),  # C
            (196.00, 246.94, 293.66, 392.00),  # G
        ],
        "melody": [523.25, 493.88, 440.00, 392.00, 440.00, 523.25, 587.33, 523.25,
                   659.25, 587.33, 523.25, 440.00, 392.00, 329.63, 392.00, 440.00],
        "style": "lofi",
        "rain": False,
    },
    "khmer_rainy_piano": {
        "name_km": "🌧️ ភ្លៀងរាត្រីឯកា (Rainy Night Piano)",
        "name_en": "Rainy Night Piano",
        "bpm": 66,
        "mood": "lonely_rain",
        "theme": "rainy_night",
        "fx": "rain",
        "chords": [
            (164.81, 246.94, 329.63, 392.00),  # Em
            (130.81, 196.00, 261.63, 329.63),  # C
            (196.00, 246.94, 293.66, 392.00),  # G
            (146.83, 220.00, 293.66, 369.99),  # D
        ],
        "melody": [659.25, 587.33, 493.88, 392.00, 493.88, 523.25, 493.88, 440.00,
                   392.00, 493.88, 587.33, 659.25, 587.33, 493.88, 440.00, 392.00],
        "style": "piano",
        "rain": True,
    },
    "khmer_village_romance": {
        "name_km": "🌸 ស្នេហ៍ជនបទផ្អែមល្ហែម (Countryside Romance Guitar)",
        "name_en": "Countryside Romance Guitar",
        "bpm": 86,
        "mood": "romance",
        "theme": "love_blossom",
        "fx": "hearts",
        "chords": [
            (196.00, 246.94, 293.66, 392.00),  # G
            (146.83, 220.00, 293.66, 369.99),  # D
            (164.81, 246.94, 329.63, 392.00),  # Em
            (130.81, 196.00, 261.63, 329.63),  # C
        ],
        "melody": [392.00, 493.88, 587.33, 659.25, 783.99, 659.25, 587.33, 493.88,
                   523.25, 587.33, 659.25, 587.33, 493.88, 440.00, 392.00, 493.88],
        "style": "acoustic_bright",
        "rain": False,
    },
    "khmer_romvong_vibe": {
        "name_km": "💃 រាំវង់សប្បាយរីករាយ (Khmer Romvong Groove)",
        "name_en": "Khmer Romvong Groove",
        "bpm": 114,
        "mood": "joy",
        "theme": "romvong_joy",
        "fx": "golden_dust",
        "chords": [
            (130.81, 196.00, 261.63, 329.63),  # C
            (174.61, 220.00, 261.63, 349.23),  # F
            (196.00, 246.94, 293.66, 392.00),  # G
            (130.81, 196.00, 261.63, 329.63),  # C
        ],
        "melody": [523.25, 587.33, 659.25, 587.33, 523.25, 440.00, 392.00, 440.00,
                   523.25, 659.25, 783.99, 659.25, 587.33, 523.25, 440.00, 523.25],
        "style": "romvong",
        "rain": False,
    },
    "khmer_epic_nostalgia": {
        "name_km": "🌙 នឹកស្រុកកំណើត (Starry Night Nostalgia)",
        "name_en": "Starry Night Nostalgia",
        "bpm": 70,
        "mood": "peaceful_night",
        "theme": "sunset_nostalgia",
        "fx": "fireflies",
        "chords": [
            (174.61, 220.00, 261.63, 349.23),  # F
            (146.83, 220.00, 293.66, 349.23),  # Dm
            (116.54, 174.61, 233.08, 293.66),  # Bb
            (130.81, 196.00, 261.63, 329.63),  # C
        ],
        "melody": [523.25, 440.00, 349.23, 392.00, 440.00, 523.25, 587.33, 523.25,
                   466.16, 440.00, 392.00, 349.23, 392.00, 440.00, 392.00, 349.23],
        "style": "acoustic",
        "rain": False,
    },
}


def _generate_khmer_mv_song(out_audio_path: str, duration: float = 60.0, preset_id: str = "khmer_acoustic_sad"):
    """Synthesize a rich, original, copyright-free Khmer-mood instrumental track (pure numpy -> WAV/MP3)."""
    import numpy as np
    cfg = MV_SONG_PRESETS.get(preset_id, MV_SONG_PRESETS["khmer_acoustic_sad"])
    sr = 22050
    dur = max(18.0, min(300.0, float(duration)))
    n_samples = int(sr * dur)
    sig = np.zeros(n_samples, dtype=np.float64)
    bpm = float(cfg["bpm"])
    beat_sec = 60.0 / bpm
    bar_sec = beat_sec * 4.0
    chords = cfg["chords"]
    melody = cfg["melody"]
    style = cfg["style"]
    rng = np.random.default_rng(sum(ord(c) for c in preset_id) + 17)

    def _add(start_s: float, chunk: np.ndarray):
        i0 = int(start_s * sr)
        if i0 >= n_samples or len(chunk) == 0:
            return
        i1 = min(n_samples, i0 + len(chunk))
        sig[i0:i1] += chunk[:i1 - i0]

    def _pluck(freq: float, length_s: float, gain: float = 0.16, bright: float = 1.0) -> np.ndarray:
        n = max(1, int(length_s * sr))
        lt = np.arange(n, dtype=np.float64) / sr
        attack = np.minimum(1.0, lt * 180.0)
        decay = np.exp(-lt * (2.6 if style in ("acoustic", "piano") else 3.4))
        body = (
            1.00 * np.sin(2 * np.pi * freq * lt)
            + 0.48 * bright * np.sin(2 * np.pi * freq * 2.0 * lt) * np.exp(-lt * 2.8)
            + 0.24 * bright * np.sin(2 * np.pi * freq * 3.0 * lt) * np.exp(-lt * 5.0)
            + 0.10 * bright * np.sin(2 * np.pi * freq * 4.0 * lt) * np.exp(-lt * 7.5)
        )
        return gain * attack * decay * body

    def _pad(freqs: tuple, length_s: float, gain: float = 0.10) -> np.ndarray:
        n = max(1, int(length_s * sr))
        lt = np.arange(n, dtype=np.float64) / sr
        env = np.sin(np.pi * np.clip(lt / max(0.01, length_s), 0.0, 1.0)) ** 0.55
        acc = np.zeros(n, dtype=np.float64)
        for f in freqs:
            acc += np.sin(2 * np.pi * f * lt) + 0.22 * np.sin(2 * np.pi * (f * 1.004) * lt)
        return gain * env * (acc / max(1, len(freqs)))

    def _kick(gain: float = 0.22) -> np.ndarray:
        n = int(0.24 * sr)
        lt = np.arange(n, dtype=np.float64) / sr
        freq_curve = 46.0 + 95.0 * np.exp(-lt * 26.0)
        phase = 2 * np.pi * np.cumsum(freq_curve) / sr
        return gain * np.exp(-lt * 11.0) * np.sin(phase)

    def _skor_rim(gain: float = 0.09, freq: float = 280.0) -> np.ndarray:
        n = int(0.11 * sr)
        lt = np.arange(n, dtype=np.float64) / sr
        noise = rng.normal(0.0, 1.0, n)
        tone = np.sin(2 * np.pi * freq * lt)
        return gain * np.exp(-lt * 34.0) * (0.62 * tone + 0.38 * noise)

    def _shaker(gain: float = 0.035) -> np.ndarray:
        n = int(0.065 * sr)
        lt = np.arange(n, dtype=np.float64) / sr
        noise = rng.normal(0.0, 1.0, n)
        # simple high-pass flavor via first difference
        hp = np.diff(noise, prepend=0.0)
        return gain * np.exp(-lt * 48.0) * hp

    n_bars = int(math.ceil(dur / bar_sec))
    for b in range(n_bars):
        b_start = b * bar_sec
        chord = chords[b % len(chords)]
        intensity = 0.55 if b < 1 else (0.78 if b < 2 else (1.0 if b < max(3, n_bars - 2) else 0.58))

        # 1. Warm sustained pad chord
        _add(b_start, _pad(chord, bar_sec * 1.04, gain=(0.085 if style != "romvong" else 0.055) * intensity))

        # 2. Warm bass root note
        bass_f = chord[0] * 0.5
        if style == "romvong":
            _add(b_start, _pluck(bass_f, beat_sec * 1.4, gain=0.22 * intensity, bright=0.35))
            _add(b_start + beat_sec * 1.5, _pluck(chord[1] * 0.5, beat_sec * 0.9, gain=0.14 * intensity, bright=0.35))
            _add(b_start + beat_sec * 2.0, _pluck(bass_f * 1.25, beat_sec * 1.2, gain=0.18 * intensity, bright=0.35))
            _add(b_start + beat_sec * 3.0, _pluck(chord[1] * 0.5, beat_sec * 0.9, gain=0.16 * intensity, bright=0.35))
        else:
            _add(b_start, _pluck(bass_f, bar_sec * 0.95, gain=0.20 * intensity, bright=0.25))
            if intensity >= 0.9:
                _add(b_start + beat_sec * 2.0, _pluck(bass_f * 1.5, beat_sec * 1.8, gain=0.11 * intensity, bright=0.2))

        # 3. Guitar / Piano arpeggio fingerpicking pattern
        if style in ("acoustic", "acoustic_bright"):
            arp_idx = [0, 1, 2, 3, 2, 1, 2, 3]
            for s_i, ci in enumerate(arp_idx):
                t_pos = b_start + s_i * (beat_sec * 0.5)
                f_note = chord[ci % len(chord)]
                _add(t_pos, _pluck(f_note, beat_sec * 1.85, gain=(0.13 if s_i == 0 else 0.095) * intensity, bright=0.95 if style == "acoustic_bright" else 0.7))
        elif style == "piano":
            arp_idx = [0, 2, 1, 3, 2, 1, 3, 2]
            for s_i, ci in enumerate(arp_idx):
                t_pos = b_start + s_i * (beat_sec * 0.5)
                _add(t_pos, _pluck(chord[ci % len(chord)], beat_sec * 2.2, gain=0.11 * intensity, bright=0.55))
        elif style == "lofi":
            for bt in (0.0, 1.75, 2.5):
                for cf in chord:
                    _add(b_start + bt * beat_sec, _pluck(cf, beat_sec * 1.9, gain=0.055 * intensity, bright=0.45))
        else:  # romvong roneat/guitar strum
            for bt in (0.5, 1.5, 2.5, 3.5):
                for cf in chord[1:]:
                    _add(b_start + bt * beat_sec, _pluck(cf, beat_sec * 0.55, gain=0.055 * intensity, bright=1.2))

        # 4. Expressive Khmer pentatonic lead melody (enters cleanly after bar 0 intro)
        if b >= 1 and b < max(2, n_bars - 1):
            for k in range(4):
                m_idx = (b * 4 + k) % len(melody)
                # Leave occasional breathing pauses for emotional ballad phrasing
                if style != "romvong" and k == 3 and (b % 2 == 1):
                    continue
                mf = melody[m_idx]
                t_m = b_start + k * beat_sec + (0.0 if style == "romvong" else (0.0 if k % 2 == 0 else beat_sec * 0.02))
                lead_gain = (0.14 if style == "romvong" else 0.115) * intensity
                _add(t_m, _pluck(mf, beat_sec * (0.9 if style == "romvong" else 1.75), gain=lead_gain, bright=1.05 if style == "romvong" else 0.65))
                if style == "romvong" and (k % 2 == 0):
                    _add(t_m + beat_sec * 0.5, _pluck(melody[(m_idx + 1) % len(melody)], beat_sec * 0.45, gain=0.08 * intensity, bright=1.1))

        # 5. Gentle Percussion / Khmer Skor groove
        if b >= 1 and b < max(2, n_bars - 1):
            if style == "romvong":
                # Traditional-feeling upbeat Ramvong pulse
                _add(b_start, _kick(0.24 * intensity))
                _add(b_start + beat_sec * 1.0, _skor_rim(0.11 * intensity, freq=340.0))
                _add(b_start + beat_sec * 1.5, _skor_rim(0.07 * intensity, freq=260.0))
                _add(b_start + beat_sec * 2.0, _kick(0.20 * intensity))
                _add(b_start + beat_sec * 2.5, _skor_rim(0.08 * intensity, freq=290.0))
                _add(b_start + beat_sec * 3.0, _skor_rim(0.12 * intensity, freq=360.0))
                for sh_i in range(8):
                    _add(b_start + sh_i * beat_sec * 0.5, _shaker(0.032 * intensity))
            elif style == "lofi":
                _add(b_start, _kick(0.21 * intensity))
                _add(b_start + beat_sec * 1.0, _skor_rim(0.065 * intensity, freq=190.0))
                _add(b_start + beat_sec * 2.5, _kick(0.17 * intensity))
                _add(b_start + beat_sec * 3.0, _skor_rim(0.07 * intensity, freq=190.0))
                for sh_i in range(8):
                    _add(b_start + sh_i * beat_sec * 0.5, _shaker(0.022 * intensity))
            else:
                # Subtle soft emotional heartbeat kick on bar 1 & 3
                if b >= 2:
                    _add(b_start, _kick(0.14 * intensity))
                    _add(b_start + beat_sec * 2.0, _kick(0.09 * intensity))
                    _add(b_start + beat_sec * 3.0, _shaker(0.018 * intensity))

    # Optional subtle soft rain ambience bed for Rainy Night Piano
    if cfg.get("rain"):
        rain = rng.normal(0.0, 1.0, n_samples)
        # Smooth white noise into soft rain shower via boxcar filter
        kernel = np.ones(18, dtype=np.float64) / 18.0
        rain_soft = np.convolve(rain, kernel, mode="same") * 0.09
        sig += rain_soft

    # Normalize gently & add smooth intro/outro fades
    peak = float(np.max(np.abs(sig))) if n_samples > 0 else 1.0
    if peak > 1e-6:
        sig = (sig / peak) * 0.84
    fi = min(int(1.2 * sr), n_samples // 8)
    fo = min(int(3.2 * sr), n_samples // 5)
    if fi > 0:
        sig[:fi] *= np.linspace(0.0, 1.0, fi)
    if fo > 0:
        sig[-fo:] *= np.linspace(1.0, 0.0, fo)

    wav_tmp = out_audio_path + ".mv_raw.wav"
    with wave.open(wav_tmp, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(sig * 32767.0, -32768, 32767).astype(np.int16).tobytes())

    if out_audio_path.lower().endswith(".wav"):
        os.replace(wav_tmp, out_audio_path)
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-i", wav_tmp, "-af", "lowpass=f=7200,aecho=0.8:0.7:110|220:0.16|0.09", "-c:a", "libmp3lame", "-b:a", "192k", out_audio_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.path.exists(wav_tmp):
            os.remove(wav_tmp)


def extract_beat_and_amp_envelope(audio_path: str, total_frames: int, fps: int = 16) -> tuple[list[float], list[float]]:
    """Extract smooth energy envelope (amp) AND sharp drum/pluck onset peaks (beat) for MV animation sync."""
    import numpy as np
    try:
        sr = 16000
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", audio_path, "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"],
            capture_output=True,
            check=True,
        ).stdout
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if len(samples) == 0:
            return [0.0] * total_frames, [0.0] * total_frames
        spf = max(1, int(round(sr / fps)))
        amp_raw = np.zeros(total_frames, dtype=np.float32)
        for f in range(total_frames):
            c = samples[f * spf:(f + 1) * spf]
            if len(c) == 0:
                continue
            rms = float(np.sqrt(np.mean(c ** 2)))
            amp_raw[f] = rms
        max_rms = float(np.percentile(amp_raw, 96)) if total_frames > 4 else float(np.max(amp_raw))
        max_rms = max(1e-4, max_rms)
        amp_norm = np.clip(amp_raw / max_rms, 0.0, 1.0)
        # Smooth amp
        amp_sm = np.convolve(amp_norm, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
        # Positive onset diff for beat pulse
        diff = np.maximum(0.0, np.diff(amp_norm, prepend=amp_norm[0]))
        d_scale = max(0.05, float(np.percentile(diff, 95)))
        beat = np.clip((diff / d_scale) * 1.15, 0.0, 1.0)
        # Slight decay envelope so pulse feels snappy yet smooth
        beat_out = np.zeros_like(beat)
        cur = 0.0
        for i in range(total_frames):
            cur = max(float(beat[i]), cur * 0.62)
            beat_out[i] = cur
        return [round(float(x), 3) for x in amp_sm], [round(float(x), 3) for x in beat_out]
    except Exception:
        return [round(0.35 + 0.25 * math.sin(i * 0.35), 3) for i in range(total_frames)], [1.0 if i % 12 == 0 else 0.15 for i in range(total_frames)]


def _parse_mv_lyrics_lines(raw_lyrics: str, total_dur: float) -> list[dict]:
    """Parse LRC timestamped lyrics (`[00:05.20]line`) OR auto-time plain lines across the song duration."""
    txt = (raw_lyrics or "").strip()
    if not txt:
        return []
    lrc_re = re.compile(r"^\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]\s*(.+)$")
    lrc_items = []
    plain_lines = []
    for raw_ln in txt.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m = lrc_re.match(ln)
        if m:
            mm = int(m.group(1))
            ss = int(m.group(2))
            frac_s = m.group(3) or "0"
            frac = int(frac_s) / (1000.0 if len(frac_s) == 3 else (100.0 if len(frac_s) == 2 else 10.0))
            t_sec = mm * 60.0 + ss + frac
            content = m.group(4).strip()
            if content and t_sec < total_dur:
                lrc_items.append((t_sec, content))
        else:
            # Skip metadata tags like [ar:...] [ti:...]
            if re.match(r"^\[[a-zA-Z]{2}:.*\]$", ln):
                continue
            plain_lines.append(ln)

    if len(lrc_items) >= 2:
        lrc_items.sort(key=lambda x: x[0])
        out = []
        for idx, (st, content) in enumerate(lrc_items):
            et = lrc_items[idx + 1][0] if idx + 1 < len(lrc_items) else max(st + 2.5, total_dur - 1.5)
            et = min(total_dur, max(st + 1.0, et))
            out.append({"start": round(st, 2), "end": round(et, 2), "text": content})
        return out

    lines_use = plain_lines if plain_lines else [c for _, c in lrc_items]
    if not lines_use:
        return []
    intro_pad = min(2.2, total_dur * 0.05)
    outro_pad = min(3.2, total_dur * 0.07)
    usable = max(4.0, total_dur - intro_pad - outro_pad)
    weights = [max(4, len(_khmer_clusters(ln))) for ln in lines_use]
    w_sum = float(sum(weights))
    cur = intro_pad
    out = []
    for idx, (ln, w) in enumerate(zip(lines_use, weights)):
        seg = usable * (w / w_sum)
        st = cur
        et = (total_dur - outro_pad) if idx == len(lines_use) - 1 else (cur + seg)
        out.append({"start": round(st, 2), "end": round(max(st + 0.8, et), 2), "text": ln})
        cur = et
    return out


def _build_original_mv_lyrics(topic: str, mood: str, language: str = "km", target_lines: int = 12) -> list[str]:
    """100% original poetic Khmer or English MV lyric lines tailored to mood (never copies copyrighted songs)."""
    short_t = re.sub(r"\s+", " ", (topic or "").strip())[:36]
    if language == "en":
        pools = {
            "heartbreak": [
                "Under the quiet mango tree, we used to laugh the day away",
                "Now the golden breeze turns cold as you look the other way",
                "You walked along the village road holding someone else's hand",
                "Leaving footprints in the dust I still struggle to understand",
                "Inside this wooden house tonight, two bowls sit empty on the floor",
                "Only your photograph remains beside the shadows at the door",
                "Tears fall softly in the light, yet I am learning to breathe again",
                "Standing in the falling rain, washing out the quiet pain",
                "The orange sunset paints the fields where all our memories stay",
                "I sit alone upon this bench and let the longing drift away",
                "Underneath a thousand stars, a gentle stillness fills the night",
                "Walking down the lantern path toward a calm and brighter light",
            ],
            "romance": [
                "Morning sunlight warms the rice fields bathed in emerald green",
                "Your smile beside the lotus pond is the sweetest thing I've seen",
                "Underneath the shady banyan tree, time moves soft and slow",
                "Walking down the village lane where wildflowers gently grow",
                "Every breeze across the paddies whispers your gentle name",
                "Two shadows dancing side by side beneath the sunset flame",
                "Even when the clouds arrive and evening stars appear",
                "Every dream feels bright and warm whenever you are near",
                "Through every season coming by, our hearts beat clear and true",
                "Beneath the quiet moonlit sky, I only wish for you",
                "Lanterns glowing in the trees reflect inside your eyes",
                "Hand in hand we walk ahead toward tomorrow's skies",
            ],
            "joy": [
                "Hear the drum across the village calling everyone tonight",
                "Friends are gathering by the palms beneath the golden light",
                "Step together in a circle, lift your hands and sway",
                "Leave the worries far behind and smile the night away",
                "Laughter echoes down the lane past wooden houses bright",
                "Dancing underneath the stars until the morning light",
                "Spin around beneath the moon and let the music lead",
                "Happy hearts and open roads are all we ever need",
                "Waves of joy across the fields as evening breezes blow",
                "Every face is shining warm in lanterns' amber glow",
                "Raise a cheer for friendship true and memories we create",
                "Come and join the joyful dance before it gets too late",
            ],
        }
        key = "joy" if mood == "joy" else ("romance" if mood == "romance" else "heartbreak")
        lines = pools[key]
        return lines[:max(6, min(len(lines), target_lines))]

    pools_km = {
        "heartbreak": [
            "ក្រោមម្លប់ដើមឈើក្បែរវាលស្រែ យើងធ្លាប់សើចលេងសប្បាយជាមួយគ្នា",
            "ឥឡូវខ្យល់បក់នាំភាពត្រជាក់ ពេលអូនផ្លាស់ប្ដូរចិត្តឃ្លាតឆ្ងាយ",
            "អូនដើរកាត់ផ្លូវដីក្រហម ចាប់ដៃអ្នកថ្មីមិនងាកក្រោយ",
            "បន្សល់ទុកបងឈរម្នាក់ឯង ជាមួយដំណក់ទឹកភ្នែកស្ងាត់ៗ",
            "ក្នុងផ្ទះឈើចាស់នារាត្រីនេះ តុបាយនៅសល់តែចានទទេ",
            "កាន់រូបថតចាស់ផ្អឹបនឹងទ្រូង អារម្មណ៍ឈឺចាប់ពិបាកទ្រាំ",
            "ទឹកភ្នែកស្រក់ចុះកណ្ដាលពន្លឺ នឹកឃើញពាក្យសន្យាដែលរសាត់ទៅ",
            "ឈរកណ្ដាលវាលស្រែដែលស្ងប់ស្ងាត់ រៀនទទួលយកការពិតបន្តិចម្ដងៗ",
            "ព្រះអាទិត្យលិចពណ៌មាសក្រហម លាពណ៌វាលស្រែឱ្យកាន់តែស្រណោះ",
            "អង្គុយម្នាក់ឯងលើកៅអីឈើ បណ្ដោយអតីតកាលឱ្យរសាត់តាមខ្យល់",
            "ក្រោមមេឃរាត្រីពេញដោយផ្កាយ ពន្លឺអំពិលអំពែកហោះជុំវិញ",
            "ពេលនេះចិត្តបងស្ងប់ហើយ រីករាយនឹងដើរទៅមុខតែម្នាក់ឯង",
        ],
        "romance": [
            "ពន្លឺព្រះអាទិត្យនាពេលព្រឹក បំភ្លឺវាលស្រែពណ៌បៃតងខ្ចី",
            "ស្នាមញញឹមអូនក្បែរស្រះឈូក ធ្វើឱ្យបេះដូងបងកក់ក្ដៅ",
            "ក្រោមម្លប់ដើមឈើដ៏ត្រជាក់ យើងអង្គុយជជែកគ្នាមិនចេះណាយ",
            "ដើរលេងលើផ្លូវភូមិកំណើត ជាមួយផ្កាព្រៃរីកស្រស់បំព្រង",
            "ខ្យល់បក់រំភើយកាត់វាលស្រូវ ដូចចង់ខ្សឹបប្រាប់ថាស្រឡាញ់",
            "ពេលថ្ងៃរៀបលិចពណ៌មាសស្រទន់ ស្រមោលយើងពីរនៅជិតគ្នា",
            "ទោះថ្ងៃណាមានព្យុះឬភ្លៀងធ្លាក់ ក៏បងមិនដែលឃ្លាតពីអូនឡើយ",
            "គ្រប់ពេលដែលមានអូននៅក្បែរ ពិភពលោកនេះស្រស់ស្អាតជានិច្ច",
            "ផ្កាយពេញផ្ទៃមេឃនារាត្រី ក្លាយជាសាក្សីនៃសេចក្ដីស្នេហ៍",
            "កាន់ដៃគ្នាដើរឆ្លងកាត់ឧបសគ្គ រក្សាបេះដូងស្មោះរហូតតទៅ",
            "ពន្លឺភ្លើងផ្ទះឈើភ្លឺរះឡើង ដូចជាក្ដីសង្ឃឹមរបស់យើង",
            "អរគុណអូនដែលចូលមកក្នុងជីវិត ធ្វើឱ្យបងស្គាល់ពាក្យថាសុភមង្គល",
        ],
        "joy": [
            "សំឡេងស្គរលាន់ឮពេញភូមិ ហៅបងប្អូនមករាំលេងសប្បាយ",
            "មិត្តភក្តិជួបជុំក្រោមដើមត្នោត ញញឹមរីករាយក្រោមពន្លឺចន្ទ",
            "លើកដៃរាំវង់ជារង្វង់មូល បត់ជើងស្រាលៗតាមចង្វាក់ភ្លេង",
            "ទុករឿងកង្វល់ចោលមួយឡែក សើចក្អាកក្អាយភ្លេងកំពុងលេង",
            "ផ្ទះឈើខ្មែរភ្លឺដោយគោមមាស បំភ្លឺផ្លូវភូមិនារាត្រី",
            "រាំលេងជាមួយគ្នាគ្មាននឿយហត់ ចិត្តរីករាយដូចផ្កាកំពុងរីក",
            "ខ្យល់យប់បក់មកស្រទន់ៗ នាំក្លិនស្រូវថ្មីពេញវាលស្រែ",
            "បេះដូងយើងលោតតាមចង្វាក់ស្គរ បង្កើតអនុស្សាវរីយ៍មិនអាចបំភ្លេច",
            "ជួបជុំបងប្អូនស្រុកកំណើត គឺជាសុភមង្គលដ៏មានតម្លៃ",
            "ច្រៀងរាំក្រោមផ្កាយភ្លឺចិញ្ចាច ឱ្យយប់នេះកាន់តែមានន័យ",
            "មិត្តភាពពិតមិនដែលប្រែប្រួល ទោះពេលវេលាផ្លាស់ប្ដូរយ៉ាងណា",
            "តោះរាំទាំងអស់គ្នាឱ្យអស់ដៃ ស្វាគមន៍ថ្ងៃថ្មីដ៏ស្រស់ថ្លា",
        ],
    }
    key = "joy" if mood == "joy" else ("romance" if mood == "romance" else "heartbreak")
    lines = list(pools_km[key])
    return lines[:max(6, min(len(lines), target_lines))]


MV_VALID_SCENE_TYPES = (
    "tree_bench", "village_road", "house_interior", "rice_puddle",
    "sunset_bench", "night_house", "night_path", "rain_bridge", "lotus_pond",
)
MV_VALID_TODS = ("day", "afternoon", "sunset", "rain", "night")
MV_VALID_EMOTIONS = (
    "happy", "in_love", "shocked", "heartbroken", "crying",
    "angry", "lonely", "sad", "peaceful",
)
MV_VALID_ACTIONS = (
    "sit_together", "walk_together", "hand_hold_leave", "walk_away",
    "table_slam", "stand_stove", "stand_puddle", "walk_alone",
    "hold_photo", "sit_alone", "back_view_stars", "dance",
)
MV_VALID_CAMERAS = ("wide", "medium", "spotlight_zoom", "pullback", "slow_pan")
MV_VALID_FX = ("fireflies", "rain", "falling_leaves", "hearts", "golden_dust")


def _infer_mv_scene_from_lyric(text: str, prog: float, mood: str, default_fx: str) -> dict:
    """Smart keyword-matched fallback scene when Gemini API is unavailable (never mismatches rain/house/photo/rice)."""
    t = (text or "").lower()
    # Default time-of-day progression across song
    if prog < 0.25:
        tod = "day"
    elif prog < 0.58:
        tod = "afternoon"
    elif prog < 0.78:
        tod = "sunset"
    else:
        tod = "night"

    sc_type, emo, action, cam, spot, show_p, show_r, fx = (
        "village_road", "sad" if mood not in ("joy", "romance") else "happy",
        "walk_alone" if mood not in ("joy", "romance") else "walk_together",
        "medium", False, (mood in ("joy", "romance")), False, default_fx,
    )

    if any(w in t for w in ("រាំ", "ស្គរ", "dance", "drum", "circle", "party", "សប្បាយរាំ")):
        sc_type, emo, action, cam, show_p, fx = (
            "night_house" if tod == "night" else ("lotus_pond" if tod == "sunset" else "tree_bench"),
            "happy", "dance", "wide", True, "golden_dust",
        )
    elif any(w in t for w in ("ភ្លៀង", "rain", "ព្យុះ", "storm", "ស្ពាន", "bridge")):
        tod, sc_type, emo, action, cam, show_p, fx = (
            "rain", "rain_bridge", "lonely" if mood != "romance" else "in_love",
            "walk_alone" if mood != "romance" else "walk_together", "medium", (mood == "romance"), "rain",
        )
    elif any(w in t for w in ("រូបថត", "photo", "picture", "ទឹកភ្នែក", "យំ", "cry", "tear")):
        sc_type, emo, action, cam, spot, show_p, fx = (
            "house_interior", "crying", "hold_photo", "spotlight_zoom", True, False, "fireflies" if tod == "night" else "golden_dust",
        )
    elif any(w in t for w in ("ខឹង", "កំហឹង", "គោះតុ", "angry", "betray", "cheat", "lie", "កុហក")):
        sc_type, emo, action, cam, spot, show_p, fx = (
            "house_interior", "angry", "table_slam", "medium", False, False, "golden_dust",
        )
    elif any(w in t for w in ("ផ្ទះឈើ", "ចាន", "តុបាយ", "ចង្ក្រាន", "bowl", "table", "stove", "wooden house", "home", "room", "door")):
        sc_type, emo, action, cam, spot, show_p = (
            "house_interior", "sad" if mood != "romance" else "peaceful",
            "stand_stove" if any(w in t for w in ("ចង្ក្រាន", "stove", "ផ្សែង", "smoke")) else ("hold_photo" if tod == "night" and mood != "romance" else "sit_alone"),
            "spotlight_zoom" if tod == "night" else "medium", (tod == "night"), False,
        )
    elif any(w in t for w in ("អ្នកថ្មី", "ចាប់ដៃ", "ឃ្លាត", "someone else", "holding", "leave", "left me", "walked away", "មិនងាកក្រោយ")):
        sc_type, emo, action, cam, show_p, show_r = (
            "village_road", "heartbroken" if prog >= 0.25 else "shocked",
            "walk_away" if any(w in t for w in ("មិនងាកក្រោយ", "gone", "away", "distant")) else "hand_hold_leave",
            "medium", True, True,
        )
    elif any(w in t for w in ("ស្រះឈូក", "lotus", "pond", "ទឹក")):
        sc_type, emo, action, cam, show_p, fx = (
            "lotus_pond", "in_love" if mood == "romance" else ("peaceful" if tod == "night" else "lonely"),
            "sit_together" if mood == "romance" else "stand_puddle", "wide", (mood == "romance"),
            "hearts" if mood == "romance" else default_fx,
        )
    elif any(w in t for w in ("វាលស្រែ", "rice", "paddy", "puddle", "ថ្លុកទឹក", "fields")):
        sc_type, emo, action, cam, show_p = (
            "rice_puddle" if mood != "romance" else "tree_bench",
            "lonely" if mood not in ("joy", "romance") else "happy",
            "stand_puddle" if mood != "romance" else "walk_together", "medium", (mood == "romance"),
        )
    elif any(w in t for w in ("ព្រះអាទិត្យលិច", "ថ្ងៃលិច", "sunset", "ល្ងាច", "golden")):
        tod, sc_type, emo, action, cam, show_p, fx = (
            "sunset", "sunset_bench", "sad" if mood not in ("joy", "romance") else "in_love",
            "sit_alone" if mood not in ("joy", "romance") else "sit_together", "wide", (mood in ("joy", "romance")), "falling_leaves",
        )
    elif any(w in t for w in ("កៅអី", "ដើមឈើ", "bench", "mango", "banyan", "tree", "ធ្លាប់សើច", "used to")):
        sc_type, emo, action, cam, show_p = (
            "sunset_bench" if tod == "sunset" else "tree_bench",
            "happy" if (prog < 0.25 or mood in ("joy", "romance")) else "sad",
            "sit_together" if (prog < 0.25 or mood in ("joy", "romance")) else "sit_alone",
            "wide" if prog < 0.15 else "medium", (prog < 0.25 or mood in ("joy", "romance")),
        )
    elif any(w in t for w in ("ផ្កាយ", "រាត្រី", "យប់", "អំពិលអំពែក", "star", "night", "moon", "lantern", "firefl", "ស្ងប់")):
        tod = "night"
        sc_type = "night_path" if (prog >= 0.72 or any(w in t for w in ("ផ្លូវ", "path", "ទៅមុខ", "ahead", "walk"))) else "night_house"
        emo = "peaceful" if prog >= 0.75 or mood in ("romance", "peaceful_night") else "lonely"
        action = "back_view_stars" if sc_type == "night_path" else ("sit_together" if mood == "romance" else "sit_alone")
        cam = "pullback" if sc_type == "night_path" else "medium"
        fx = "fireflies"
    elif any(w in t for w in ("ញញឹម", "ស្នេហ៍", "ស្រឡាញ់", "smile", "love", "sweet", "heart", "កក់ក្ដៅ")):
        emo, action, show_p, fx = "in_love", "sit_together", True, "hearts"
        sc_type = "lotus_pond" if tod == "day" else ("sunset_bench" if tod == "sunset" else "tree_bench")
    elif mood == "joy":
        sc_type, emo, action, cam, show_p, fx = "tree_bench", "happy", "dance", "wide", True, "golden_dust"

    return {
        "scene_type": sc_type,
        "time_of_day": tod,
        "emotion": emo,
        "action": action,
        "camera": cam,
        "spotlight": bool(spot),
        "show_partner": bool(show_p),
        "show_rival": bool(show_r),
        "fx": fx,
    }


def _generate_mv_storyboard_with_ai(
    gemini_api_key: str,
    topic: str,
    mood: str,
    language: str,
    target_lines: int,
    claude_api_key: Optional[str] = None,
    existing_lyrics: Optional[list[str]] = None,
    theme: str = "auto",
    fx_pref: str = "auto",
    cast_style: str = "village_original",
) -> tuple[list[dict], str]:
    """Use Gemini (multi-model fallback) or Claude to write title-matched ORIGINAL lyrics AND 1-to-1 custom 2D MV scenes.

    Returns (items, fallback_reason). Empty fallback_reason means AI succeeded!
    """
    from google import genai

    has_existing = bool(existing_lyrics and len(existing_lyrics) > 0)
    n_items = len(existing_lyrics) if has_existing else max(6, min(20, int(target_lines)))
    lang_desc = "English" if language == "en" else "natural poetic Khmer (ភាសាខ្មែរកំណាព្យទំនើប)"
    solo_note = "ONLY 1 solo hero character (set show_partner=false, show_rival=false on all scenes)." if cast_style == "solo_dreamer" else "Hero plus optional partner/rival characters matching the story."

    if has_existing:
        numbered = "\n".join([f"  {i+1}. {ln}" for i, ln in enumerate(existing_lyrics)])
        prompt = f"""You are a creative Cambodian 2D Animated Music Video Director.
Song Title / Topic: "{topic}"
Mood: "{mood}" | Theme preference: "{theme}" | Cast rule: {solo_note}

Design EXACTLY ONE matching 2D visual scene (1-to-1) for EACH of these {n_items} lyric lines (keep the exact `"lyric"` text UNCHANGED):
{numbered}

ALLOWED ENUM VALUES (strictly pick from these exact strings):
- `"scene_type"`: "tree_bench" | "village_road" | "house_interior" | "rice_puddle" | "sunset_bench" | "night_house" | "night_path" | "rain_bridge" | "lotus_pond"
- `"time_of_day"`: "day" | "afternoon" | "sunset" | "rain" | "night"
- `"emotion"`: "happy" | "in_love" | "shocked" | "heartbroken" | "crying" | "angry" | "lonely" | "sad" | "peaceful"
- `"action"`: "sit_together" | "walk_together" | "hand_hold_leave" | "walk_away" | "table_slam" | "stand_stove" | "stand_puddle" | "walk_alone" | "hold_photo" | "sit_alone" | "back_view_stars" | "dance"
- `"camera"`: "wide" | "medium" | "spotlight_zoom" | "pullback" | "slow_pan"
- `"fx"`: "fireflies" | "rain" | "falling_leaves" | "hearts" | "golden_dust"

RULES:
- Match EVERY line's visual scene directly to the exact meaning/imagery of that lyric line (do NOT use crying/photo when the lyric talks about nature/walking/dancing!).
- Progress naturally in time/mood across the song and vary consecutive shots so the video feels alive and cinematic.
- Return ONLY a valid JSON array of {n_items} objects:
[
  {{"line": 1, "lyric": "<exact line>", "scene_type": "tree_bench", "time_of_day": "day", "emotion": "happy", "action": "sit_together", "camera": "wide", "spotlight": false, "show_partner": true, "show_rival": false, "fx": "golden_dust"}}
]"""
    else:
        prompt = f"""You are a gifted Cambodian Songwriter & 2D Animated Music Video Director.
Write {n_items} 100% ORIGINAL, deeply emotional, poetic song lyric lines in {lang_desc} specifically tailored to this exact song title & theme:
Song Title / Topic: "{topic}"
Mood: "{mood}" | Theme preference: "{theme}" | Cast rule: {solo_note}

AND design EXACTLY ONE matching 2D animated scene (1-to-1) for each lyric line!

ALLOWED ENUM VALUES (strictly pick from these exact strings):
- `"scene_type"`: "tree_bench" | "village_road" | "house_interior" | "rice_puddle" | "sunset_bench" | "night_house" | "night_path" | "rain_bridge" | "lotus_pond"
- `"time_of_day"`: "day" | "afternoon" | "sunset" | "rain" | "night"
- `"emotion"`: "happy" | "in_love" | "shocked" | "heartbroken" | "crying" | "angry" | "lonely" | "sad" | "peaceful"
- `"action"`: "sit_together" | "walk_together" | "hand_hold_leave" | "walk_away" | "table_slam" | "stand_stove" | "stand_puddle" | "walk_alone" | "hold_photo" | "sit_alone" | "back_view_stars" | "dance"
- `"camera"`: "wide" | "medium" | "spotlight_zoom" | "pullback" | "slow_pan"
- `"fx"`: "fireflies" | "rain" | "falling_leaves" | "hearts" | "golden_dust"

STRICT CREATIVITY & ORIGINALITY RULES:
1. EVERY lyric line MUST reflect the REAL meaning of "{topic}" (e.g., if the title is about standing strong alone after heartbreak, build a genuine arc from memory -> pain -> strength/healing -> peaceful independence!).
2. NEVER reuse generic cliché lines like "ក្រោមម្លប់ដើមឈើក្បែរវាលស្រែ យើងធ្លាប់សើចលេងសប្បាយជាមួយគ្នា" and NEVER copy any existing famous copyrighted song.
3. Keep each line singable and concise (6 to 12 words).
4. Make each line's visual scene match the exact imagery of THAT lyric line (nature -> outdoor, crying/memory photo -> house_interior + spotlight, walking onward -> night_path/village_road, rain -> rain_bridge, sunset -> sunset_bench, dancing -> dance, etc.).
5. Vary `scene_type`, `action`, `camera`, and `time_of_day` across consecutive shots so the MV feels cinematic.

Return ONLY a valid JSON array of {n_items} objects:
[
  {{"line": 1, "lyric": "...", "scene_type": "tree_bench", "time_of_day": "day", "emotion": "peaceful", "action": "sit_alone", "camera": "wide", "spotlight": false, "show_partner": false, "show_rival": false, "fx": "golden_dust"}}
]"""

    fallback_reason = ""
    raw_arr = None
    has_claude = bool(claude_api_key and claude_api_key.strip())
    has_gemini = bool(gemini_api_key and gemini_api_key.strip())

    if not has_gemini and not has_claude:
        fallback_reason = "មិនទាន់បានដាក់ Gemini API Key (ប្រើទំនុកគំរូបម្រុង)"
    else:
        if has_claude:
            raw_arr = _call_claude_storyboard(claude_api_key, prompt)
        if not raw_arr and has_gemini:
            try:
                client = genai.Client(api_key=gemini_api_key.strip())
                raw_arr = _call_gemini_storyboard_batch(client, prompt, temperature=0.25)
            except Exception as ex:
                es = str(ex)
                print(f"[MV AI Storyboard Error] {es[:220]}")
                if "GEMINI_KEY_INVALID" in es:
                    fallback_reason = "Gemini API Key មិនត្រឹមត្រូវ (ប្រើទំនុកគំរូបម្រុង)"
                elif "429" in es or "RESOURCE_EXHAUSTED" in es:
                    fallback_reason = "Gemini API Key អស់កូតា 429 (ប្រើទំនុកគំរូបម្រុង)"
                else:
                    fallback_reason = "Gemini API រអាក់រអួល (ប្រើទំនុកគំរូបម្រុង)"

    if isinstance(raw_arr, list) and len(raw_arr) >= max(1, min(4, n_items)):
        sanitized = []
        for idx in range(min(n_items, len(raw_arr))):
            obj = raw_arr[idx]
            if not isinstance(obj, dict):
                obj = {"lyric": str(obj)}
            if has_existing:
                lyr = existing_lyrics[idx]
            else:
                lyr = re.sub(r"\s+", " ", str(obj.get("lyric") or obj.get("text") or "")).strip()
            if not lyr:
                continue
            sc_type = str(obj.get("scene_type") or "").strip().lower()
            tod = str(obj.get("time_of_day") or "").strip().lower()
            emo = str(obj.get("emotion") or "").strip().lower()
            action = str(obj.get("action") or "").strip().lower()
            cam = str(obj.get("camera") or "").strip().lower()
            fx = str(obj.get("fx") or "").strip().lower()
            inferred = _infer_mv_scene_from_lyric(lyr, idx / float(max(1, n_items - 1)), mood, MV_SONG_PRESETS.get("khmer_acoustic_sad")["fx"])
            sanitized.append({
                "lyric": lyr,
                "scene_type": sc_type if sc_type in MV_VALID_SCENE_TYPES else inferred["scene_type"],
                "time_of_day": tod if tod in MV_VALID_TODS else inferred["time_of_day"],
                "emotion": emo if emo in MV_VALID_EMOTIONS else inferred["emotion"],
                "action": action if action in MV_VALID_ACTIONS else inferred["action"],
                "camera": cam if cam in MV_VALID_CAMERAS else inferred["camera"],
                "spotlight": bool(obj.get("spotlight", inferred["spotlight"])),
                "show_partner": bool(obj.get("show_partner", inferred["show_partner"])),
                "show_rival": bool(obj.get("show_rival", inferred["show_rival"])),
                "fx": fx if fx in MV_VALID_FX else inferred["fx"],
            })
        if len(sanitized) >= max(1, min(4, n_items)):
            # If user passed existing_lyrics and AI returned slightly fewer, pad trailing lines with keyword inference
            if has_existing and len(sanitized) < len(existing_lyrics):
                for j in range(len(sanitized), len(existing_lyrics)):
                    inf = _infer_mv_scene_from_lyric(existing_lyrics[j], j / float(max(1, len(existing_lyrics) - 1)), mood, "fireflies")
                    inf["lyric"] = existing_lyrics[j]
                    sanitized.append(inf)
            return sanitized, ""

    if not fallback_reason:
        fallback_reason = f"AI ឆ្លើយទម្រង់ JSON មិនគ្រប់ជួរ ({len(raw_arr) if isinstance(raw_arr, list) else 0}/{n_items}) — ប្រើទំនុកគំរូបម្រុង"

    fb_lines = existing_lyrics if has_existing else _build_original_mv_lyrics(topic, mood, language, n_items)
    fb_items = []
    for j, ln in enumerate(fb_lines):
        inf = _infer_mv_scene_from_lyric(ln, j / float(max(1, len(fb_lines) - 1)), mood, "fireflies")
        inf["lyric"] = ln
        fb_items.append(inf)
    return fb_items, fallback_reason


def _generate_mv_lyrics_with_ai(gemini_api_key: str, topic: str, mood: str, language: str, target_lines: int) -> list[str]:
    """Backwards-compatible helper returning only lyric strings via the upgraded multi-model AI director."""
    items, _warn = _generate_mv_storyboard_with_ai(gemini_api_key, topic, mood, language, target_lines)
    return [x["lyric"] for x in items] if items else _build_original_mv_lyrics(topic, mood, language, target_lines)


def _plan_mv_scenes(
    lyric_entries: list[dict],
    total_dur: float,
    theme: str,
    fx_pref: str,
    song_preset: str,
    ai_scene_plan: Optional[list[dict]] = None,
    cast_style: str = "village_original",
) -> list[dict]:
    """Build gap-free 2D MV scenes aligned 1-to-1 with each lyric line & AI scene direction (or keyword fallback)."""
    preset_cfg = MV_SONG_PRESETS.get(song_preset, MV_SONG_PRESETS["khmer_acoustic_sad"])
    mood = preset_cfg["mood"]
    eff_theme = preset_cfg["theme"] if theme == "auto" else theme
    eff_fx = preset_cfg["fx"] if fx_pref == "auto" else fx_pref
    is_solo = (cast_style == "solo_dreamer")

    if not lyric_entries:
        lyric_entries = [{"start": 1.6, "end": max(3.6, total_dur - 2.0), "text": ""}]

    # Ensure 1-to-1 visual scene coverage whenever we have <= 22 lyric lines (zero lyric/picture drift!)
    if len(lyric_entries) <= 22:
        boundaries = [0.0]
        for i in range(1, len(lyric_entries)):
            prev_b = boundaries[-1]
            cand_b = float(lyric_entries[i]["start"])
            boundaries.append(max(prev_b + 0.8, min(total_dur - 0.8 * (len(lyric_entries) - i), cand_b)))
        boundaries.append(total_dur)
        grouped = [
            {"start": boundaries[i], "end": boundaries[i + 1], "lyrics": [lyric_entries[i]], "plan_idx": i}
            for i in range(len(lyric_entries))
        ]
    else:
        # Very long songs (>22 lines): pack cleanly into ~18 shots
        n_shots = 18
        step = total_dur / float(n_shots)
        grouped = []
        for i in range(n_shots):
            st, et = i * step, (i + 1) * step
            sls = [ly for ly in lyric_entries if (ly["end"] > st + 0.05) and (ly["start"] < et - 0.05)]
            p_idx = min(len(lyric_entries) - 1, int(round((i / float(max(1, n_shots - 1))) * (len(lyric_entries) - 1))))
            grouped.append({"start": st, "end": et, "lyrics": sls, "plan_idx": p_idx})

    # Optional explicit theme mood bias when user overrides `mv_theme`
    theme_tod_bias = {
        "rainy_night": "rain",
        "sunset_nostalgia": "sunset",
        "romvong_joy": None,
        "love_blossom": None,
        "heartbreak_village": None,
    }.get(eff_theme)

    scenes = []
    num_s = len(grouped)
    for i, grp in enumerate(grouped):
        st, et = float(grp["start"]), float(grp["end"])
        if et - st < 0.8:
            continue
        prog = i / float(max(1, num_s - 1))
        p_idx = grp["plan_idx"]
        joined_ly = " ".join(ly["text"] for ly in grp["lyrics"]).strip()

        if ai_scene_plan and p_idx < len(ai_scene_plan):
            spec = dict(ai_scene_plan[p_idx])
        else:
            spec = _infer_mv_scene_from_lyric(joined_ly, prog, mood, eff_fx)

        sc_type = spec.get("scene_type") if spec.get("scene_type") in MV_VALID_SCENE_TYPES else "village_road"
        tod = spec.get("time_of_day") if spec.get("time_of_day") in MV_VALID_TODS else ("night" if prog > 0.72 else "afternoon")
        emo = spec.get("emotion") if spec.get("emotion") in MV_VALID_EMOTIONS else "sad"
        action = spec.get("action") if spec.get("action") in MV_VALID_ACTIONS else "walk_alone"
        cam = spec.get("camera") if spec.get("camera") in MV_VALID_CAMERAS else "medium"
        spot = bool(spec.get("spotlight", False))
        show_p = False if is_solo else bool(spec.get("show_partner", False))
        show_r = False if is_solo else bool(spec.get("show_rival", False))
        sc_fx = spec.get("fx") if spec.get("fx") in MV_VALID_FX else eff_fx

        # Respect explicit user overrides for theme / FX
        if theme != "auto":
            if eff_theme == "rainy_night" and tod in ("day", "afternoon"):
                tod = "rain"
                if sc_type in ("tree_bench", "village_road", "sunset_bench"):
                    sc_type = "rain_bridge"
            elif eff_theme == "romvong_joy" and action in ("hold_photo", "table_slam", "stand_puddle"):
                action, emo = "dance", "happy"
            elif eff_theme == "love_blossom" and emo in ("crying", "angry", "heartbroken"):
                emo, action = "in_love", "sit_together"
                show_p = (not is_solo)
            elif theme_tod_bias == "sunset" and tod == "afternoon" and 0.35 <= prog <= 0.78:
                tod = "sunset"

        if fx_pref != "auto":
            sc_fx = fx_pref
        elif tod == "rain":
            sc_fx = "rain"
        elif tod == "night" and sc_fx == "golden_dust":
            sc_fx = "fireflies"

        # Guarantee coherent character/action pairings
        if action in ("hand_hold_leave", "walk_away") and not show_p:
            action = "walk_alone"
        if action in ("sit_together", "walk_together") and not show_p:
            action = "sit_alone" if action == "sit_together" else "walk_alone"
        if action == "hold_photo" and sc_type != "house_interior":
            sc_type = "house_interior"
            spot = True

        # Lyric timing relative to THIS scene (0 .. dur)
        rel_lyrics = []
        for ly in grp["lyrics"]:
            rel_st = max(0.0, float(ly["start"]) - st)
            rel_et = min(et - st, float(ly["end"]) - st)
            if rel_et - rel_st > 0.25 and ly.get("text"):
                rel_lyrics.append({"s": round(rel_st, 2), "e": round(rel_et, 2), "t": ly["text"]})

        scenes.append({
            "idx": len(scenes),
            "start": round(st, 2),
            "end": round(et, 2),
            "dur": round(et - st, 2),
            "scene_type": sc_type,
            "time_of_day": tod,
            "emotion": emo,
            "action": action,
            "camera": cam,
            "spotlight": spot,
            "show_partner": show_p,
            "show_rival": show_r,
            "fx": sc_fx,
            "lyrics": rel_lyrics,
            "is_first": (i == 0),
            "is_last": (i == num_s - 1),
        })
    return scenes


def _get_mv_cast_palette(cast_style: str, seed: int) -> dict:
    """Return 100% original character color palettes with subtle unique variation per video."""
    cs = (cast_style or "village_original").strip().lower()
    if cs == "modern_youth":
        hero_shirts = ["#3B82F6", "#0D9488", "#6366F1", "#EA580C"]
        part_tops = ["#F472B6", "#FB7185", "#A78BFA", "#38BDF8"]
        part_skirts = ["#334155", "#1E3A8A", "#4C1D95", "#0F766E"]
        return {
            "hero_skin": "#F2C199",
            "hero_shirt": hero_shirts[seed % len(hero_shirts)],
            "hero_pants": "#1E293B",
            "hero_krama": "#E11D48",
            "hero_hat": "cap",
            "hero_patched": False,
            "part_skin": "#F7D3B5",
            "part_top": part_tops[seed % len(part_tops)],
            "part_skirt": part_skirts[seed % len(part_skirts)],
            "rival_shirt": "#1F2937",
            "rival_beard": False,
            "solo_only": False,
        }
    if cs == "classic_romance":
        hero_shirts = ["#FEF3C7", "#E0E7FF", "#ECFDF5"]
        part_tops = ["#059669", "#D97706", "#BE123C"]
        part_skirts = ["#7C2D12", "#4C1D95", "#1E3A8A"]
        return {
            "hero_skin": "#E6B185",
            "hero_shirt": hero_shirts[seed % len(hero_shirts)],
            "hero_pants": "#451A03",
            "hero_krama": "#B45309",
            "hero_hat": "none",
            "hero_patched": False,
            "part_skin": "#F3C7A3",
            "part_top": part_tops[seed % len(part_tops)],
            "part_skirt": part_skirts[seed % len(part_skirts)],
            "rival_shirt": "#881337",
            "rival_beard": True,
            "solo_only": False,
        }
    if cs == "solo_dreamer":
        return {
            "hero_skin": "#EBB88F",
            "hero_shirt": ["#0F766E", "#1D4ED8", "#9A3412"][seed % 3],
            "hero_pants": "#1F2937",
            "hero_krama": "#F59E0B",
            "hero_hat": "straw",
            "hero_patched": False,
            "part_skin": "#F5CBA7",
            "part_top": "#F472B6",
            "part_skirt": "#581C87",
            "rival_shirt": "#7F1D1D",
            "rival_beard": False,
            "solo_only": True,
        }
    # Default: village_original — cute Cambodian countryside aesthetic with UNIQUE outfit variation per job!
    variants = [
        ("#F8FAFC", "#0F766E", "#2563EB", "#581C87", "#7F1D1D"),
        ("#E0F2FE", "#BE123C", "#F472B6", "#6D28D9", "#713F12"),
        ("#FEF3C7", "#1D4ED8", "#FB7185", "#0F766E", "#4C1D95"),
        ("#ECFDF5", "#DC2626", "#F9A8D4", "#3730A3", "#881337"),
    ]
    hs, hk, pt, ps, rs = variants[seed % len(variants)]
    return {
        "hero_skin": "#E5AF82",
        "hero_shirt": hs,
        "hero_pants": "#3F352E",
        "hero_krama": hk,
        "hero_hat": "straw",
        "hero_patched": True,
        "part_skin": "#F4C9A5",
        "part_top": pt,
        "part_skirt": ps,
        "rival_shirt": rs,
        "rival_beard": True,
        "solo_only": False,
    }


def _mv_sky_colors(tod: str) -> tuple[str, str, str, str]:
    if tod == "night":
        return ("#0B1226", "#1C2B4A", "#373056", "#889B54")
    if tod == "sunset":
        return ("#C2410C", "#EA580C", "#FBBF24", "#5F7230")
    if tod == "rain":
        return ("#1E293B", "#334155", "#64748B", "#365336")
    if tod == "afternoon":
        return ("#6B93AD", "#C7D2B8", "#E6D2A2", "#6F9E4A")
    return ("#8FB9CE", "#DDE4C4", "#F4E4B4", "#7BB04C")


def _build_mv_char_svg(
    cid: str,
    role: str,
    pal: dict,
    x: float,
    y: float,
    scale: float,
    emotion: str = "happy",
    sitting: bool = False,
    back_view: bool = False,
    holding_photo: bool = False,
) -> str:
    """Cute, expressive 2D Cambodian cartoon character (bold dark outlines, blinking, tears, back-view, photo prop)."""
    ink = "#231914"
    sw = "4.2"

    if role == "hero":
        skin, top, pants, krama, hat = pal["hero_skin"], pal["hero_shirt"], pal["hero_pants"], pal["hero_krama"], pal["hero_hat"]
        is_fem, is_rival = False, False
    elif role == "partner":
        skin, top, pants, krama, hat = pal["part_skin"], pal["part_top"], pal["part_skirt"], "", "flower"
        is_fem, is_rival = True, False
    else:
        skin, top, pants, krama, hat = "#DC9E72", pal["rival_shirt"], "#2D2420", "", "none"
        is_fem, is_rival = False, True

    # Headgear / Hair
    hair_back = ""
    if is_fem:
        hair_back = f'<path d="M-54 -138 C-58 -212, 58 -212, 54 -138 L62 -66 Q0 -44 -62 -66 Z" fill="#2A1D18" stroke="{ink}" stroke-width="{sw}" stroke-linejoin="round"/>'
    elif is_rival:
        hair_back = f'<path d="M-52 -140 C-56 -210, 56 -210, 52 -140 L54 -82 Q0 -62 -54 -82 Z" fill="#1F1612" stroke="{ink}" stroke-width="{sw}"/>'

    hat_svg = ""
    if hat == "straw" and not is_fem and not is_rival:
        hat_svg = (
            f'<ellipse cx="0" cy="-168" rx="84" ry="20" fill="#E8D28B" stroke="{ink}" stroke-width="{sw}"/>'
            f'<path d="M-48 -172 C-46 -222, 46 -222, 48 -172 Z" fill="#DFC678" stroke="{ink}" stroke-width="{sw}"/>'
            f'<path d="M-46 -180 Q0 -168 46 -180 L47 -168 Q0 -156 -47 -168 Z" fill="{krama}" stroke="{ink}" stroke-width="3"/>'
            '<path d="M-24 -208 L-28 -174 M0 -212 L0 -172 M24 -208 L28 -174" stroke="#B6994D" stroke-width="2" opacity="0.65"/>'
        )
    elif hat == "cap" and not is_fem:
        hat_svg = (
            f'<path d="M-48 -166 C-46 -210, 46 -210, 48 -166 Z" fill="#1E293B" stroke="{ink}" stroke-width="{sw}"/>'
            f'<path d="M-52 -166 L66 -160 Q58 -150 -48 -154 Z" fill="#0F172A" stroke="{ink}" stroke-width="3.5"/>'
        )
    elif hat == "flower" and is_fem:
        hat_svg = (
            '<path d="M-48 -164 C-44 -212, 44 -212, 48 -164 Q0 -184 -48 -164 Z" fill="#2A1D18" stroke="#1E1612" stroke-width="3"/>'
            '<g transform="translate(36,-172)"><circle cx="0" cy="0" r="8" fill="#FEF08A" stroke="#231914" stroke-width="2"/>'
            '<circle cx="-7" cy="-4" r="5" fill="#FFFFFF"/><circle cx="7" cy="-4" r="5" fill="#FFFFFF"/>'
            '<circle cx="-6" cy="6" r="5" fill="#FFFFFF"/><circle cx="6" cy="6" r="5" fill="#FFFFFF"/>'
            '<circle cx="0" cy="0" r="3.5" fill="#F59E0B"/></g>'
        )
    else:
        hat_svg = f'<path d="M-49 -158 C-48 -206, 48 -206, 49 -158 Q0 -180 -49 -158 Z" fill="#231914" stroke="{ink}" stroke-width="3.5"/>'

    # Neckwear (checkered Khmer krama scarf)
    krama_svg = ""
    if krama and not back_view:
        krama_svg = (
            f'<g id="{cid}-krama">'
            f'<path d="M-32 -96 Q0 -76 32 -96 L35 -78 Q0 -60 -35 -78 Z" fill="{krama}" stroke="{ink}" stroke-width="3.5"/>'
            '<path d="M-22 -90 L-22 -70 M-8 -85 L-8 -65 M8 -85 L8 -65 M22 -90 L22 -70" stroke="#FFFFFF" stroke-width="2.5" opacity="0.8"/>'
            f'<path d="M-18 -72 L-22 -36 L-8 -36 L-4 -70 Z" fill="{krama}" stroke="{ink}" stroke-width="3"/>'
            '</g>'
        )
    elif krama and back_view:
        krama_svg = f'<path d="M-32 -96 Q0 -80 32 -96 L34 -78 Q0 -64 -34 -78 Z" fill="{krama}" stroke="{ink}" stroke-width="3.5"/>'

    # Clothes
    patch_svg = ""
    if role == "hero" and pal.get("hero_patched") and not back_view:
        patch_svg = (
            '<ellipse cx="-18" cy="-42" rx="14" ry="12" fill="#D4CFC5" opacity="0.55"/>'
            '<ellipse cx="20" cy="-24" rx="11" ry="10" fill="#CFC8BD" opacity="0.5"/>'
        )

    if is_fem:
        torso_svg = (
            f'<path d="M-34 -96 L34 -96 L38 -20 Q0 -12 -38 -20 Z" fill="{top}" stroke="{ink}" stroke-width="{sw}" stroke-linejoin="round"/>'
            f'<path d="M-36 -22 L36 -22 L42 36 Q0 42 -42 36 Z" fill="{pants}" stroke="{ink}" stroke-width="{sw}" stroke-linejoin="round"/>'
            '<path d="M-37 0 L37 0 M-39 18 L39 18" stroke="#F59E0B" stroke-width="2.5" opacity="0.72" stroke-dasharray="8 6"/>'
        )
    elif is_rival:
        torso_svg = (
            f'<rect x="-38" y="-96" width="76" height="82" rx="18" fill="{top}" stroke="{ink}" stroke-width="{sw}"/>'
            '<circle cx="0" cy="-76" r="3.5" fill="#FACC15"/><circle cx="0" cy="-58" r="3.5" fill="#FACC15"/><circle cx="0" cy="-40" r="3.5" fill="#FACC15"/>'
        )
    else:
        torso_svg = (
            f'<rect x="-35" y="-96" width="70" height="82" rx="20" fill="{top}" stroke="{ink}" stroke-width="{sw}"/>'
            f'{patch_svg}'
        )

    # Legs (sitting vs standing)
    if sitting:
        legs_svg = (
            f'<g id="{cid}-leg-l" transform="translate(-18,-18)"><rect x="-12" y="0" width="24" height="36" rx="10" fill="{pants}" stroke="{ink}" stroke-width="3.8"/>'
            f'<ellipse cx="0" cy="40" rx="14" ry="8" fill="#5C4033" stroke="{ink}" stroke-width="3"/></g>'
            f'<g id="{cid}-leg-r" transform="translate(18,-18)"><rect x="-12" y="0" width="24" height="36" rx="10" fill="{pants}" stroke="{ink}" stroke-width="3.8"/>'
            f'<ellipse cx="0" cy="40" rx="14" ry="8" fill="#5C4033" stroke="{ink}" stroke-width="3"/></g>'
        )
    else:
        legs_svg = (
            f'<g id="{cid}-leg-l" transform="translate(-16,-18)"><rect x="-11" y="0" width="22" height="52" rx="9" fill="{pants}" stroke="{ink}" stroke-width="3.8"/>'
            f'<ellipse cx="-1" cy="54" rx="14" ry="7.5" fill="#5C4033" stroke="{ink}" stroke-width="3"/></g>'
            f'<g id="{cid}-leg-r" transform="translate(16,-18)"><rect x="-11" y="0" width="22" height="52" rx="9" fill="{pants}" stroke="{ink}" stroke-width="3.8"/>'
            f'<ellipse cx="1" cy="54" rx="14" ry="7.5" fill="#5C4033" stroke="{ink}" stroke-width="3"/></g>'
        )

    # Facial features (skipped in back_view!)
    if back_view:
        back_hair = f'<path d="M-50 -150 C-50 -204, 50 -204, 50 -150 L46 -104 Q0 -92 -46 -104 Z" fill="#2A1D18" stroke="{ink}" stroke-width="4"/>'
        face_svg = back_hair
    else:
        beard_svg = (
            f'<path d="M-46 -130 Q-44 -90 0 -86 Q44 -90 46 -130 Q30 -106 0 -108 Q-30 -106 -46 -130 Z" fill="#1F1612" stroke="{ink}" stroke-width="2.5"/>'
            if (is_rival and pal.get("rival_beard"))
            else ""
        )
        # Eyebrow shapes by emotion
        if emotion in ("angry",):
            brow_svg = f'<line x1="-30" y1="-156" x2="-8" y2="-148" stroke="{ink}" stroke-width="4.2" stroke-linecap="round"/><line x1="30" y1="-156" x2="8" y2="-148" stroke="{ink}" stroke-width="4.2" stroke-linecap="round"/>'
        elif emotion in ("sad", "heartbroken", "crying", "lonely"):
            brow_svg = f'<line x1="-30" y1="-147" x2="-10" y2="-155" stroke="{ink}" stroke-width="3.8" stroke-linecap="round"/><line x1="30" y1="-147" x2="10" y2="-155" stroke="{ink}" stroke-width="3.8" stroke-linecap="round"/>'
        elif emotion == "shocked":
            brow_svg = f'<path d="M-30 -158 Q-18 -168 -8 -158" stroke="{ink}" stroke-width="3.5" fill="none"/><path d="M8 -158 Q18 -168 30 -158" stroke="{ink}" stroke-width="3.5" fill="none"/>'
        else:
            brow_svg = f'<path d="M-30 -154 Q-18 -162 -8 -154" stroke="{ink}" stroke-width="3.5" fill="none" stroke-linecap="round"/><path d="M8 -154 Q18 -162 30 -154" stroke="{ink}" stroke-width="3.5" fill="none" stroke-linecap="round"/>'

        # Mouth by emotion
        if emotion in ("happy", "in_love"):
            mouth_svg = f'<path d="M-15 -114 Q0 -98 15 -114" stroke="{ink}" stroke-width="3.8" fill="none" stroke-linecap="round"/>'
        elif emotion in ("angry",):
            mouth_svg = f'<path d="M-14 -106 Q0 -116 14 -106" stroke="{ink}" stroke-width="4" fill="none" stroke-linecap="round"/>'
        elif emotion in ("sad", "heartbroken", "lonely"):
            mouth_svg = f'<path d="M-14 -106 Q0 -118 14 -106" stroke="{ink}" stroke-width="3.6" fill="none" stroke-linecap="round"/>'
        elif emotion == "crying":
            mouth_svg = f'<ellipse cx="0" cy="-108" rx="11" ry="8" fill="#B91C1C" stroke="{ink}" stroke-width="3.2"/>'
        elif emotion == "shocked":
            mouth_svg = f'<ellipse cx="0" cy="-108" rx="8" ry="10" fill="#7F1D1D" stroke="{ink}" stroke-width="3.2"/>'
        else:
            mouth_svg = f'<path d="M-10 -110 Q0 -106 10 -110" stroke="{ink}" stroke-width="3.5" fill="none" stroke-linecap="round"/>'

        cheek_op = "0.52" if emotion in ("happy", "in_love") else "0.22"
        tears_svg = ""
        if emotion == "crying":
            tears_svg = (
                f'<g id="{cid}-tears">'
                '<path d="M-20 -122 C-26 -110 -14 -102 -20 -92" stroke="#7DD3FC" stroke-width="5.5" stroke-linecap="round" fill="none" opacity="0.9"/>'
                '<path d="M20 -122 C26 -110 14 -102 20 -92" stroke="#7DD3FC" stroke-width="5.5" stroke-linecap="round" fill="none" opacity="0.9"/>'
                '<circle class="tear-drop" cx="-20" cy="-104" r="5" fill="#BAE6FD" stroke="#0284C7" stroke-width="1.5"/>'
                '<circle class="tear-drop2" cx="20" cy="-104" r="5" fill="#BAE6FD" stroke="#0284C7" stroke-width="1.5"/>'
                '</g>'
            )
        sweat_svg = (
            '<path d="M38 -150 Q46 -138 38 -132 Q30 -138 38 -150 Z" fill="#BAE6FD" stroke="#0284C7" stroke-width="1.5"/>'
            if emotion in ("shocked", "heartbroken")
            else ""
        )

        face_svg = (
            f'<ellipse cx="0" cy="-140" rx="50" ry="44" fill="{skin}" stroke="{ink}" stroke-width="{sw}"/>'
            f'{beard_svg}'
            f'{brow_svg}'
            f'<g id="{cid}-eyes-open">'
            f'<ellipse cx="-19" cy="-135" rx="13" ry="12.5" fill="#FFFFFF" stroke="{ink}" stroke-width="3"/>'
            f'<circle id="{cid}-pup-l" cx="-18" cy="-134" r="5.2" fill="#1A120E"/>'
            '<circle cx="-16" cy="-136" r="2" fill="#FFFFFF"/>'
            f'<ellipse cx="19" cy="-135" rx="13" ry="12.5" fill="#FFFFFF" stroke="{ink}" stroke-width="3"/>'
            f'<circle id="{cid}-pup-r" cx="18" cy="-134" r="5.2" fill="#1A120E"/>'
            '<circle cx="20" cy="-136" r="2" fill="#FFFFFF"/>'
            '</g>'
            f'<g id="{cid}-eyes-blink" style="display:none;">'
            f'<path d="M-31 -134 Q-19 -128 -7 -134" stroke="{ink}" stroke-width="4" fill="none" stroke-linecap="round"/>'
            f'<path d="M7 -134 Q19 -128 31 -134" stroke="{ink}" stroke-width="4" fill="none" stroke-linecap="round"/>'
            '</g>'
            f'<ellipse cx="-34" cy="-120" rx="8" ry="4.5" fill="#FB7185" opacity="{cheek_op}"/>'
            f'<ellipse cx="34" cy="-120" rx="8" ry="4.5" fill="#FB7185" opacity="{cheek_op}"/>'
            f'{mouth_svg}{tears_svg}{sweat_svg}'
        )

    # Framed couple photo prop (held in emotional house_interior crying scene!)
    photo_prop_svg = ""
    if holding_photo:
        photo_prop_svg = (
            f'<g id="{cid}-photo" transform="translate(0, -56)">'
            f'<rect x="-38" y="-32" width="76" height="58" rx="4" fill="#92400E" stroke="{ink}" stroke-width="3.5"/>'
            '<rect x="-31" y="-25" width="62" height="44" fill="#BAE6FD"/>'
            '<rect x="-31" y="2" width="62" height="17" fill="#65A30D"/>'
            '<circle cx="-12" cy="-5" r="9" fill="#E5AF82" stroke="#231914" stroke-width="2"/>'
            '<circle cx="12" cy="-3" r="9" fill="#F4C9A5" stroke="#231914" stroke-width="2"/>'
            '<rect x="-19" y="4" width="14" height="15" rx="3" fill="#F8FAFC"/>'
            '<rect x="5" y="6" width="14" height="13" rx="3" fill="#F472B6"/>'
            '</g>'
        )

    # Arms
    arm_l_rot = "-18" if not holding_photo else "-42"
    arm_r_rot = "18" if not holding_photo else "42"
    arms_svg = (
        f'<g id="{cid}-arm-l" transform="translate(-34,-82) rotate({arm_l_rot})">'
        f'<rect x="-10" y="0" width="20" height="48" rx="10" fill="{top}" stroke="{ink}" stroke-width="3.5"/>'
        f'<circle cx="0" cy="50" r="10" fill="{skin}" stroke="{ink}" stroke-width="3.2"/></g>'
        f'<g id="{cid}-arm-r" transform="translate(34,-82) rotate({arm_r_rot})">'
        f'<rect x="-10" y="0" width="20" height="48" rx="10" fill="{top}" stroke="{ink}" stroke-width="3.5"/>'
        f'<circle cx="0" cy="50" r="10" fill="{skin}" stroke="{ink}" stroke-width="3.2"/></g>'
    )

    return f"""
    <g id="{cid}-root" transform="translate({x:.1f},{y:.1f}) scale({scale:.3f})">
      <ellipse cx="0" cy="40" rx="44" ry="10" fill="rgba(15,10,8,0.28)"/>
      {legs_svg}
      <g id="{cid}-body" transform="translate(0,0)">
        {torso_svg}
        {krama_svg}
        {arms_svg}
        {photo_prop_svg}
        <g id="{cid}-head" transform="translate(0,0)">
          {hair_back}
          {face_svg}
          {hat_svg}
        </g>
      </g>
    </g>"""


def _build_mv_scene_bg(scene_type: str, tod: str, w: int, h: int, spotlight: bool = False, need_bench: bool = False) -> str:
    """Rich layered original Cambodian countryside 2D SVG backgrounds scaled cleanly to any aspect ratio."""
    s_top, s_mid, s_bot, grass_c = _mv_sky_colors(tod)
    hz = int(h * 0.56)
    cx = w // 2
    ink = "#231914"
    is_night = (tod == "night")
    is_sunset = (tod == "sunset")

    stars_svg = ""
    if is_night:
        star_pts = [(int(w * (0.06 + (i * 0.137) % 0.88)), int(h * (0.04 + (i * 0.089) % 0.36)), 1.4 + (i % 3) * 0.9) for i in range(28)]
        stars_svg = "".join(f'<circle class="twinkle" cx="{sx}" cy="{sy}" r="{sr:.1f}" fill="#FEF9C3" opacity="0.85"/>' for sx, sy, sr in star_pts)
        stars_svg += f'<circle cx="{int(w*0.80)}" cy="{int(h*0.16)}" r="{int(min(w,h)*0.055)}" fill="#FEF9C3" opacity="0.92"/><circle cx="{int(w*0.825)}" cy="{int(h*0.15)}" r="{int(min(w,h)*0.048)}" fill="{s_top}"/>'

    sun_svg = ""
    if is_sunset:
        sun_svg = f'<circle cx="{int(w*0.72)}" cy="{hz - int(h*0.04)}" r="{int(min(w,h)*0.095)}" fill="#FDE047" opacity="0.92"/><circle cx="{int(w*0.72)}" cy="{hz - int(h*0.04)}" r="{int(min(w,h)*0.16)}" fill="#FB923C" opacity="0.28"/>'
    elif tod == "day":
        sun_svg = f'<circle cx="{int(w*0.78)}" cy="{int(h*0.15)}" r="{int(min(w,h)*0.06)}" fill="#FEF9C3" opacity="0.85"/>'
    birds_svg = ""
    if tod in ("day", "afternoon", "sunset"):
        birds_svg = (
            f'<g class="birds" stroke="#231914" stroke-width="2.4" fill="none" stroke-linecap="round" opacity="0.55">'
            f'<path d="M{int(w*0.18)},{int(h*0.24)} q8,-7 16,0 q8,-7 16,0"/>'
            f'<path d="M{int(w*0.24)},{int(h*0.28)} q6,-5 12,0 q6,-5 12,0"/>'
            f'<path d="M{int(w*0.80)},{int(h*0.32)} q7,-6 14,0 q7,-6 14,0"/>'
            f'</g>'
        )

    def _stilt_house(hx: int, hy: int, hs: float = 1.0, lit: bool = False) -> str:
        win_c = "#FBBF24" if lit else "#1E293B"
        win_glow = f'<circle cx="{hx}" cy="{hy - int(80*hs)}" r="{int(56*hs)}" fill="#F59E0B" opacity="0.22"/>' if lit else ""
        return f"""
        <g transform="translate({hx},{hy}) scale({hs:.2f})">
          {win_glow}
          <rect x="-82" y="-36" width="12" height="58" fill="#5C3A21" stroke="{ink}" stroke-width="2.5"/>
          <rect x="-28" y="-36" width="12" height="58" fill="#5C3A21" stroke="{ink}" stroke-width="2.5"/>
          <rect x="24" y="-36" width="12" height="58" fill="#5C3A21" stroke="{ink}" stroke-width="2.5"/>
          <rect x="70" y="-36" width="12" height="58" fill="#5C3A21" stroke="{ink}" stroke-width="2.5"/>
          <rect x="-92" y="-128" width="184" height="94" rx="3" fill="#A0653B" stroke="{ink}" stroke-width="3.2"/>
          <path d="M-92 -106 L92 -106 M-92 -84 L92 -84 M-92 -62 L92 -62" stroke="#6E3F1E" stroke-width="2" opacity="0.6"/>
          <rect x="-60" y="-102" width="38" height="34" fill="{win_c}" stroke="{ink}" stroke-width="3"/>
          <rect x="22" y="-102" width="38" height="34" fill="{win_c}" stroke="{ink}" stroke-width="3"/>
          <polygon points="-112,-124 0,-196 112,-124" fill="#8D3B26" stroke="{ink}" stroke-width="3.5" stroke-linejoin="round"/>
          <polygon points="-16,-36 16,-36 28,22 -4,22" fill="#7C4D2B" stroke="{ink}" stroke-width="2.5"/>
        </g>"""

    def _palm(px: int, py: int, ps: float = 1.0) -> str:
        leaf_c = "#1F3B26" if is_night else "#2F6B35"
        return f"""
        <g transform="translate({px},{py}) scale({ps:.2f})">
          <path d="M-8 0 Q-14 -90 -4 -180 L6 -180 Q14 -90 8 0 Z" fill="#5B4030" stroke="{ink}" stroke-width="2.5"/>
          <ellipse cx="0" cy="-185" rx="44" ry="22" fill="{leaf_c}" stroke="{ink}" stroke-width="2.8"/>
          <path d="M-40 -190 Q-10 -224 22 -192" fill="{leaf_c}" stroke="{ink}" stroke-width="2.5"/>
        </g>"""

    def _rice_rows(y0: int, y1: int, count: int = 34) -> str:
        tuft_c = "#EAB308" if is_night else "#4D8B31"
        tuft_op = "0.72" if is_night else "0.85"
        items = []
        for i in range(count):
            rx = int(((i * 97 + 31) % max(100, w - 40)) + 20)
            ry = int(y0 + ((i * 53) % max(40, y1 - y0)))
            sc = 0.65 + (ry - y0) / max(1, y1 - y0) * 0.75
            items.append(
                f'<path d="M{rx},{ry} L{rx - int(8*sc)},{ry - int(18*sc)} M{rx},{ry} L{rx},{ry - int(22*sc)} M{rx},{ry} L{rx + int(8*sc)},{ry - int(16*sc)}" '
                f'stroke="{tuft_c}" stroke-width="{max(2, int(3*sc))}" stroke-linecap="round" opacity="{tuft_op}"/>'
            )
        return "".join(items)

    def _bench(bx: int, by: int, bw: int = 230) -> str:
        return (
            f'<g transform="translate({bx},{by})">'
            f'<ellipse cx="0" cy="48" rx="{int(bw*0.54)}" ry="10" fill="rgba(15,10,8,0.28)"/>'
            f'<rect x="{-bw//2 + 18}" y="8" width="12" height="40" fill="#5C3A21" stroke="{ink}" stroke-width="2.8"/>'
            f'<rect x="{bw//2 - 30}" y="8" width="12" height="40" fill="#5C3A21" stroke="{ink}" stroke-width="2.8"/>'
            f'<rect x="{-bw//2}" y="-4" width="{bw}" height="18" rx="4" fill="#A0653B" stroke="{ink}" stroke-width="3"/>'
            '</g>'
        )

    sky_grad = (
        f'<defs><linearGradient id="mvSky" x1="0%" y1="0%" x2="0%" y2="100%">'
        f'<stop offset="0%" stop-color="{s_top}"/><stop offset="55%" stop-color="{s_mid}"/><stop offset="100%" stop-color="{s_bot}"/></linearGradient></defs>'
        f'<rect x="0" y="0" width="{w}" height="{hz}" fill="url(#mvSky)"/>{stars_svg}{sun_svg}{birds_svg}'
    )

    if scene_type == "house_interior":
        win_sky = "#0B1226" if is_night else "#9AC5DE"
        spot_svg = ""
        if spotlight or is_night:
            spot_svg = (
                f'<circle cx="{cx}" cy="{int(h*0.44)}" r="{int(min(w,h)*0.42)}" fill="rgba(254,240,138,0.16)"/>'
                + (
                    f'<polygon points="{cx - int(w*0.22)},0 {cx + int(w*0.22)},0 {cx + int(w*0.44)},{h} {cx - int(w*0.44)},{h}" '
                    'fill="rgba(254,243,199,0.24)"/>'
                    if spotlight else ""
                )
                + f'<line x1="{cx}" y1="0" x2="{cx}" y2="{int(h*0.13)}" stroke="#2A1D18" stroke-width="4"/>'
                + f'<polygon points="{cx-18},{int(h*0.13)} {cx+18},{int(h*0.13)} {cx+30},{int(h*0.17)} {cx-30},{int(h*0.17)}" fill="#B45309" stroke="{ink}" stroke-width="2.5"/>'
                + f'<circle cx="{cx}" cy="{int(h*0.175)}" r="10" fill="#FEF08A"/>'
            )
        wall_c = "#6D492C" if is_night else "#946842"
        floor_c = "#4F331C" if is_night else "#7A5434"
        return f"""
        <rect x="0" y="0" width="{w}" height="{int(h*0.62)}" fill="{wall_c}"/>
        <path d="M{int(w*0.2)} 0 L{int(w*0.2)} {int(h*0.62)} M{int(w*0.4)} 0 L{int(w*0.4)} {int(h*0.62)} M{int(w*0.6)} 0 L{int(w*0.6)} {int(h*0.62)} M{int(w*0.8)} 0 L{int(w*0.8)} {int(h*0.62)}" stroke="#3E2715" stroke-width="2" opacity="0.45"/>
        <rect x="0" y="{int(h*0.62)}" width="{w}" height="{int(h*0.38)}" fill="{floor_c}" stroke="{ink}" stroke-width="3"/>
        <path d="M0 {int(h*0.72)} L{w} {int(h*0.72)} M0 {int(h*0.82)} L{w} {int(h*0.82)} M0 {int(h*0.92)} L{w} {int(h*0.92)}" stroke="#2B1A0D" stroke-width="2" opacity="0.5"/>
        <!-- Back Window -->
        <rect x="{int(w*0.10)}" y="{int(h*0.22)}" width="{int(w*0.20)}" height="{int(h*0.16)}" fill="{win_sky}" stroke="{ink}" stroke-width="4"/>
        <line x1="{int(w*0.20)}" y1="{int(h*0.22)}" x2="{int(w*0.20)}" y2="{int(h*0.38)}" stroke="{ink}" stroke-width="3"/>
        <!-- Side table with framed couple photo -->
        <g transform="translate({int(w*0.74)},{int(h*0.56)})">
          <rect x="-46" y="-8" width="92" height="12" fill="#9A6B44" stroke="{ink}" stroke-width="3"/>
          <rect x="-36" y="4" width="10" height="58" fill="#5C3A21" stroke="{ink}" stroke-width="2.5"/>
          <rect x="26" y="4" width="10" height="58" fill="#5C3A21" stroke="{ink}" stroke-width="2.5"/>
          <rect x="-24" y="-56" width="48" height="48" rx="3" fill="#78350F" stroke="{ink}" stroke-width="3"/>
          <rect x="-18" y="-50" width="36" height="36" fill="#BAE6FD"/>
          <circle cx="-6" cy="-34" r="6" fill="#E5AF82"/><circle cx="7" cy="-32" r="6" fill="#F4C9A5"/>
        </g>
        <!-- Clay Stove + Steam -->
        <g transform="translate({int(w*0.26)},{int(h*0.60)})">
          <rect x="-32" y="-12" width="64" height="56" rx="8" fill="#A85732" stroke="{ink}" stroke-width="3"/>
          <ellipse cx="0" cy="-12" rx="28" ry="12" fill="#374151" stroke="{ink}" stroke-width="3"/>
          <ellipse cx="0" cy="24" rx="14" ry="8" fill="#F97316" opacity="0.88"/>
          <circle cx="0" cy="22" r="24" fill="#FB923C" opacity="0.22"/>
          <path class="steam" d="M-8 -28 Q-16 -48 -6 -66 M8 -28 Q16 -52 6 -72" stroke="#E2E8F0" stroke-width="4" fill="none" stroke-linecap="round" opacity="0.55"/>
        </g>
        <!-- Foreground dining table with two bowls & chopsticks -->
        <g transform="translate({cx},{int(h*0.72)})">
          <rect x="-170" y="-10" width="340" height="18" rx="4" fill="#9A6B44" stroke="{ink}" stroke-width="3.5"/>
          <rect x="-135" y="8" width="14" height="84" fill="#5C3A21" stroke="{ink}" stroke-width="3"/>
          <rect x="121" y="8" width="14" height="84" fill="#5C3A21" stroke="{ink}" stroke-width="3"/>
          <path d="M-112 -10 Q-90 -44 -68 -10 Z" fill="#F8FAFC" stroke="{ink}" stroke-width="2.8"/>
          <path d="M68 -10 Q90 -44 112 -10 Z" fill="#F8FAFC" stroke="{ink}" stroke-width="2.8"/>
          <line x1="-22" y1="-12" x2="22" y2="-16" stroke="#D97706" stroke-width="4" stroke-linecap="round"/>
        </g>
        {spot_svg}"""

    if scene_type == "night_path":
        return f"""
        {sky_grad}
        <rect x="0" y="{hz}" width="{w}" height="{h - hz}" fill="#323828"/>
        {_palm(int(w*0.24), hz + 34, 0.95)}
        {_palm(int(w*0.76), hz + 34, 0.95)}
        <!-- Perspective dirt path leading into the starry horizon -->
        <polygon points="{cx - 46},{hz} {cx + 46},{hz} {cx + 210},{h} {cx - 210},{h}" fill="#6E5D48" stroke="#3F3426" stroke-width="3"/>
        {_rice_rows(hz + 24, h - 20, count=42)}"""

    if scene_type == "rain_bridge":
        return f"""
        {sky_grad}
        <rect x="0" y="{hz}" width="{w}" height="{int(h*0.14)}" fill="#2D4A36"/>
        {_palm(int(w*0.15), hz + 18, 0.85)}
        {_palm(int(w*0.86), hz + 18, 0.9)}
        <rect x="0" y="{hz + int(h*0.10)}" width="{w}" height="{h}" fill="#1E3A5F"/>
        <!-- Wooden Bridge -->
        <path d="M0 {int(h*0.66)} Q{cx} {int(h*0.58)} {w} {int(h*0.66)} L{w} {int(h*0.72)} Q{cx} {int(h*0.64)} 0 {int(h*0.72)} Z" fill="#6D4C34" stroke="{ink}" stroke-width="3.5"/>
        <!-- Glowing bridge lantern -->
        <g transform="translate({int(w*0.78)},{int(h*0.56)})">
          <rect x="-3" y="-58" width="6" height="86" fill="#291E18"/>
          <circle cx="0" cy="-60" r="26" fill="#FDE047" opacity="0.22"/>
          <rect x="-10" y="-70" width="20" height="22" rx="4" fill="#FACC15" stroke="{ink}" stroke-width="2.5"/>
        </g>
        <ellipse class="ripple" cx="{int(w*0.32)}" cy="{int(h*0.80)}" rx="28" ry="8" fill="none" stroke="#93C5FD" stroke-width="2.5" opacity="0.6"/>
        <ellipse class="ripple" cx="{int(w*0.68)}" cy="{int(h*0.84)}" rx="36" ry="10" fill="none" stroke="#93C5FD" stroke-width="2.5" opacity="0.5"/>"""

    if scene_type == "lotus_pond":
        return f"""
        {sky_grad}
        <rect x="0" y="{hz - 18}" width="{w}" height="40" fill="#4B7B3A"/>
        {_palm(int(w*0.14), hz + 8, 0.85)}
        {_palm(int(w*0.86), hz + 10, 0.82)}
        <rect x="0" y="{hz}" width="{w}" height="{h - hz}" fill="#2C6E7F"/>
        <ellipse cx="{int(w*0.26)}" cy="{int(h*0.76)}" rx="46" ry="15" fill="#4D8B31" stroke="{ink}" stroke-width="2.5"/>
        <ellipse cx="{int(w*0.72)}" cy="{int(h*0.80)}" rx="54" ry="17" fill="#3F7A28" stroke="{ink}" stroke-width="2.5"/>
        <g transform="translate({int(w*0.26)},{int(h*0.75)})"><circle cx="0" cy="-6" r="12" fill="#F9A8D4" stroke="{ink}" stroke-width="2"/><circle cx="-10" cy="0" r="9" fill="#F472B6" stroke="{ink}" stroke-width="2"/><circle cx="10" cy="0" r="9" fill="#F472B6" stroke="{ink}" stroke-width="2"/></g>
        <g transform="translate({int(w*0.72)},{int(h*0.79)})"><circle cx="0" cy="-6" r="14" fill="#F9A8D4" stroke="{ink}" stroke-width="2"/><circle cx="-11" cy="0" r="10" fill="#F472B6" stroke="{ink}" stroke-width="2"/><circle cx="11" cy="0" r="10" fill="#F472B6" stroke="{ink}" stroke-width="2"/></g>
        <rect x="{cx - 140}" y="{int(h*0.64)}" width="280" height="24" rx="4" fill="#9A6B44" stroke="{ink}" stroke-width="3.2"/>"""

    if scene_type == "rice_puddle":
        return f"""
        {sky_grad}
        {_stilt_house(int(w*0.28), hz + 12, 0.72, lit=False)}
        {_stilt_house(int(w*0.74), hz + 16, 0.65, lit=False)}
        <rect x="0" y="{hz}" width="{w}" height="{h - hz}" fill="{grass_c}"/>
        <ellipse cx="{cx}" cy="{int(h*0.68)}" rx="{int(w*0.22)}" ry="{int(h*0.045)}" fill="#93C5FD" opacity="0.62" stroke="#64748B" stroke-width="2"/>
        {_rice_rows(hz + 20, h - 25, count=48)}"""

    if scene_type in ("village_road", "sunset_bench", "night_house"):
        show_bench = (scene_type == "sunset_bench") or need_bench
        return f"""
        {sky_grad}
        {_palm(int(w*0.14), hz + 18, 0.85)}
        {_palm(int(w*0.88), hz + 18, 0.85)}
        {_stilt_house(int(w*0.24), hz + 34, 0.82, lit=is_night)}
        {_stilt_house(int(w*0.74), hz + 28, 0.96, lit=is_night)}
        <rect x="0" y="{hz}" width="{w}" height="{h - hz}" fill="{grass_c}"/>
        <polygon points="0,{hz + 66} {w},{hz + 42} {w},{hz + 148} 0,{hz + 178}" fill="#B89B74" stroke="#6E583D" stroke-width="3"/>
        {_rice_rows(hz + 18, h - 30, count=26)}
        {_bench(cx, int(h*0.64), 240) if show_bench else ""}"""

    # Default: tree_bench (signature opening shade tree + wooden bench + emerald rice field + distant farmer)
    return f"""
    {sky_grad}
    <rect x="0" y="{hz}" width="{w}" height="{h - hz}" fill="{grass_c}"/>
    <polygon points="0,{hz + 22} {int(w*0.36)},{hz + 8} {int(w*0.42)},{hz + 74} 0,{hz + 115}" fill="#B89B74" stroke="#6E583D" stroke-width="2.5"/>
    {_rice_rows(hz + 16, h - 25, count=36)}
    <!-- Big Shade Tree Trunk & Roots -->
    <path d="M{cx - 110} {hz + 46} Q{cx - 88} {int(h*0.30)} {cx - 94} 0 L{cx + 94} 0 Q{cx + 88} {int(h*0.30)} {cx + 110} {hz + 46} Q{cx + 165} {hz + 70} {cx + 210} {hz + 66} L{cx - 210} {hz + 66} Q{cx - 165} {hz + 70} {cx - 110} {hz + 46} Z" fill="#6F4C35" stroke="{ink}" stroke-width="4"/>
    <path d="M{cx - 32} 0 L{cx - 40} {hz + 36} M{cx + 22} 0 L{cx + 14} {hz + 30}" stroke="#4E3422" stroke-width="2.5" opacity="0.55"/>
    <!-- Distant mini farmers tending the rice paddy -->
    <g transform="translate({int(w*0.82)},{hz + 46}) scale(0.32)">
      <ellipse cx="0" cy="-64" rx="22" ry="6" fill="#E8D28B" stroke="{ink}" stroke-width="4"/>
      <rect x="-10" y="-42" width="20" height="32" rx="6" fill="#3B82F6" stroke="{ink}" stroke-width="4"/>
      <circle cx="0" cy="-54" r="12" fill="#E5AF82" stroke="{ink}" stroke-width="4"/>
    </g>
    <g transform="translate({int(w*0.16)},{hz + 58}) scale(0.28)">
      <ellipse cx="0" cy="-64" rx="22" ry="6" fill="#E8D28B" stroke="{ink}" stroke-width="4"/>
      <rect x="-10" y="-42" width="20" height="32" rx="6" fill="#F472B6" stroke="{ink}" stroke-width="4"/>
      <circle cx="0" cy="-54" r="12" fill="#F4C9A5" stroke="{ink}" stroke-width="4"/>
    </g>
    <!-- Wildflowers -->
    <circle cx="{int(w*0.18)}" cy="{int(h*0.76)}" r="5" fill="#FDE047"/><circle cx="{int(w*0.24)}" cy="{int(h*0.81)}" r="5" fill="#FB7185"/>
    <circle cx="{int(w*0.82)}" cy="{int(h*0.78)}" r="5" fill="#FDE047"/><circle cx="{int(w*0.76)}" cy="{int(h*0.72)}" r="5" fill="#FB7185"/>
    {_bench(cx, int(h*0.64), 240)}"""


def _build_mv_html(
    width: int,
    height: int,
    scene: dict,
    cast_pal: dict,
    song_title: str,
    artist_label: str = "Original Khmer 2D MV",
    language: str = "km",
) -> str:
    import html as _html
    sc_type = scene["scene_type"]
    tod = scene["time_of_day"]
    emo = scene["emotion"]
    action = scene["action"]
    cam = scene["camera"]
    fx = scene["fx"]
    spot = bool(scene.get("spotlight"))
    show_p = bool(scene.get("show_partner")) and (not cast_pal.get("solo_only"))
    show_r = bool(scene.get("show_rival")) and (not cast_pal.get("solo_only"))
    is_first = bool(scene.get("is_first"))
    is_last = bool(scene.get("is_last"))

    vb_w, vb_h = width, height
    cx = vb_w / 2.0
    base_s = (min(vb_w, vb_h) / 680.0) * (1.02 if vb_h > vb_w else 0.94)
    ground_y = vb_h * (0.66 if sc_type != "house_interior" else 0.64)
    if sc_type == "night_path":
        ground_y = vb_h * 0.62

    bg_svg = _build_mv_scene_bg(sc_type, tod, vb_w, vb_h, spotlight=spot, need_bench=(action in ("sit_alone", "sit_together")))

    chars_parts = []
    if action == "sit_together" and show_p:
        chars_parts.append(_build_mv_char_svg("part", "partner", cast_pal, cx - 56 * base_s, ground_y - 12 * base_s, base_s * 0.94, emotion="happy" if emo in ("happy", "in_love") else emo, sitting=True))
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx + 54 * base_s, ground_y - 12 * base_s, base_s * 0.96, emotion=emo, sitting=True))
    elif action == "walk_together" and show_p:
        chars_parts.append(_build_mv_char_svg("part", "partner", cast_pal, cx - 64 * base_s, ground_y + 8 * base_s, base_s * 0.94, emotion="happy" if emo in ("happy", "in_love") else emo))
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx + 64 * base_s, ground_y + 8 * base_s, base_s * 0.96, emotion=emo))
    elif action == "hand_hold_leave" and show_p and show_r:
        chars_parts.append(_build_mv_char_svg("rival", "rival", cast_pal, cx + 8 * base_s, ground_y, base_s * 0.90, emotion="happy"))
        chars_parts.append(_build_mv_char_svg("part", "partner", cast_pal, cx + 88 * base_s, ground_y, base_s * 0.88, emotion="happy"))
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx - 148 * base_s, ground_y + 18 * base_s, base_s * 0.94, emotion="shocked"))
    elif action == "walk_away" and show_p:
        chars_parts.append(_build_mv_char_svg("part", "partner", cast_pal, cx - 96 * base_s, ground_y - 40 * base_s, base_s * 0.64, emotion="happy", back_view=True))
        if show_r:
            chars_parts.append(_build_mv_char_svg("rival", "rival", cast_pal, cx - 150 * base_s, ground_y - 40 * base_s, base_s * 0.66, emotion="happy", back_view=True))
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx + 84 * base_s, ground_y + 34 * base_s, base_s * 1.00, emotion=emo if emo in ("crying", "heartbroken", "sad") else "heartbroken"))
    elif action == "hold_photo":
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx, ground_y + 4 * base_s, base_s * 1.08, emotion="crying", holding_photo=True))
    elif action == "stand_stove":
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx - 88 * base_s, ground_y + 4 * base_s, base_s * 1.00, emotion=emo))
    elif action == "table_slam":
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx, ground_y + 4 * base_s, base_s * 1.04, emotion="angry"))
    elif action == "back_view_stars":
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx, ground_y - 6 * base_s, base_s * 0.90, emotion="peaceful", back_view=True))
    elif action == "sit_alone":
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx, ground_y - 12 * base_s, base_s * 0.96, emotion=emo, sitting=True))
    elif action == "dance" and show_p:
        chars_parts.append(_build_mv_char_svg("part", "partner", cast_pal, cx - 72 * base_s, ground_y + 8 * base_s, base_s * 0.94, emotion="happy"))
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx + 72 * base_s, ground_y + 8 * base_s, base_s * 0.96, emotion="happy"))
    else:
        chars_parts.append(_build_mv_char_svg("hero", "hero", cast_pal, cx, ground_y + 6 * base_s, base_s * 1.00, emotion=emo))

    chars_svg = "\n".join(chars_parts)

    lyric_fs = max(24, int(round(min(vb_w, vb_h) * (0.056 if vb_h > vb_w else 0.048))))
    title_fs = max(32, int(round(min(vb_w, vb_h) * 0.072)))
    sub_fs = max(16, int(round(min(vb_w, vb_h) * 0.032)))
    lyrics_json = json.dumps(scene.get("lyrics") or [], ensure_ascii=False)
    font_stack = "'Noto Sans','Kantumruy Pro',sans-serif" if language == "en" else "'Kantumruy Pro','Noto Sans Khmer','Noto Sans',sans-serif"

    js_tpl = """
const W = __W__, H = __H__;
const FX = "__FX__";
const ACTION = "__ACTION__";
const CAM = "__CAM__";
const IS_FIRST = __IS_FIRST__;
const IS_LAST = __IS_LAST__;
const LYRICS = __LYRICS__;
const FPS = 16;

// Pre-seeded deterministic particle array (fireflies / falling leaves / rain / hearts / golden dust)
const PARTS = [];
const N_PARTS = (FX === "rain") ? 65 : 28;
for (let i = 0; i < N_PARTS; i++) {
  PARTS.push({
    x: ((i * 197) % 1000) / 1000.0 * W,
    y: ((i * 353) % 1000) / 1000.0 * H,
    r: 2.0 + (i % 4) * 1.6,
    sp: 0.45 + (i % 5) * 0.25,
    ph: i * 1.37
  });
}
const fxLayer = document.getElementById("fx-layer");
if (fxLayer) {
  let html = "";
  PARTS.forEach((p, i) => {
    if (FX === "rain") {
      html += `<line id="pt${i}" x1="0" y1="0" x2="-10" y2="28" stroke="#BAE6FD" stroke-width="2" opacity="0.52"/>`;
    } else if (FX === "falling_leaves") {
      html += `<ellipse id="pt${i}" cx="0" cy="0" rx="8" ry="4" fill="${i%2===0?'#B45309':'#EA580C'}" opacity="0.78"/>`;
    } else if (FX === "hearts") {
      html += `<text id="pt${i}" x="0" y="0" font-size="${14 + (i%3)*6}" fill="#FB7185" opacity="0.72">♥</text>`;
    } else if (FX === "fireflies") {
      html += `<circle id="pt${i}" cx="0" cy="0" r="${i%4===0?p.r*3.6:p.r*1.8}" fill="${i%4===0?'#FDE68A':'#FEF9C3'}" opacity="${i%4===0?'0.24':'0.72'}"/>`;
    } else {
      html += `<circle id="pt${i}" cx="0" cy="0" r="${p.r*1.3}" fill="#FFFFFF" opacity="0.55"/>`;
    }
  });
  fxLayer.innerHTML = html;
}

const HAS_HERO = !!document.getElementById("hero-root");
const HAS_PART = !!document.getElementById("part-root");
const HAS_RIVAL = !!document.getElementById("rival-root");
const HERO_BASE = document.getElementById("hero-root") ? document.getElementById("hero-root").getAttribute("transform") : "";
const PART_BASE = document.getElementById("part-root") ? document.getElementById("part-root").getAttribute("transform") : "";
const RIVAL_BASE = document.getElementById("rival-root") ? document.getElementById("rival-root").getAttribute("transform") : "";

function parseXYScale(tr) {
        const m = /translate((-?\d+)).(\d+).(\d+)/;
  return m ? { x: parseFloat(m[1]), y: parseFloat(m[2]), s: parseFloat(m[3]) } : { x: W/2, y: H*0.65, s: 1 };
}
const hb = parseXYScale(HERO_BASE), pb = parseXYScale(PART_BASE), rb = parseXYScale(RIVAL_BASE);

window.setMvFrame = function(f, totalFrames, amp, beat) {
  const t = f / FPS;
  const dur = Math.max(0.5, totalFrames / FPS);
  const prog = totalFrames > 1 ? (f / (totalFrames - 1)) : 0;

  // 1. Beat-reactive subtle cinematic camera
  let camZ = 1.0 + prog * 0.06 + beat * 0.018;
  let camX = 0, camY = 0;
  if (CAM === "pullback") camZ = 1.08 - prog * 0.07 + beat * 0.012;
  else if (CAM === "spotlight_zoom") camZ = 1.04 + prog * 0.12 + beat * 0.02;
  else if (CAM === "slow_pan") { camX = (prog - 0.5) * -32; camZ = 1.06; }
  const camEl = document.getElementById("cam-wrap");
  if (camEl) {
    camEl.style.transform = `translate(${camX.toFixed(1)}px, ${camY.toFixed(1)}px) scale(${camZ.toFixed(4)})`;
  }

  // 2. Character motion (beat bounce, head bob, blinking, tear drop, walk, romvong dance)
  const bob = Math.sin(t * 2.4) * 3.5 + beat * 5.0;
  const sway = Math.sin(t * 1.4) * (ACTION === "dance" ? 12 : 3.2);
  const blink = (f % 64) < 3;

  function animChar(id, b, walkDx, scaleMul, phase) {
    const root = document.getElementById(id + "-root");
    if (!root) return;
    const bounceY = (ACTION === "walk_alone" || ACTION === "dance") ? Math.abs(Math.sin(t * 4.5 + phase)) * (6 + beat * 4) : 0;
    root.setAttribute("transform", `translate(${(b.x + walkDx).toFixed(1)}, ${(b.y - bounceY).toFixed(1)}) scale(${(b.s * scaleMul).toFixed(3)})`);
    const body = document.getElementById(id + "-body");
    if (body) body.setAttribute("transform", `translate(0, ${(-bob * 0.45).toFixed(1)}) rotate(${(Math.sin(t*1.6+phase)*(ACTION==='dance'?4.5:1.8)).toFixed(1)})`);
    const head = document.getElementById(id + "-head");
    if (head) head.setAttribute("transform", `translate(0, ${(Math.sin(t*2.6+phase)*2.2 - beat*2.5).toFixed(1)}) rotate(${(sway*0.7).toFixed(1)})`);
    const eO = document.getElementById(id + "-eyes-open");
    const eB = document.getElementById(id + "-eyes-blink");
    if (eO && eB) { eO.style.display = blink ? "none" : "inline"; eB.style.display = blink ? "inline" : "none"; }
    if (ACTION === "walk_alone" || ACTION === "walk_together" || ACTION === "hand_hold_leave" || ACTION === "dance") {
      const lAng = Math.sin(t * 5.2 + phase) * (ACTION === "dance" ? 12 : 16);
      const ll = document.getElementById(id + "-leg-l"), lr = document.getElementById(id + "-leg-r");
      if (ll) ll.setAttribute("transform", `translate(-16,-18) rotate(${lAng.toFixed(1)})`);
      if (lr) lr.setAttribute("transform", `translate(16,-18) rotate(${(-lAng).toFixed(1)})`);
    }
    if (ACTION === "table_slam") {
      const slam = -28 - beat * 26;
      const al = document.getElementById(id + "-arm-l"), ar = document.getElementById(id + "-arm-r");
      if (al) al.setAttribute("transform", `translate(-34,-82) rotate(${slam.toFixed(1)})`);
      if (ar) ar.setAttribute("transform", `translate(34,-82) rotate(${(-slam).toFixed(1)})`);
    } else if (ACTION === "dance") {
      const da = -52 + Math.sin(t * 4.5 + phase) * 28;
      const al = document.getElementById(id + "-arm-l"), ar = document.getElementById(id + "-arm-r");
      if (al) al.setAttribute("transform", `translate(-34,-82) rotate(${da.toFixed(1)})`);
      if (ar) ar.setAttribute("transform", `translate(34,-82) rotate(${(-da).toFixed(1)})`);
    }
    // Animated falling tears when crying
    const td = root.querySelector(".tear-drop");
    const td2 = root.querySelector(".tear-drop2");
    if (td) td.setAttribute("cy", (-112 + ((f * 2.2) % 34)).toFixed(1));
    if (td2) td2.setAttribute("cy", (-112 + (((f + 12) * 2.2) % 34)).toFixed(1));
  }

  let heroDx = 0, partDx = 0, rivalDx = 0, heroSm = 1, partSm = 1;
  if (ACTION === "hand_hold_leave") { partDx = prog * 55; rivalDx = prog * 55; }
  else if (ACTION === "walk_away") { partDx = -prog * 22; rivalDx = -prog * 22; partSm = 1 - prog * 0.14; }
  else if (ACTION === "back_view_stars") { heroSm = 1.0 - prog * 0.12; }
  else if (ACTION === "walk_alone") { heroDx = Math.sin(t * 0.9) * 14; }

  if (HAS_HERO) animChar("hero", hb, heroDx, heroSm, 0);
  if (HAS_PART) animChar("part", pb, partDx, partSm, 1.1);
  if (HAS_RIVAL) animChar("rival", rb, rivalDx, partSm, 2.2);

  // 3. Weather & glowing particles synced subtly to beat
  PARTS.forEach((p, i) => {
    const el = document.getElementById("pt" + i);
    if (!el) return;
    if (FX === "rain") {
      const rx = ((p.x - t * 180 * p.sp) % W + W) % W;
      const ry = ((p.y + t * 520 * p.sp) % H + H) % H;
      el.setAttribute("x1", rx.toFixed(1)); el.setAttribute("y1", ry.toFixed(1));
      el.setAttribute("x2", (rx - 14).toFixed(1)); el.setAttribute("y2", (ry + 36).toFixed(1));
    } else if (FX === "falling_leaves") {
      const lx = ((p.x + Math.sin(t * 1.8 + p.ph) * 35 + t * 22) % W + W) % W;
      const ly = ((p.y + t * 58 * p.sp) % H + H) % H;
      el.setAttribute("cx", lx.toFixed(1)); el.setAttribute("cy", ly.toFixed(1));
      el.setAttribute("transform", `rotate(${(t*70 + p.ph*30).toFixed(0)} ${lx.toFixed(1)} ${ly.toFixed(1)})`);
    } else if (FX === "hearts") {
      const hx = p.x + Math.sin(t * 1.6 + p.ph) * 18;
      const hy = ((p.y - t * 44 * p.sp) % H + H) % H;
      el.setAttribute("x", hx.toFixed(1)); el.setAttribute("y", hy.toFixed(1));
      el.setAttribute("opacity", (0.35 + 0.4 * Math.abs(Math.sin(t*1.8+p.ph)) + beat*0.2).toFixed(2));
    } else {
      const fxX = ((p.x + Math.sin(t * 1.1 + p.ph) * 26) % W + W) % W;
      const fxY = ((p.y - t * (FX === "fireflies" ? 26 : 16) * p.sp) % H + H) % H;
      el.setAttribute("cx", fxX.toFixed(1)); el.setAttribute("cy", fxY.toFixed(1));
      el.setAttribute("opacity", (0.28 + 0.42 * Math.abs(Math.sin(t*2.4+p.ph)) + beat * 0.30).toFixed(2));
    }
  });

  // 4. Drift distant birds, twinkle stars & rising stove steam
  document.querySelectorAll(".birds").forEach((b) => {
    b.setAttribute("transform", `translate(${((t * 14) % 90 - 45).toFixed(1)}, ${(Math.sin(t * 1.3) * 6).toFixed(1)})`);
  });
  document.querySelectorAll(".twinkle").forEach((s, i) => {
    s.setAttribute("opacity", (0.45 + 0.50 * Math.abs(Math.sin(t * 2.1 + i))).toFixed(2));
  });
  document.querySelectorAll(".steam").forEach((st) => {
    st.setAttribute("transform", `translate(${(Math.sin(t*2.2)*5).toFixed(1)}, ${(-(f%28)*0.6).toFixed(1)})`);
    st.setAttribute("opacity", (0.6 - ((f%28)/28)*0.45).toFixed(2));
  });

  // 5. Floating Song Title Card (first 3.2s of scene 0)
  const tc = document.getElementById("title-card");
  if (tc && IS_FIRST) {
    if (t < 3.2) {
      const op = t < 0.5 ? (t / 0.5) : (t > 2.5 ? Math.max(0, 1 - (t - 2.5) / 0.7) : 1);
      tc.style.opacity = op.toFixed(2);
      tc.style.display = "block";
    } else {
      tc.style.display = "none";
    }
  }

  // 6. Smooth floating lyric subtitle synced to song timestamps
  const lyrEl = document.getElementById("mv-lyric");
  if (lyrEl) {
    let active = null;
    for (let i = 0; i < LYRICS.length; i++) {
      if (t >= LYRICS[i].s && t <= LYRICS[i].e) { active = LYRICS[i]; break; }
    }
    if (active) {
      const fadeIn = Math.min(1, (t - active.s) / 0.32);
      const fadeOut = Math.min(1, (active.e - t) / 0.30);
      const op = Math.max(0, Math.min(fadeIn, fadeOut));
      lyrEl.textContent = active.t;
      lyrEl.style.opacity = op.toFixed(2);
      lyrEl.style.transform = `translateY(${((1 - fadeIn) * 10).toFixed(1)}px) scale(${(1.0 + beat * 0.025).toFixed(3)})`;
    } else {
      lyrEl.style.opacity = "0";
    }
  }

  // 7. Gentle cut fade-in & outro fade-to-black
  const fader = document.getElementById("fader");
  if (fader) {
    let blk = 0;
    if (IS_FIRST && t < 0.45) blk = Math.max(blk, (1 - t / 0.45) * 0.85);
    else if (!IS_FIRST && t < 0.14) blk = Math.max(blk, (1 - t / 0.14) * 0.22);
    if (IS_LAST && (dur - t) < 2.0) blk = Math.max(blk, (2.0 - (dur - t)) / 2.0);
    fader.style.opacity = Math.max(0, Math.min(1, blk)).toFixed(2);
  }
};
"""
    js_code = (
        js_tpl.replace("__W__", str(vb_w))
        .replace("__H__", str(vb_h))
        .replace("__FX__", fx)
        .replace("__ACTION__", action)
        .replace("__CAM__", cam)
        .replace("__IS_FIRST__", "true" if is_first else "false")
        .replace("__IS_LAST__", "true" if is_last else "false")
        .replace("__LYRICS__", lyrics_json)
    )

    return f"""<!DOCTYPE html>
<html lang="{ 'en' if language == 'en' else 'km' }"><head><meta charset="utf-8"/>
<link href="https://fonts.googleapis.com/css2?family=Kantumruy+Pro:wght@600;700&family=Noto+Sans+Khmer:wght@500;700;800&family=Noto+Sans:wght@600;700&display=swap" rel="stylesheet"/>
<style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:{font_stack};}}
html,body{{width:{width}px;height:{height}px;overflow:hidden;background:#0a0d14;position:relative;}}
#cam-wrap{{position:absolute;inset:0;width:100%;height:100%;transform-origin:center 55%;}}
svg#stage{{width:100%;height:100%;display:block;}}
.vignette{{position:absolute;inset:0;background:radial-gradient(circle at 50% 45%,transparent 48%,rgba(8,6,12,0.52) 100%);pointer-events:none;z-index:10;}}
#title-card{{position:absolute;left:8%;right:8%;top:18%;text-align:center;z-index:20;display:none;pointer-events:none;}}
.mv-t{{color:#fef08a;font-size:{title_fs}px;font-weight:800;text-shadow:0 4px 16px rgba(0,0,0,0.92),0 0 8px rgba(0,0,0,0.85);line-height:1.35;}}
.mv-sub{{color:#ffffff;font-size:{sub_fs}px;font-weight:600;margin-top:6px;text-shadow:0 2px 10px rgba(0,0,0,0.95);opacity:0.92;}}
#lyric-wrap{{position:absolute;left:7%;right:7%;bottom:{18 if vb_h > vb_w else 9}%;text-align:center;z-index:22;pointer-events:none;}}
#mv-lyric{{color:#ffffff;font-size:{lyric_fs}px;font-weight:700;line-height:1.5;text-shadow:0 2px 6px rgba(0,0,0,0.98),0 0 12px rgba(0,0,0,0.95),-1.5px -1.5px 0 rgba(0,0,0,0.85),1.5px -1.5px 0 rgba(0,0,0,0.85),-1.5px 1.5px 0 rgba(0,0,0,0.85),1.5px 1.5px 0 rgba(0,0,0,0.85);opacity:0;text-wrap:balance;}}
#fader{{position:absolute;inset:0;background:#05070c;opacity:0;pointer-events:none;z-index:30;}}
</style></head>
<body>
  <div id="cam-wrap">
    <svg id="stage" viewBox="0 0 {vb_w} {vb_h}" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
      <g id="bg-layer">{bg_svg}</g>
      <g id="chars-layer">{chars_svg}</g>
      <g id="fx-layer"></g>
    </svg>
  </div>
  <div class="vignette"></div>
  <div id="title-card">
    <div class="mv-t">{_html.escape(song_title[:42])}</div>
    <div class="mv-sub">{_html.escape(artist_label)}</div>
  </div>
  <div id="lyric-wrap"><div id="mv-lyric"></div></div>
  <div id="fader"></div>
<script>
{js_code}
</script>
</body></html>"""


def _build_mv_voice_music_mix(
    music_path: str,
    line_audio_items: list[dict],
    total_dur: float,
    out_audio_path: str,
    music_duck_gain: float = 0.34,
    music_open_gain: float = 0.88,
) -> bool:
    """Mix spoken poetic TTS lines smoothly over the Khmer instrumental track with automatic music ducking."""
    import numpy as np
    sr = 22050
    total_n = max(sr, int(math.ceil(total_dur * sr)))

    def _decode_s16le(path: str) -> np.ndarray:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"],
            capture_output=True,
            check=True,
        ).stdout
        return np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0

    music = _decode_s16le(music_path)
    if len(music) < total_n:
        music = np.pad(music, (0, total_n - len(music)), mode="constant")
    else:
        music = music[:total_n]

    voice_bus = np.zeros(total_n, dtype=np.float64)
    duck_target = np.full(total_n, float(music_open_gain), dtype=np.float64)

    for item in line_audio_items:
        vp = item.get("audio_path") or ""
        if not vp or not os.path.exists(vp):
            continue
        try:
            vs = _decode_s16le(vp)
        except Exception:
            continue
        if len(vs) == 0:
            continue
        # Soft per-line fade-in/out to avoid clicks
        fn = min(int(0.03 * sr), len(vs) // 4)
        if fn > 0:
            vs[:fn] *= np.linspace(0.0, 1.0, fn)
            vs[-fn:] *= np.linspace(1.0, 0.0, fn)
        i0 = max(0, int(round(float(item["start"]) * sr)))
        if i0 >= total_n:
            continue
        i1 = min(total_n, i0 + len(vs))
        voice_bus[i0:i1] += vs[:i1 - i0]
        # Duck music smoothly across a small pad before & after each spoken line
        d0 = max(0, i0 - int(0.35 * sr))
        d1 = min(total_n, i1 + int(0.45 * sr))
        duck_target[d0:d1] = float(music_duck_gain)

    # Smooth ducking envelope (~0.25s moving average) so music breathes naturally
    win = max(1, int(0.25 * sr))
    kernel = np.ones(win, dtype=np.float64) / float(win)
    duck_env = np.convolve(duck_target, kernel, mode="same")

    # Normalize voice bus gently
    v_peak = float(np.max(np.abs(voice_bus))) if np.any(voice_bus) else 0.0
    if v_peak > 1e-4:
        voice_bus = (voice_bus / v_peak) * 0.86

    mixed = music * duck_env + voice_bus
    m_peak = float(np.max(np.abs(mixed))) if total_n > 0 else 1.0
    if m_peak > 0.94:
        mixed = (mixed / m_peak) * 0.92

    wav_tmp = out_audio_path + ".mix.wav"
    with wave.open(wav_tmp, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(mixed * 32767.0, -32768, 32767).astype(np.int16).tobytes())

    if out_audio_path.lower().endswith(".wav"):
        os.replace(wav_tmp, out_audio_path)
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-i", wav_tmp, "-c:a", "libmp3lame", "-b:a", "192k", out_audio_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.path.exists(wav_tmp):
            os.remove(wav_tmp)
    return os.path.exists(out_audio_path) and os.path.getsize(out_audio_path) > 2000


def render_mv_scene_clip(
    out_path: str,
    width: int,
    height: int,
    scene: dict,
    cast_pal: dict,
    amp_slice: list[float],
    beat_slice: list[float],
    song_title: str,
    artist_label: str,
    language: str = "km",
    logo_path: Optional[str] = None,
    logo_position: str = "top-right",
    fps: int = 16,
) -> bool:
    try:
        from playwright.sync_api import sync_playwright
        dur = float(scene["dur"])
        total_frames = max(1, int(math.ceil(dur * fps)))
        html_str = _build_mv_html(width, height, scene, cast_pal, song_title, artist_label, language=language)

        sf = max(width, height) / 1280.0
        has_logo = bool(logo_path and os.path.exists(logo_path))
        cmd = ["ffmpeg", "-y", "-f", "image2pipe", "-vcodec", "mjpeg", "-r", str(fps), "-i", "pipe:0"]
        if has_logo:
            cmd.extend(["-i", logo_path])
            mxy = max(16, int(round(26 * sf)))
            xy = {"top-right": f"W-w-{mxy}:{mxy}", "top-left": f"{mxy}:{mxy}", "bottom-right": f"W-w-{mxy}:H-h-{mxy}", "bottom-left": f"{mxy}:H-h-{mxy}"}.get(logo_position, f"W-w-{mxy}:{mxy}")
            cmd.extend(["-filter_complex", f"[0:v][1:v]overlay={xy}:eof_action=repeat[v]", "-map", "[v]"])
        else:
            cmd.extend(["-map", "0:v"])
        cmd.extend(["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "2", "-pix_fmt", "yuv420p", "-t", f"{dur:.3f}", out_path])

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
            page = browser.new_page(viewport={"width": width, "height": height})
            page.set_default_timeout(20000)
            try:
                page.set_content(html_str, wait_until="domcontentloaded", timeout=15000)
            except Exception:
                page.set_content(html_str, wait_until="load", timeout=20000)
            try:
                page.evaluate("() => Promise.race([document.fonts.ready, new Promise(r => setTimeout(r, 900))])")
            except Exception:
                pass
            for f in range(total_frames):
                amp = amp_slice[f] if f < len(amp_slice) else 0.0
                beat = beat_slice[f] if f < len(beat_slice) else 0.0
                page.evaluate(
                    "([fr, tot, a, b]) => { window.setMvFrame(fr, tot, a, b); }",
                    [f, total_frames, float(amp), float(beat)],
                )
                jpg_bytes = page.screenshot(type="jpeg", quality=88, timeout=15000)
                if proc.stdin:
                    try:
                        proc.stdin.write(jpg_bytes)
                    except BrokenPipeError:
                        break
            browser.close()
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        _require_ffmpeg_output(proc, out_path, 4000)
        return True
    except Exception as e:
        print(f"[MV Scene Render Error] {e}")
        traceback.print_exc()
        raise


def _generate_safe_copyright_free_bgm(out_wav_path: str, duration: float = 24.0, mood: str = "calm"):
    """100% original procedural BGM synthesized via numpy — zero copyright risk on Facebook/YouTube."""
    import numpy as np
    sr = 22050
    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    sig = np.zeros(n_samples, dtype=np.float64)

    if mood in ("calm", "history_doc"):
        # Warm cinematic ambient pad + gentle pentatonic chime (C major / A minor)
        chords = [
            (130.81, 196.00, 261.63, 329.63),  # Cmaj
            (110.00, 164.81, 220.00, 261.63),  # Am
            (174.61, 220.00, 261.63, 349.23),  # Fmaj
            (146.83, 220.00, 293.66, 329.63),  # Dm7
        ]
        bar_sec = 6.0
        n_bars = max(1, int(duration / bar_sec))
        for b in range(n_bars):
            s = int(b * bar_sec * sr)
            e = min(n_samples, int((b + 1) * bar_sec * sr))
            lt = t[s:e] - (b * bar_sec)
            env = np.sin(np.pi * np.clip(lt / bar_sec, 0.0, 1.0)) ** 0.7
            chord = chords[b % len(chords)]
            pad = sum(np.sin(2 * np.pi * f * lt) for f in chord) / len(chord)
            sig[s:e] += 0.28 * env * pad
        # Gentle soft pluck notes every 1.5s
        melody = [523.25, 659.25, 587.33, 440.00, 392.00, 523.25, 440.00, 329.63]
        step_sec = 1.5
        for i in range(int(duration / step_sec)):
            s = int(i * step_sec * sr)
            e = min(n_samples, int((i + 1) * step_sec * sr))
            lt = t[s:e] - (i * step_sec)
            env = np.exp(-lt * 3.2) * np.minimum(1.0, lt * 40.0)
            freq = melody[i % len(melody)]
            sig[s:e] += 0.14 * env * (0.7 * np.sin(2 * np.pi * freq * lt) + 0.3 * np.sin(2 * np.pi * (freq * 2.0) * lt))
    else:
        # Light, cheerful copyright-free marimba/plucky melody for cartoon mode
        notes = [261.63, 329.63, 392.00, 523.25, 392.00, 329.63, 293.66, 349.23, 440.00, 392.00, 329.63, 261.63]
        step_sec = 0.5
        for i in range(int(duration / step_sec)):
            s = int(i * step_sec * sr)
            e = min(n_samples, int((i + 1) * step_sec * sr))
            lt = t[s:e] - (i * step_sec)
            env = np.exp(-lt * 6.0) * np.minimum(1.0, lt * 60.0)
            freq = notes[i % len(notes)]
            sig[s:e] += 0.30 * env * np.sin(2 * np.pi * freq * lt)

    # Smooth loop crossfade at start/end
    fade_n = min(int(0.4 * sr), n_samples // 10)
    if fade_n > 0:
        sig[:fade_n] *= np.linspace(0.0, 1.0, fade_n)
        sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(sig * 32767.0, -32768, 32767).astype(np.int16).tobytes())


# [RAILWAY_REMOVED] @app.function(image=image, cpu=8.0, memory=16384, timeout=2400, volumes={"/outputs": video_volume}, secrets=[modal.Secret.from_name("video-tool-secrets")])
def process_video_job(job_id: str, req_data: dict):
    # V4_PROCESS_VIDEO_JOB_START
    try:
        for _k in ("item", "scene", "sc", "m", "payload", "meta", "data"):
            if isinstance(locals().get(_k), dict):
                _doc_patch_overlay_dict_v4(locals()[_k])
        for _ak in ("ass_content", "ass_text", "sub_text"):
            if isinstance(locals().get(_ak), str):
                locals()[_ak] = _doc_patch_ass_text_v4(locals()[_ak])
    except Exception:
        pass
    # V4_PROCESS_VIDEO_JOB_END
    # V3_PROCESS_VIDEO_JOB_START
    try:
        for _k in ("sc", "m", "req", "payload", "job", "scene"):
            if _k in locals():
                _doc_lock_obj_v3(locals()[_k])
    except Exception:
        pass
    # V3_PROCESS_VIDEO_JOB_END
    # V2_PROCESS_VIDEO_JOB_START
    try:
        _loc = locals()
        _locked = doc_lock_payload_v2(dict(_loc))
        for _k, _v in _locked.items():
            if _k in _loc and _k not in ("self", "request", "fastapi_app"):
                _loc[_k] = _v
    except Exception:
        pass
    # V2_PROCESS_VIDEO_JOB_END
    # DOC_JOB_LOCK_START
    try:
        _cfg = doc_era_lock_config(str(locals().get("topic") or locals().get("title") or ""), str(locals().get("art_style") or locals().get("style") or ""))
        if _cfg.get("force_disable_character_group"):
            for _gk in ("character_group", "char_group", "group_name"):
                if locals().get(_gk) in ("Space & Adventure", "ក្រុមអវកាស", "space"):
                    locals()[_gk] = None
    except Exception:
        pass
    # DOC_JOB_LOCK_END
    work_dir = Path(f"/tmp/{job_id}")
    work_dir.mkdir(parents=True, exist_ok=True)
    gemini_api_key = (req_data.get("gemini_api_key") or os.environ.get("GEMINI_API_KEY") or "").strip()
    claude_api_key = (req_data.get("claude_api_key") or os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    fal_key = (req_data.get("fal_api_key") or os.environ.get("FAL_API_KEY") or "").strip()
    voice_mode = req_data.get("voice") or "auto"
    voice_mode_type = (req_data.get("voice_mode_type") or "normal").strip().lower()
    language = (req_data.get("language") or "km").strip().lower()
    character_preset = (req_data.get("character_preset") or "auto_story").strip().lower()
    art_style = (req_data.get("art_style") or "modern_2d").strip().lower()
    enable_subtitle = bool(req_data.get("enable_subtitle", True))
    enable_dual_subtitle = bool(req_data.get("enable_dual_subtitle", True))
    subtitle_style = (req_data.get("subtitle_style") or "karaoke_gold").strip().lower()
    output_mode = (req_data.get("output_mode") or "cartoon").strip().lower()
    bg_mode = "ai_photo" if output_mode in ("ai_poster", "history_doc", "map_explainer") else (req_data.get("bg_mode") or "vector_2d").strip().lower()

    vid_w, vid_h = _resolve_dimensions(req_data.get("aspect_ratio") or "16:9", req_data.get("resolution") or "720p")
    scale_f = max(vid_w, vid_h) / 1280.0
    base_seed = random.randint(10000, 90000)

    try:
        pass

        logo_path = prepare_logo(req_data.get("logo_base64"), req_data.get("logo_size", "medium"), str(work_dir / "logo.png"), scale_f=scale_f)

        # ---- DEDICATED BRANCH: Original Khmer 2D MV Story Studio ----
        if output_mode == "music_mv":
            mv_preset = (req_data.get("mv_song_preset") or "khmer_acoustic_sad").strip()
            mv_audio_id = (req_data.get("mv_audio_id") or "").strip()
            mv_audio_mode = (req_data.get("mv_audio_mode") or "auto").strip().lower()
            mv_lyrics_raw = (req_data.get("mv_lyrics") or "").strip()
            mv_theme = (req_data.get("mv_theme") or "auto").strip().lower()
            mv_fx = (req_data.get("mv_fx") or "auto").strip().lower()
            mv_cast = (req_data.get("mv_cast_style") or "village_original").strip().lower()
            song_title = (req_data.get("topic") or "").strip() or ("Original Khmer Song" if language == "en" else "បទចម្រៀងខ្មែរផ្ទាល់ខ្លួន")
            preset_info = MV_SONG_PRESETS.get(mv_preset, MV_SONG_PRESETS["khmer_acoustic_sad"])

            jobs_db[job_id] = {"status": "processing", "progress": 6, "message": "🎵 កំពុងរៀបចំបទចម្រៀង និងទិន្នន័យសំឡេង..."}
            song_path = str(work_dir / "mv_song.mp3")
            used_custom_audio = False
            if mv_audio_id and re.match(r"^mv_audio_[a-f0-9]{6,18}\.(mp3|wav|m4a|ogg|aac|flac)$", mv_audio_id):
# [RAILWAY_REMOVED]                 video_volume.reload()
                cand_audio = f"/outputs/{mv_audio_id}"
                if os.path.exists(cand_audio) and os.path.getsize(cand_audio) > 2000:
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", cand_audio, "-t", "300", "-vn", "-c:a", "libmp3lame", "-b:a", "192k", song_path],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    used_custom_audio = True

            # Determine effective audio mode (uploaded MP3 always wins automatically!)
            eff_audio_mode = "upload_song" if used_custom_audio else ("poem_voice_bgm" if mv_audio_mode == "poem_voice_bgm" else "instrumental")
            target_dur = float(max(30, min(240, int(req_data.get("duration_minutes") or 1) * 60)))
            if used_custom_audio:
                total_dur = max(12.0, min(300.0, get_audio_duration(song_path)))
            else:
                total_dur = target_dur

            # 1) Prepare Lyrics + 1-to-1 AI Scene Direction tailored to `song_title`!
            jobs_db[job_id] = {"status": "processing", "progress": 14, "message": "✍️ កំពុងឱ្យ AI សរសេរទំនុកច្រៀង & រៀបប្លង់ថ្មីតាមចំណងជើង..."}
            parsed_user_lyrics = _parse_mv_lyrics_lines(mv_lyrics_raw, total_dur) if mv_lyrics_raw else []
            mv_fb_warn = ""
            ai_scene_plan = None

            has_lrc_ts_input = bool(re.search(r"\[\d{1,2}:\d{2}", mv_lyrics_raw))
            default_titles = {"Original Khmer Song", "Original Khmer MV", "បទចម្រៀងខ្មែរផ្ទាល់ខ្លួន"}

            # Smart UX fix: If user typed ONLY 1 un-timestamped line in mvLyrics (e.g. a song title or hook idea),
            # expand it into a full multi-scene MV instead of rendering 1 lonely 60-second scene!
            auto_expanded_note = ""
            if len(parsed_user_lyrics) == 1 and not has_lrc_ts_input:
                single_idea = parsed_user_lyrics[0]["text"].strip()
                if song_title in default_titles or not (req_data.get("topic") or "").strip():
                    song_title = single_idea[:60]
                    effective_topic = single_idea
                else:
                    effective_topic = f"{song_title} — {single_idea}"
                target_lines = max(6, min(18, int(round(total_dur / 5.5))))
                ai_items, fb_r = _generate_mv_storyboard_with_ai(
                    gemini_api_key, effective_topic, preset_info["mood"], language, target_lines,
                    claude_api_key=claude_api_key, existing_lyrics=None,
                    theme=mv_theme, fx_pref=mv_fx, cast_style=mv_cast,
                )
                ai_scene_plan = ai_items
                # Put the user's exact hook line at line 1 if AI succeeded & didn't already include it closely
                lyr_list = [x["lyric"] for x in ai_items]
                if not fb_r and single_idea and single_idea not in lyr_list[0]:
                    lyr_list[0] = single_idea
                    if ai_scene_plan:
                        ai_scene_plan[0]["lyric"] = single_idea
                lyric_entries = _parse_mv_lyrics_lines("\n".join(lyr_list), total_dur)
                if fb_r:
                    mv_fb_warn = f" (⚠️ {fb_r})"
                else:
                    auto_expanded_note = " • ✨ ពង្រីកពី 1 ជួរ → MV ពេញ"
            elif parsed_user_lyrics:
                raw_lines_only = [x["text"] for x in parsed_user_lyrics]
                ai_items, fb_r = _generate_mv_storyboard_with_ai(
                    gemini_api_key, song_title, preset_info["mood"], language, len(raw_lines_only),
                    claude_api_key=claude_api_key, existing_lyrics=raw_lines_only,
                    theme=mv_theme, fx_pref=mv_fx, cast_style=mv_cast,
                )
                ai_scene_plan = ai_items
                lyric_entries = parsed_user_lyrics
                if fb_r:
                    mv_fb_warn = f" (⚠️ {fb_r})"
            else:
                target_lines = max(6, min(18, int(round(total_dur / 5.5))))
                ai_items, fb_r = _generate_mv_storyboard_with_ai(
                    gemini_api_key, song_title, preset_info["mood"], language, target_lines,
                    claude_api_key=claude_api_key, existing_lyrics=None,
                    theme=mv_theme, fx_pref=mv_fx, cast_style=mv_cast,
                )
                ai_scene_plan = ai_items
                lyric_entries = _parse_mv_lyrics_lines("\n".join([x["lyric"] for x in ai_items]), total_dur)
                if fb_r:
                    mv_fb_warn = f" (⚠️ {fb_r})"

            # 2) Build final audio track: uploaded MP3 OR spoken poetry + ducked music OR pure instrumental
            if eff_audio_mode == "poem_voice_bgm":
                jobs_db[job_id] = {"status": "processing", "progress": 20, "message": "🎙️ កំពុងបង្កើតសំឡេងអានកំណាព្យស្រទន់ លាយភ្លេង..."}
                if language == "en":
                    p_voice = "en-US-AvaNeural" if ("Ava" in voice_mode or "Sreymom" in voice_mode) else "en-US-AndrewNeural"
                    p_rate, p_pitch = "-6%", "-2Hz" if "Andrew" in p_voice else "+0Hz"
                else:
                    p_voice = "km-KH-SreymomNeural" if ("Sreymom" in voice_mode or "Ava" in voice_mode) else "km-KH-PisethNeural"
                    p_rate, p_pitch = "-8%", "-3Hz" if "Piseth" in p_voice else "-1Hz"
                p_eq = "bass=g=2.2:f=130:w=0.6,treble=g=1.0:f=3400:w=0.5,acompressor=threshold=-20dB:ratio=2.2:attack=15:release=220"

                async def _synth_poem_lines():
                    sem_p = asyncio.Semaphore(4)
                    async def _one_ln(idx_l, le):
                        async with sem_p:
                            lp = str(work_dir / f"mv_v_{idx_l}.mp3")
                            await generate_khmer_tts(le["text"], p_voice, lp, rate=p_rate, pitch=p_pitch, af_filter=p_eq)
                            d_sec = get_audio_duration(lp)
                            return {"idx": idx_l, "text": le["text"], "audio_path": lp, "dur": d_sec}
                    return await asyncio.gather(*[_one_ln(i, le) for i, le in enumerate(lyric_entries)])

                spoken_items = sorted(asyncio.run(_synth_poem_lines()), key=lambda x: x["idx"])
                # Align exact timeline from actual spoken durations + natural poetic pauses
                has_lrc_ts = bool(re.search(r"\[\d{1,2}:\d{2}", mv_lyrics_raw))
                cur_t = 1.8
                new_entries = []
                voice_schedule = []
                for idx_l, sp in enumerate(spoken_items):
                    st_t = float(lyric_entries[idx_l]["start"]) if has_lrc_ts else cur_t
                    if has_lrc_ts and st_t < cur_t:
                        st_t = cur_t
                    et_t = st_t + max(1.8, float(sp["dur"]))
                    new_entries.append({"start": round(st_t, 2), "end": round(et_t + 0.55, 2), "text": sp["text"]})
                    voice_schedule.append({"start": round(st_t, 2), "audio_path": sp["audio_path"]})
                    cur_t = et_t + 0.95
                lyric_entries = new_entries
                total_dur = max(24.0, min(300.0, cur_t + 2.2))

                bgm_raw_p = str(work_dir / "mv_bgm_only.mp3")
                _generate_khmer_mv_song(bgm_raw_p, duration=total_dur, preset_id=mv_preset)
                _build_mv_voice_music_mix(bgm_raw_p, voice_schedule, total_dur, song_path)
            elif eff_audio_mode == "instrumental":
                _generate_khmer_mv_song(song_path, duration=target_dur, preset_id=mv_preset)
                total_dur = max(12.0, min(300.0, get_audio_duration(song_path)))

            fps = 16
            total_frames = max(1, int(math.ceil(total_dur * fps)))
            amp_env, beat_env = extract_beat_and_amp_envelope(song_path, total_frames, fps=fps)

            # Hide subtitles only if user turned subtitle checkbox OFF
            vis_lyrics = lyric_entries if enable_subtitle else []
            mv_scenes = _plan_mv_scenes(
                vis_lyrics if vis_lyrics else lyric_entries,
                total_dur, mv_theme, mv_fx, mv_preset,
                ai_scene_plan=ai_scene_plan,
                cast_style=mv_cast,
            )
            if not enable_subtitle:
                for sc in mv_scenes:
                    sc["lyrics"] = []

            cast_pal = _get_mv_cast_palette(mv_cast, base_seed)
            if language == "en":
                artist_lbl = "Custom Audio MV" if used_custom_audio else ("Spoken Poetry + BGM" if eff_audio_mode == "poem_voice_bgm" else preset_info["name_en"])
            else:
                artist_lbl = "បទចម្រៀងផ្ទាល់ខ្លួន" if used_custom_audio else ("អានកំណាព្យ • ភ្លេងខ្មែរ" if eff_audio_mode == "poem_voice_bgm" else "MV 2D • ចង្វាក់ភ្លេងខ្មែរ")

            jobs_db[job_id] = {"status": "processing", "progress": 28, "message": f"🎬 កំពុង Render MV ទាំង {len(mv_scenes)} ឈុតព្រមគ្នា...{mv_fb_warn}"}
            mv_clip_map = {}

            def _render_mv_one(sc):
                # V4__RENDER_MV_ONE_START
                try:
                    for _k in ("item", "scene", "sc", "m", "payload", "meta", "data"):
                        if isinstance(locals().get(_k), dict):
                            _doc_patch_overlay_dict_v4(locals()[_k])
                    for _ak in ("ass_content", "ass_text", "sub_text"):
                        if isinstance(locals().get(_ak), str):
                            locals()[_ak] = _doc_patch_ass_text_v4(locals()[_ak])
                except Exception:
                    pass
                # V4__RENDER_MV_ONE_END
                # V3__RENDER_MV_ONE_START
                try:
                    for _k in ("sc", "m", "req", "payload", "job", "scene"):
                        if _k in locals():
                            _doc_lock_obj_v3(locals()[_k])
                except Exception:
                    pass
                # V3__RENDER_MV_ONE_END
                sf0 = int(round(sc["start"] * fps))
                sf1 = int(round(sc["end"] * fps))
                clip_p = str(work_dir / f"mv_c_{sc['idx']}.mp4")
                ok = render_mv_scene_clip(
                    clip_p, vid_w, vid_h, sc, cast_pal,
                    amp_env[sf0:sf1], beat_env[sf0:sf1],
                    song_title, artist_lbl,
                    language=language,
                    logo_path=logo_path,
                    logo_position=req_data.get("logo_position", "top-right"),
                    fps=fps,
                )
                if not ok:
                    raise RuntimeError(f"MV Render បរាជ័យនៅឈុតទី {sc['idx'] + 1}")
                return sc["idx"], clip_p

            mv_done = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                futs = [executor.submit(_with_scene_error, _render_mv_one, sc, "MV Render") for sc in mv_scenes]
                for fut in concurrent.futures.as_completed(futs):
                    r_i, r_p = fut.result()
                    mv_clip_map[r_i] = r_p
                    mv_done += 1
                    prog = 28 + int((mv_done / max(1, len(mv_scenes))) * 62)
                    jobs_db[job_id] = {"status": "processing", "progress": prog, "message": f"⚡ MV Render រួចរាល់ {mv_done}/{len(mv_scenes)} ឈុត...{mv_fb_warn}"}

            ordered_clips = [mv_clip_map[i] for i in range(len(mv_scenes))]
            jobs_db[job_id] = {"status": "processing", "progress": 93, "message": "🎶 កំពុងផ្គុំ MV និងភ្ជាប់សំឡេង..."}
            c_file = work_dir / "mv_concat.txt"
            c_file.write_text("\n".join([f"file '{p}'" for p in ordered_clips]), encoding="utf-8")
            raw_mv = str(work_dir / "mv_raw.mp4")
            subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(c_file), "-c", "copy", raw_mv], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["ffmpeg", "-y", "-i", raw_mv, "-i", song_path, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", f"/outputs/{job_id}.mp4"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
# [RAILWAY_REMOVED]             video_volume.commit()
            mode_tag = "MP3 ផ្ទាល់ខ្លួន" if used_custom_audio else ("អានកំណាព្យ+ភ្លេង" if eff_audio_mode == "poem_voice_bgm" else "Instrumental")
            ai_tag = "" if mv_fb_warn else f" • ✨ AI ទំនុក & ប្លង់ថ្មី{auto_expanded_note}"
            jobs_db[job_id] = {"status": "completed", "progress": 100, "message": f"🎉 MV រួចរាល់ហើយ! ({len(mv_scenes)} ឈុត • {int(round(total_dur))}s • {mode_tag}{ai_tag}){mv_fb_warn} បងអាចមើល ឬទាញយកបាន។"}
            return

        start_msg = "កំពុងស្រាវជ្រាវទីតាំងផែនទីផ្កាយរណប និងកាលបរិច្ឆេទ..." if output_mode == "map_explainer" else ("កំពុងស្រាវជ្រាវ និងសរសេរឯកសារប្រវត្តិសាស្ត្រតាមជំពូក..." if output_mode == "history_doc" else "កំពុងសរសេរសាច់រឿង និងរៀបចំក្រុមតួអង្គ 2D...")
        jobs_db[job_id] = {"status": "processing", "progress": 5, "message": start_msg}
        sb_note = {}
        scenes = generate_storyboard(
            gemini_api_key,
            req_data["topic"],
            req_data["duration_minutes"],
            language,
            character_preset=character_preset,
            claude_api_key=claude_api_key,
            status_note_out=sb_note,
            output_mode=output_mode,
        )
        fb_warn = f" (⚠️ {sb_note['fallback_reason']} — សូមដាក់ Gemini API Key)" if sb_note.get("fallback_reason") else ""

        # Phase 1: Generate ALL TTS audio & AI scene images concurrently (Turbo Parallel Batching)
        jobs_db[job_id] = {"status": "processing", "progress": 12, "message": f"⚡ កំពុងបង្កើតសំឡេង និងរូបភាពទាំង {len(scenes)} ឈុតព្រមគ្នា..."}
        scene_meta = []
        for idx, scene in enumerate(scenes):
            chars = scene.get("characters") or []
            lead_char = next((c for c in chars if isinstance(c, dict) and c.get("speaking")), chars[0] if chars else {})
            if output_mode in ("history_doc", "map_explainer"):
                gender = "male" if voice_mode == "auto" else ("female" if "Sreymom" in voice_mode or "Ava" in voice_mode else "male")
                age_group = "adult"
            else:
                gender = str(lead_char.get("gender", "male" if idx % 2 == 0 else "female")).strip().lower()
                age_group = str(lead_char.get("age", "adult")).strip().lower()

            scene_voice, tts_rate, tts_pitch, af_filter = _resolve_voice_and_prosody(language, voice_mode, age_group, gender, voice_mode_type, output_mode=output_mode)
            audio_p, img_p, ass_p, clip_p = str(work_dir / f"s_{idx}.mp3"), str(work_dir / f"s_{idx}.jpg"), str(work_dir / f"s_{idx}.ass"), str(work_dir / f"c_{idx}.mp4")
            if language == "en":
                _ne = str(scene.get("narration_en") or "").strip()
                _nr = str(scene.get("narration") or "").strip()
                nar_txt = _ne if (_ne and not _has_khmer(_ne)) else (_nr if (_nr and not _has_khmer(_nr)) else (_ne or _nr or scene.get("narration_km") or "Hello everyone!"))
                sec_txt = (scene.get("narration_km") or "") if enable_dual_subtitle else None
            else:
                nar_txt = scene.get("narration_km") or scene.get("narration") or "សួស្តីអ្នកទាំងអស់គ្នា!"
                sec_txt = (scene.get("narration_en") or "") if enable_dual_subtitle else None

            scene_meta.append({
                "idx": idx,
                "scene": scene,
                "chars": chars,
                "lead_char": lead_char,
                "scene_voice": scene_voice,
                "tts_rate": tts_rate,
                "tts_pitch": tts_pitch,
                "af_filter": af_filter,
                "audio_p": audio_p,
                "img_p": img_p,
                "ass_p": ass_p,
                "clip_p": clip_p,
                "nar_txt": nar_txt,
                "sec_txt": sec_txt,
            })

        # === DOC_IMG_DIAG_V1 ===
        def _doc_img_diag_log(meta_list):
            ok_cnt = 0
            for item in meta_list:
                ip = item.get("img_p") or ""
                exists = bool(ip and Path(ip).exists() and Path(ip).stat().st_size > 4000)
                if exists:
                    ok_cnt += 1
                print(f"[DOC_IMG_DIAG s={item.get('idx')}] exists={exists} path={ip} wq={item.get('scene', {}).get('wiki_query')}")
            print(f"[DOC_IMG_DIAG_SUMMARY] total={len(meta_list)} with_img={ok_cnt}")

        async def _prepare_all_assets():
            sem = asyncio.Semaphore(5)
            job_photo_lock = asyncio.Lock()
            job_used_urls: set[str] = set()
            async def _prep_one(m):
                async with sem:
                    tasks = [generate_khmer_tts(m["nar_txt"], m["scene_voice"], m["audio_p"], rate=m["tts_rate"], pitch=m["tts_pitch"], af_filter=m["af_filter"])]
                    if bg_mode == "ai_photo":
                        _era_m = _detect_historical_era(req_data["topic"], str(m["scene"].get("wiki_query", "")), str(m["nar_txt"]))
                        m["era_info"] = _era_m
                        tasks.append(generate_scene_image(m["scene"].get("image_prompt_en", req_data["topic"]), m["img_p"], fal_key or None, vid_w, vid_h, m["idx"], base_seed, setting_en=str(m["scene"].get("setting_en", "")), emotion_en=str(m["lead_char"].get("emotion", "")), output_mode=output_mode, art_style=art_style, gemini_api_key=gemini_api_key or None, wiki_query=str(m["scene"].get("wiki_query", "")), topic=req_data["topic"], req_lock=job_photo_lock, used_urls=job_used_urls, allow_ai_fallback=False, era_info=_era_m))
                    res = await asyncio.gather(*tasks)
                    _, word_timings = res[0]
                    m["word_timings"] = word_timings
                    m["dur"] = get_audio_duration(m["audio_p"]) + 0.12
            await asyncio.gather(*[_prep_one(m) for m in scene_meta])
            if output_mode == "map_explainer":
                for m in scene_meta:
                    if not (os.path.exists(m["img_p"]) and os.path.getsize(m["img_p"]) > 4000):
                        m_era = (m.get("era_info") or {}).get("era_id", "modern")
                        same_era_imgs = [
                            x["img_p"] for x in scene_meta
                            if (x.get("era_info") or {}).get("era_id", "modern") == m_era
                            and os.path.exists(x["img_p"]) and os.path.getsize(x["img_p"]) > 4000
                        ]
                        pool = same_era_imgs if same_era_imgs else (
                            [] if m_era in ("khmer_rouge", "colonial_sangkum") else
                            [x["img_p"] for x in scene_meta if os.path.exists(x["img_p"]) and os.path.getsize(x["img_p"]) > 4000]
                        )
                        if pool:
                            prev_bytes = Path(scene_meta[m["idx"] - 1]["img_p"]).read_bytes() if m["idx"] > 0 and os.path.exists(scene_meta[m["idx"] - 1]["img_p"]) else None
                            picked = None
                            for off in range(len(pool)):
                                cand_p = pool[(m["idx"] + off) % len(pool)]
                                if prev_bytes is None or Path(cand_p).read_bytes() != prev_bytes:
                                    picked = cand_p
                                    break
                            src_p = picked or pool[m["idx"] % len(pool)]
                            Path(m["img_p"]).write_bytes(Path(src_p).read_bytes())
                            print(f"[Photo Reuse s={m['idx']} era={m_era}] reused {src_p}")


        asyncio.run(_prepare_all_assets())
        _doc_img_diag_log(scene_meta)

        # Phase 2: Render video clips in parallel (up to 4 scenes simultaneously on 8 vCPU)
        jobs_db[job_id] = {"status": "processing", "progress": 32, "message": f"🚀 កំពុង Render វីដេអូទាំង {len(scenes)} ឈុតព្រមគ្នា (Turbo Mode)..."}

        def _render_one_scene(m):
            # V4__RENDER_ONE_SCENE_START
            try:
                for _k in ("item", "scene", "sc", "m", "payload", "meta", "data"):
                    if isinstance(locals().get(_k), dict):
                        _doc_patch_overlay_dict_v4(locals()[_k])
                for _ak in ("ass_content", "ass_text", "sub_text"):
                    if isinstance(locals().get(_ak), str):
                        locals()[_ak] = _doc_patch_ass_text_v4(locals()[_ak])
            except Exception:
                pass
            # V4__RENDER_ONE_SCENE_END
            # V3__RENDER_ONE_SCENE_START
            try:
                for _k in ("sc", "m", "req", "payload", "job", "scene"):
                    if _k in locals():
                        _doc_lock_obj_v3(locals()[_k])
            except Exception:
                pass
            # V3__RENDER_ONE_SCENE_END
            idx = m["idx"]
            use_bg_img = m["img_p"] if (bg_mode == "ai_photo" and os.path.exists(m["img_p"])) else None
            if output_mode == "map_explainer":
                ok = render_map_explainer_scene(
                    m["audio_p"],
                    m["clip_p"],
                    m["dur"],
                    vid_w,
                    vid_h,
                    scene=m["scene"],
                    scene_idx=idx,
                    total_scenes=len(scenes),
                    topic=req_data["topic"],
                    language=language,
                    enable_subtitle=enable_subtitle,
                    enable_dual_subtitle=enable_dual_subtitle,
                    logo_path=logo_path,
                    logo_position=req_data.get("logo_position", "top-right"),
                    bg_img_path=use_bg_img,
                )
            elif output_mode == "history_doc":
                ok = render_history_doc_scene(
                    m["audio_p"],
                    m["clip_p"],
                    m["dur"],
                    vid_w,
                    vid_h,
                    scene=m["scene"],
                    scene_idx=idx,
                    total_scenes=len(scenes),
                    topic=req_data["topic"],
                    language=language,
                    enable_subtitle=enable_subtitle,
                    enable_dual_subtitle=enable_dual_subtitle,
                    logo_path=logo_path,
                    logo_position=req_data.get("logo_position", "top-right"),
                    bg_img_path=use_bg_img,
                )
            else:
                if enable_subtitle:
                    create_karaoke_ass_subtitle(m["nar_txt"], m["dur"], m["ass_p"], m["word_timings"], language, vid_w, vid_h, subtitle_style=subtitle_style, secondary_text=m["sec_txt"])
                is_human_poster = (output_mode == "ai_poster" and use_bg_img is not None)
                ok = render_svg_motion_scene(
                    m["audio_p"],
                    m["ass_p"] if enable_subtitle else None,
                    m["clip_p"],
                    m["dur"],
                    vid_w,
                    vid_h,
                    characters=m["chars"],
                    custom_scene_svg=str(m["scene"].get("scene_svg", "")),
                    scene_idx=idx,
                    logo_path=logo_path,
                    logo_position=req_data.get("logo_position", "top-right"),
                    bg_img_path=use_bg_img,
                    hide_svg_chars=is_human_poster,
                    art_style=art_style,
                )
            if not ok:
                raise RuntimeError(f"Render បរាជ័យនៅឈុតទី {idx + 1}")
            return idx, m["clip_p"]

        done_count = 0
        clip_map = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(_with_scene_error, _render_one_scene, m, "Render") for m in scene_meta]
            for fut in concurrent.futures.as_completed(futures):
                r_idx, r_clip = fut.result()
                clip_map[r_idx] = r_clip
                done_count += 1
                prog = 32 + int((done_count / max(1, len(scenes))) * 58)
                jobs_db[job_id] = {"status": "processing", "progress": prog, "message": f"⚡ Render រួចរាល់ {done_count}/{len(scenes)} ឈុត..."}

        clip_paths = [clip_map[i] for i in range(len(scenes))]

        jobs_db[job_id] = {"status": "processing", "progress": 93, "message": "កំពុងផ្គុំឈុតទាំងអស់ និងលាយភ្លេង..."}
        c_file = work_dir / "concat.txt"
        c_file.write_text("\n".join([f"file '{p}'" for p in clip_paths]), encoding="utf-8")
        raw_c = str(work_dir / "raw_concat.mp4")
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(c_file), "-c", "copy", raw_c], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Always use 100% original procedural copyright-free BGM to prevent Facebook/YouTube copyright claims
        moods = [str(s.get("bgm_mood", "calm")).strip().lower() for s in scenes if s.get("bgm_mood")]
        top_mood = "history_doc" if output_mode in ("history_doc", "map_explainer") else (Counter(moods).most_common(1)[0][0] if moods else "calm")
        bgm_path = str(work_dir / "safe_bgm.wav")
        _generate_safe_copyright_free_bgm(bgm_path, duration=24.0, mood=top_mood)

        subprocess.run(["ffmpeg", "-y", "-i", raw_c, "-stream_loop", "-1", "-i", bgm_path, "-filter_complex", "[0:a]volume=1.0[va];[1:a]volume=0.14[ba];[va][ba]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]", "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", f"/outputs/{job_id}.mp4"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
# [RAILWAY_REMOVED]         video_volume.commit()
        jobs_db[job_id] = {"status": "completed", "progress": 100, "message": f"រួចរាល់ហើយ! ({len(scenes)} ឈុត){fb_warn} បងអាចមើល ឬទាញយកវីដេអូបាន។"}
    except Exception as e:
        jobs_db[job_id] = {"status": "failed", "progress": 0, "message": f"មានបញ្ហា៖ {str(e)}"}


INDEX_HTML = r"""<!DOCTYPE html><html lang="km"><head><meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1.0"/><title>2D AI Video Studio (Visual Character Groups)</title>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Khmer:wght@400;600;700&display=swap" rel="stylesheet"/>
<style>
*{box-sizing:border-box;font-family:'Noto Sans Khmer',sans-serif}
body{margin:0;padding:16px 10px 44px;background:radial-gradient(circle at 50% 0%,#991b1b 0%,#450a0a 38%,#160707 82%,#0c0505 100%);color:#fef3c7;display:flex;justify-content:center;min-height:100vh}
.page-container{width:100%;max-width:540px}
.banner-card{border-radius:16px;overflow:hidden;border:1.5px solid #f59e0b;background:#1a0909;margin-bottom:14px;box-shadow:0 0 24px rgba(239,68,68,.45)}
.banner-card img{width:100%;display:block;object-fit:cover}
.banner-sub{background:linear-gradient(90deg,#450a0a,#7f1d1d,#450a0a);padding:8px 10px;text-align:center;font-size:12.5px;font-weight:700;color:#fde68a;border-top:1px solid rgba(245,158,11,.55)}
.app-wrap{width:100%;background:rgba(22,16,20,.92);border:1.5px solid rgba(245,158,11,.6);border-radius:16px;padding:14px}
.lang-bar,.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.lang-bar{margin-bottom:12px}
.lang-btn{padding:9px;border-radius:10px;border:1px solid rgba(245,158,11,.45);background:#23191d;color:#fde68a;font-weight:700;font-size:13px;cursor:pointer}
.lang-btn.active{background:linear-gradient(135deg,#ef4444,#dc2626);color:#fff;border-color:#fbbf24}
.field-group{margin-bottom:11px}
.sub-box{background:rgba(34,23,27,.72);border:1px solid rgba(245,158,11,.35);border-radius:12px;padding:10px 11px;margin-bottom:11px}
.label-row{display:flex;justify-content:space-between;align-items:center;margin-bottom:5px}
label{display:block;font-size:12.5px;font-weight:700;color:#fbbf24;margin-bottom:5px}
.label-row label{margin-bottom:0}
.saved-badge{padding:2px 9px;border-radius:999px;font-size:11px;font-weight:700;background:#15803d;color:#dcfce7;border:1px solid #4ade80;opacity:0;transition:opacity .2s}
.saved-badge.show{opacity:1}

/* Visual Character Selector Trigger Box */
.char-trigger-box{display:flex;align-items:center;justify-content:space-between;gap:10px;background:#171216;border:1.5px solid #f59e0b;border-radius:12px;padding:8px 10px;cursor:pointer;transition:all .18s}
.char-trigger-box:hover{background:#24181d;box-shadow:0 0 14px rgba(245,158,11,.28)}
.char-trigger-left{display:flex;align-items:center;gap:10px;min-width:0}
.char-trigger-thumb{width:92px;height:52px;border-radius:8px;overflow:hidden;border:1.5px solid #1e293b;flex-shrink:0;background:#bae6fd}
.char-trigger-meta{min-width:0}
.char-trigger-title{font-size:13px;font-weight:700;color:#fef08a;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.char-trigger-sub{font-size:11px;color:#fed7aa;opacity:.9;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.char-open-btn{padding:7px 11px;border-radius:9px;background:linear-gradient(135deg,#f59e0b,#d97706);color:#1c1008;font-weight:700;font-size:12px;border:none;cursor:pointer;flex-shrink:0}

/* Full Visual Modal Overlay */
.modal-backdrop{position:fixed;inset:0;background:rgba(8,4,4,.86);backdrop-filter:blur(4px);z-index:9999;display:none;align-items:center;justify-content:center;padding:12px}
.modal-backdrop.open{display:flex}
.modal-card{width:100%;max-width:680px;max-height:90vh;background:#1c1210;border:2px solid #f59e0b;border-radius:18px;display:flex;flex-direction:column;overflow:hidden;box-shadow:0 16px 48px rgba(0,0,0,.75)}
.modal-head{padding:12px 15px;background:linear-gradient(90deg,#450a0a,#7f1d1d,#450a0a);border-bottom:1px solid rgba(245,158,11,.45);display:flex;justify-content:space-between;align-items:center}
.modal-head-title{font-size:15px;font-weight:700;color:#fef08a}
.modal-head-sub{font-size:11.5px;color:#fed7aa}
.modal-close{background:#291815;border:1px solid #f59e0b;color:#fde68a;border-radius:8px;padding:4px 10px;font-weight:700;cursor:pointer}
.modal-body{padding:12px;overflow-y:auto;display:grid;grid-template-columns:1fr 1fr;gap:10px}
@media(max-width:460px){.modal-body{grid-template-columns:1fr}}
.visual-char-card{background:#140d0b;border:2px solid rgba(245,158,11,.35);border-radius:13px;padding:9px;cursor:pointer;transition:all .18s;display:flex;flex-direction:column}
.visual-char-card:hover{border-color:#fbbf24;transform:translateY(-1px)}
.visual-char-card.active{border-color:#facc15;background:linear-gradient(180deg,rgba(245,158,11,.18),rgba(124,58,237,.18));box-shadow:0 0 16px rgba(250,204,21,.3)}
.vc-title{font-size:13px;font-weight:700;color:#fef08a;margin-bottom:2px}
.vc-en{font-size:11px;color:#fed7aa;opacity:.85;margin-bottom:6px}
.vc-svg-box{width:100%;aspect-ratio:16/9;border-radius:9px;overflow:hidden;border:1.5px solid #1e293b;margin-bottom:6px}
.vc-svg-box svg{width:100%;height:100%;display:block}
.vc-foot{display:flex;justify-content:space-between;align-items:center;gap:6px}
.vc-desc{font-size:11px;color:#fde68a}
.vc-badge{font-size:10.5px;font-weight:700;padding:2px 8px;border-radius:999px;background:#15803d;color:#dcfce7;border:1px solid #4ade80;display:none;flex-shrink:0}
.visual-char-card.active .vc-badge{display:inline-block}
.modal-foot{padding:10px 14px;background:#140d0b;border-top:1px solid rgba(245,158,11,.35);display:flex;justify-content:flex-end}
.btn-confirm{padding:9px 18px;border-radius:10px;border:none;background:linear-gradient(135deg,#facc15,#d97706);color:#1c1008;font-weight:700;font-size:13px;cursor:pointer}

.api-link-btn{display:block;width:100%;margin-top:8px;padding:8px;border-radius:9px;text-align:center;text-decoration:none;font-size:12px;font-weight:700;color:#fef08a;background:rgba(180,83,9,.28);border:1px dashed #f59e0b}
textarea,input[type="text"],input[type="password"],select{width:100%;background:#171216;color:#fffbeb;border:1px solid rgba(245,158,11,.42);border-radius:9px;padding:9px 11px;font-size:13px;outline:none}
textarea{min-height:70px;resize:vertical}
details.extra-box{background:rgba(34,23,27,.65);border:1px solid rgba(245,158,11,.35);border-radius:11px;padding:8px 11px;margin-bottom:11px}
details.extra-box summary{font-size:12.5px;font-weight:700;color:#fbbf24;cursor:pointer;list-style:none;display:flex;justify-content:space-between}
details.extra-box[open] summary{margin-bottom:9px}
.btn{width:100%;padding:11px 14px;border-radius:10px;font-weight:700;font-size:13.5px;cursor:pointer;margin-top:7px;border:1px solid rgba(251,191,36,.45)}
.btn-purple{background:linear-gradient(135deg,#7c3aed,#4f46e5);color:#fff;border-color:#c4b5fd}
.btn-green{background:linear-gradient(135deg,#16a34a,#15803d);color:#fff;border-color:#4ade80}
.btn-admin-link{display:block;width:100%;margin-top:10px;padding:9px;border-radius:10px;text-align:center;text-decoration:none;font-weight:700;font-size:12.5px;color:#fbbf24;background:#23191d;border:1px solid rgba(245,158,11,.45)}
.status-box{margin-top:12px;background:#171216;border:1px solid #f59e0b;border-radius:11px;padding:11px;display:none}
.progress-bar{width:100%;height:9px;background:#2b1915;border-radius:999px;overflow:hidden;margin:7px 0}
.progress-fill{height:100%;width:0%;background:linear-gradient(90deg,#ef4444,#f59e0b,#facc15);transition:width .3s}
.video-preview{width:100%;border-radius:10px;border:1.5px solid #f59e0b;background:#000;margin:8px 0 6px;max-height:360px}
</style>
</head><body><div class="page-container">
<div class="banner-card"><img src="/banner.jpg" alt="2D AI Video Studio" onerror="this.style.display='none'"/><div class="banner-sub">✨ 2D AI Video Studio — Visual Character Groups ✨</div></div>
<div class="app-wrap">
<div class="lang-bar"><button type="button" id="btnLangKm" class="lang-btn active" onclick="setLanguage('km')">🇰🇭 ភាសាខ្មែរ (Khmer)</button><button type="button" id="btnLangEn" class="lang-btn" onclick="setLanguage('en')">🇺🇸 ភាសាអង់គ្លេស (English)</button></div>
<div class="field-group"><label id="lblTopic" for="topic">ប្រធានបទ ឬ សាច់រឿង (បោះប្រធានបទខ្លី ប្រព័ន្ធបង្កើតសាច់រឿង និងប្លង់អូតូ)</label><textarea id="topic" placeholder="ឧទាហរណ៍៖ តើនៅប្រទេសខ្មែរកន្លែងកម្សាន្តមួយណាដែលល្អជាងគេ? ឬ រឿងកំប្លែងគ្រួសារខ្មែរទៅដើរលេង..."></textarea></div>

<!-- Single Unified Character Group Selector with Live Visual Preview & Modal Popup -->
<div class="sub-box">
  <div class="label-row"><label>🎭 ក្រុមតួអង្គក្នុងវីដេអូ (Character Group)</label><span style="font-size:11px;color:#fde68a;">១០ ក្រុម</span></div>
  <div class="char-trigger-box" onclick="openCharModal()">
    <div class="char-trigger-left">
      <div id="activeCharThumb" class="char-trigger-thumb"></div>
      <div class="char-trigger-meta">
        <div id="activeCharTitle" class="char-trigger-title">1. អូតូតាមសាច់រឿង (Auto Story)</div>
        <div id="activeCharDesc" class="char-trigger-sub">AI បង្កើតតួអង្គគ្រប់ប្រភេទតាមសាច់រឿង</div>
      </div>
    </div>
    <button type="button" class="char-open-btn">👁️ មើល &amp; រើសតួអង្គ</button>
  </div>
</div>

<div class="grid-2 field-group"><div><label for="artStyle">🎨 ស្ទីលតួអង្គ (Art Style)</label><select id="artStyle"><option value="modern_2d" selected>🎨 Modern 2D (តុក្កតា 2D ទំនើប)</option><option value="modern_3d">🧊 Modern 3D (តុក្កតា 3D មានពន្លឺស្រមោល)</option><option value="chibi_cute">🥰 Chibi Cute (តួអង្គក្បាលធំគួរឲ្យស្រឡាញ់)</option><option value="comic_bold">💥 Comic Bold (ស្ទីល Comic ខ្សែដិត)</option></select></div><div><label for="enableDualSubtitle">🌐 Subtitle ពីរភាសា (Dual Sub)</label><select id="enableDualSubtitle"><option value="true" selected>✅ បើក ២ ភាសា (ខ្មែរ + អង់គ្លេស)</option><option value="false">១ ភាសាធម្មតា</option></select></div></div>
<div class="grid-2 field-group"><div><label for="enableSubtitle">អក្សររត់ (Subtitle)</label><select id="enableSubtitle"><option value="true" selected>បើក Subtitle</option><option value="false">បិទ Subtitle</option></select><select id="subtitleStyle" style="margin-top:6px;"><option value="karaoke_gold" selected>🎬 CapCut Gold Pop (លឿងលោតស្អាត)</option><option value="neon_cyan">💎 CapCut Cyan Pop (ខៀវស្រាលស្អាត)</option><option value="doc_gold_box">📜 History Gold Box (ប្រអប់ខ្មៅដូចឯកសារប្រវត្តិសាស្ត្រ)</option><option value="cinema_box">⬛ CapCut Bar Box (ផ្ទាំងខ្មៅស្អាត)</option><option value="comic_pop">🔥 CapCut Bold Pop (អក្សរធំច្បាស់)</option></select></div><div><label for="aspectRatio">ទំហំវីដេអូ</label><select id="aspectRatio"><option value="16:9" selected>ផ្តេក 16:9 (YouTube/FB)</option><option value="4:5">បញ្ឈរ 4:5 (Facebook / ឯកសារប្រវត្តិសាស្ត្រ)</option><option value="9:16">បញ្ឈរ 9:16 (TikTok/Reels)</option></select></div></div>
<div class="grid-2 field-group"><div><label for="durationMinutes">រយៈពេលវីដេអូ (១ ដល់ ១០ នាទី)</label><select id="durationMinutes"><option value="1" selected>១ នាទី (សាកល្បង)</option><option value="2">២ នាទី</option><option value="3">៣ នាទី</option><option value="4">៤ នាទី</option><option value="5">៥ នាទី</option><option value="7">៧ នាទី</option><option value="10">១០ នាទី</option></select></div><div><label for="voiceSelect">សំឡេងនិយាយវីដេអូ</label><select id="voiceSelect"><option value="auto" selected>អូតូតាមតួអង្គ (ប្រុស/ស្រី/ក្មេង/ចាស់)</option><option value="km-KH-PisethNeural">ប្រុស (Piseth - ខ្មែរ)</option><option value="km-KH-SreymomNeural">ស្រី (Sreymom - ខ្មែរ)</option><option value="en-US-AndrewNeural">Male (Andrew - English)</option><option value="en-US-AvaNeural">Female (Ava - English)</option></select></div></div>
<div class="grid-2 field-group"><div><label for="resolution">គុណភាពរូបភាព</label><select id="resolution"><option value="720p">⚡ 720p HD (លឿន)</option><option value="1080p" selected>✨ 1080p Full HD (រូបភាពច្បាស់ល្អ)</option></select></div><div><label for="bgMode">ផ្ទៃរូបភាពខាងក្រោយ</label><select id="bgMode"><option value="vector_2d" selected>🎨 2D Vector អូតូគ្រប់ប្លង់ (គ្មានដែនកំណត់)</option><option value="ai_photo">🖼️ រូប AI គូរអូតូ (Fal.ai / Flux)</option></select></div></div>
<div class="sub-box"><label for="logoFile">🖼️ ដាក់ឡូហ្គោលើវីដេអូ (Logo Watermark)</label><input id="logoFile" type="file" accept="image/*" onchange="handleLogoUpload(event)"/><div class="grid-2" style="margin-top:8px;"><div><label for="logoPosition">ទីតាំងឡូហ្គោ</label><select id="logoPosition"><option value="top-right" selected>ជ្រុងលើ-ស្តាំ</option><option value="top-left">ជ្រុងលើ-ឆ្វេង</option><option value="bottom-right">ជ្រុងក្រោម-ស្តាំ</option><option value="bottom-left">ជ្រុងក្រោម-ឆ្វេង</option></select></div><div><label for="logoSize">ទំហំឡូហ្គោ</label><select id="logoSize"><option value="small">តូច</option><option value="medium" selected>មធ្យម</option><option value="large">ធំ</option></select></div></div></div>
<div class="sub-box"><div class="label-row"><label for="accessCode">🔑 កូដប្រើប្រាស់ និង API Keys</label><span id="savedBadge" class="saved-badge">✓ បានរក្សាទុក</span></div><div class="grid-2"><input id="accessCode" type="text" autocomplete="off" placeholder="កូដប្រើប្រាស់ (Access Code)" oninput="saveKeysToLocal()"/><input id="geminiApiKey" type="password" autocomplete="new-password" placeholder="Gemini API Key (Free)..." oninput="saveKeysToLocal()"/></div><div style="margin-top:8px;"><input id="claudeApiKey" type="password" autocomplete="new-password" placeholder="Claude API Key (Optional)..." oninput="saveKeysToLocal()"/></div><a href="https://aistudio.google.com/apikey" target="_blank" rel="noopener noreferrer" class="api-link-btn">🔗 ចុចទីនេះដើម្បីចូលយក Gemini API Key Free</a></div>
<details class="extra-box"><summary><span>⚙️ ការកំណត់បន្ថែម (Fal.ai API Key)</span><span>▾</span></summary>
<div class="field-group"><label for="falApiKey">🎬 Fal.ai API Key (សម្រាប់មុខងាររូប AI)</label><input id="falApiKey" type="password" autocomplete="new-password" placeholder="ដាក់ Fal.ai Key ទីនេះ..." oninput="saveKeysToLocal()"/><a href="https://fal.ai/dashboard/keys" target="_blank" rel="noopener noreferrer" class="api-link-btn">🔗 ចុចទីនេះដើម្បីចូលទៅ Fal.ai (បង្កើត / ទិញ API Key)</a></div></details>
<div class="grid-2" style="margin-top:6px;">
  <button type="button" class="btn btn-purple" style="margin-top:0;" onclick="startVideoJobPlan('cartoon')">🎭 បង្កើតវីដេអូតុក្កតា (Cartoon 2D)</button>
  <button type="button" class="btn" style="margin-top:0;background:linear-gradient(135deg,#d97706,#b45309);color:#fff;border-color:#fde68a;" onclick="startVideoJobPlan('ai_poster')">🖼️ បង្កើត AI Poster (ទម្រង់មនុស្ស)</button>
</div>
<button type="button" class="btn" style="margin-top:8px;background:linear-gradient(135deg,#991b1b,#b45309);color:#fef08a;border:1.5px solid #facc15;box-shadow:0 4px 16px rgba(245,158,11,.32);" onclick="startVideoJobPlan('history_doc')">📜 បង្កើតវីដេអូឯកសារប្រវត្តិសាស្ត្រ (History Documentary)</button>
<button type="button" class="btn" style="margin-top:8px;background:linear-gradient(135deg,#0369a1,#0f766e);color:#e0f2fe;border:1.5px solid #38bdf8;box-shadow:0 4px 16px rgba(56,189,248,.32);" onclick="startVideoJobPlan('map_explainer')">🗺️ បង្កើតវីដេអូផែនទីផ្កាយរណប &amp; ប្រវត្តិ (3D Map &amp; Timeline)</button>
<details class="extra-box" style="margin-top:10px;border:1.5px solid #ec4899;background:rgba(48,14,34,.72);" open>
  <summary style="color:#f9a8d4;"><span>🎵 Original Khmer 2D MV Studio (បទចម្រៀង &amp; ចលនាតាមភ្លេង)</span><span>▾</span></summary>
  <div class="field-group"><label for="mvAudioMode">🎧 របៀបសំឡេង MV (Audio Mode)</label>
    <select id="mvAudioMode">
      <option value="auto" selected>✨ អូតូ (បើ Upload MP3 → បទច្រៀងពិត • បើអត់ → ភ្លេង Instrumental)</option>
      <option value="poem_voice_bgm">🎙️ អានកំណាព្យ/ទំនុកស្រទន់ + ភ្លេង (គ្មានសំឡេងច្រៀង)</option>
      <option value="instrumental">🎸 ភ្លេង Instrumental សុទ្ធ (គ្មានសំឡេងនិយាយ)</option>
    </select>
    <div style="font-size:11px;color:#fde68a;margin-top:4px;">💡 គ្មាន MP3 តែចង់ឮសំឡេងខ្មែរអានលើភ្លេង? រើស <b>«🎙️ អានកំណាព្យ/ទំនុកស្រទន់ + ភ្លេង»</b>។</div>
  </div>
  <div class="field-group"><label for="mvSongPreset">🎶 ជ្រើសបទចម្រៀងខ្មែរ (Copyright-Free Presets)</label>
    <select id="mvSongPreset">
      <option value="khmer_acoustic_sad" selected>💔 អគូស្ទិកឈឺចាប់ (Heartbreak Acoustic Ballad)</option>
      <option value="khmer_sunset_lofi">🌅 ថ្ងៃលិចអាឡោះអាល័យ (Sunset Lofi Chill)</option>
      <option value="khmer_rainy_piano">🌧️ ភ្លៀងរាត្រីឯកា (Rainy Night Piano)</option>
      <option value="khmer_village_romance">🌸 ស្នេហ៍ជនបទផ្អែមល្ហែម (Countryside Romance Guitar)</option>
      <option value="khmer_romvong_vibe">💃 រាំវង់សប្បាយរីករាយ (Khmer Romvong Groove)</option>
      <option value="khmer_epic_nostalgia">🌙 នឹកស្រុកកំណើត (Starry Night Nostalgia)</option>
    </select>
  </div>
  <div class="field-group">
    <label for="mvAudioFile">📂 ឬ Upload បទចម្រៀងផ្ទាល់ខ្លួន (MP3/WAV/M4A — សម្រាប់បទមានសិទ្ធិប្រើ)</label>
    <input id="mvAudioFile" type="file" accept="audio/*" onchange="handleMvAudioUpload(event)"/>
    <div id="mvAudioStatus" style="font-size:11.5px;color:#86efac;margin-top:4px;display:none;"></div>
  </div>
  <div class="grid-2 field-group">
    <div><label for="mvTheme">🎭 សាច់រឿង &amp; ពេលវេលា (MV Arc)</label>
      <select id="mvTheme">
        <option value="auto" selected>✨ អូតូតាមបទចម្រៀង</option>
        <option value="heartbreak_village">💔 ឈឺចាប់ជនបទ (ថ្ងៃ→លិច→យប់ផ្កាយ)</option>
        <option value="sunset_nostalgia">🌅 នឹកស្រណោះថ្ងៃលិច</option>
        <option value="rainy_night">🌧️ ភ្លៀងរាត្រីឯកា</option>
        <option value="love_blossom">🌸 ស្នេហ៍ផ្អែមល្ហែមស្រុកស្រែ</option>
        <option value="romvong_joy">💃 រាំវង់សប្បាយរីករាយ</option>
      </select>
    </div>
    <div><label for="mvFx">✨ បែបផែនពិសេស (Special FX)</label>
      <select id="mvFx">
        <option value="auto" selected>✨ អូតូ (ប្ដូរតាមអារម្មណ៍)</option>
        <option value="fireflies">🪲 អំពិលអំពែកពន្លឺមាស</option>
        <option value="rain">🌧️ តំណក់ភ្លៀង &amp; រលកទឹក</option>
        <option value="falling_leaves">🍂 ស្លឹកឈើជ្រុះថ្ងៃលិច</option>
        <option value="hearts">💖 បេះដូងអណ្ដែត</option>
        <option value="golden_dust">🌟 លម្អងពន្លឺផ្កាយ</option>
      </select>
    </div>
  </div>
  <div class="field-group"><label for="mvCastStyle">👥 តួអង្គ MV ផ្ទាល់ខ្លួន (Original Cast — មិនចម្លងពីគេ)</label>
    <select id="mvCastStyle">
      <option value="village_original" selected>🌾 អ្នកភូមិខ្មែរទំនើប (ពណ៌សម្លៀកបំពាក់ថ្មីរាល់វីដេអូ)</option>
      <option value="modern_youth">🧢 យុវវ័យទំនើប (Hoodie &amp; Cap)</option>
      <option value="classic_romance">👑 បុរាណស្នេហ៍ (ឈុតប្រពៃណីសូត្រ)</option>
      <option value="solo_dreamer">🌙 តួអង្គឯកា (Solo Night Thinker)</option>
    </select>
  </div>
  <div class="field-group">
    <label for="mvLyrics">📝 ទំនុកច្រៀង (Lyrics — ដាក់ច្រើនជួរ ឬ LRC • បើដាក់តែ ១ ជួរ ប្រព័ន្ធនឹងពង្រីកជា MV ពេញអូតូ)</label>
    <textarea id="mvLyrics" placeholder="ឧទាហរណ៍៖&#10;[00:03.00] ក្រោមម្លប់ដើមឈើក្បែរវាលស្រែ...&#10;[00:09.00] យើងធ្លាប់សើចលេងសប្បាយជាមួយគ្នា..."></textarea>
  </div>
  <button type="button" class="btn" style="margin-top:2px;background:linear-gradient(135deg,#db2777,#9333ea,#4f46e5);color:#fff;border:1.5px solid #f9a8d4;box-shadow:0 4px 18px rgba(236,72,153,.42);" onclick="startVideoJobPlan('music_mv')">🎶 បង្កើត MV ចម្រៀង 2D (Original Khmer MV)</button>
  <div style="font-size:11px;color:#fbcfe8;margin-top:6px;text-align:center;">💡 ណែនាំទំហំ <b>9:16</b> សម្រាប់ TikTok / Reels / FB Shorts</div>
</details>
<a href="/admin" class="btn-admin-link">🔐 បើកផ្ទាំងគ្រប់គ្រង Admin Panel (/admin)</a>
<div id="statusBox" class="status-box"><div id="statusMsg" style="font-size:13px;font-weight:700;color:#facc15;">កំពុងដំណើរការ...</div><div class="progress-bar"><div id="progressFill" class="progress-fill"></div></div><div id="downloadWrap" style="display:none;margin-top:8px;"><video id="videoPreview" class="video-preview" controls playsinline></video><a id="downloadLink" href="#" download class="btn btn-green" style="display:block;text-align:center;text-decoration:none;">⬇️ ទាញយកវីដេអូ MP4</a></div></div>
</div></div>

<!-- Visual Character Group Modal -->
<div id="charModal" class="modal-backdrop" onclick="if(event.target===this) closeCharModal()">
  <div class="modal-card">
    <div class="modal-head">
      <div>
        <div class="modal-head-title">🎭 ជ្រើសរើសក្រុមតួអង្គ (Select Character Group)</div>
        <div class="modal-head-sub">ចុចលើរូបភាពក្រុមតួអង្គណាមួយដែលបងចង់ឱ្យបង្ហាញនៅក្នុងវីដេអូ</div>
      </div>
      <button type="button" class="modal-close" onclick="closeCharModal()">✕ បិទ</button>
    </div>
    <div id="modalCharGrid" class="modal-body"></div>
    <div class="modal-foot">
      <button type="button" class="btn-confirm" onclick="closeCharModal()">✓ យល់ព្រម / បន្តទៅមុខ (Confirm)</button>
    </div>
  </div>
</div>

<script>
let currentLang="km",selectedCharPreset="auto_story",activePollTimer=null;
window.uploadedLogoBase64=null;
const KEY_FIELDS=["accessCode","geminiApiKey","claudeApiKey","falApiKey"];

const CHAR_GROUPS = [
  {id:"auto_story",title:"1. ក្រុមសាច់រឿងចម្រុះ (Auto Story)",en:"(Auto Story)",desc:"តួអង្គចម្រុះតាមសាច់រឿង (មួក Beanie, កន្ត្រក, មួក Cap)",sky:"#BAE6FD",ground:"#4ADE80",chars:[{g:"male",a:"adult",sh:"#0284C7",pa:"#1E293B",hg:"beanie",pose:"wave"},{g:"female",a:"adult",sh:"#EC4899",pa:"#1E293B",sk:true,pr:"basket",pose:"point"},{g:"male",a:"kid",sh:"#F97316",pa:"#1E293B",hg:"cap",pose:"stand"}]},
  {id:"khmer_family",title:"2. ក្រុមគ្រួសារខ្មែរ (Khmer Family)",en:"(Khmer Family)",desc:"លោកតាពាក់វ៉ែនតា លោកយាយបួងសក់ ពូ និងមីង",sky:"#FEF3C7",ground:"#86EFAC",chars:[{g:"male",a:"elder",sh:"#F8FAFC",pa:"#334155",nk:"krama",pose:"stand"},{g:"female",a:"elder",sh:"#7C3AED",pa:"#1E293B",sk:true,hg:"bun",nk:"krama",pose:"point"},{g:"male",a:"adult",sh:"#0284C7",pa:"#1E293B",nk:"krama",pose:"wave"},{g:"female",a:"adult",sh:"#EC4899",pa:"#1E293B",sk:true,pose:"stand"}]},
  {id:"khmer_village",title:"3. ក្រុមអ្នកភូមិ & ផ្សារ (Villagers & Market)",en:"(Villagers & Market)",desc:"អ្នកភូមិពាក់មួកស្លឹកត្នោត កន្ត្រកផ្លែឈើ និងក្រមា",sky:"#FED7AA",ground:"#4ADE80",chars:[{g:"female",a:"adult",sh:"#EC4899",pa:"#1E293B",sk:true,pr:"basket",pose:"point"},{g:"male",a:"adult",sh:"#0284C7",pa:"#1E293B",hg:"hat",nk:"krama",pose:"wave"},{g:"female",a:"adult",sh:"#16A34A",pa:"#1E293B",sk:true,hg:"hat",pr:"basket",pose:"stand"}]},
  {id:"modern_youth",title:"4. ក្រុមការិយាល័យ (Office & Youth)",en:"(Office & Youth)",desc:"បុគ្គលិកពាក់ក្រវ៉ាត់ក កាន់កាបូប ទូរស័ព្ទ និងសៀវភៅ",sky:"#E0E7FF",ground:"#CBD5E1",chars:[{g:"male",a:"adult",sh:"#1E3A8A",pa:"#1E293B",nk:"tie",pr:"bag",pose:"point"},{g:"female",a:"adult",sh:"#F43F5E",pa:"#1E293B",sk:true,pr:"phone",pose:"wave"},{g:"male",a:"adult",sh:"#0F766E",pa:"#1E293B",nk:"tie",pr:"book",pose:"stand"}]},
  {id:"school_kids",title:"5. ក្រុមសិស្ស & គ្រូបង្រៀន (School)",en:"(School & Teacher)",desc:"អ្នកគ្រូបង្រៀន និងសិស្សស្លៀកពាក់ឯកសណ្ឋានសាលា",sky:"#FEF9C3",ground:"#86EFAC",chars:[{g:"female",a:"adult",sh:"#7C3AED",pa:"#1E293B",sk:true,pr:"book",pose:"point"},{g:"male",a:"kid",sh:"#FFFFFF",pa:"#1E3A8A",pr:"book",pose:"wave"},{g:"female",a:"kid",sh:"#FFFFFF",pa:"#1E293B",sk:true,pr:"book",pose:"stand"}]},
  {id:"hospital_heroes",title:"6. ក្រុមគ្រូពេទ្យ (Hospital Team)",en:"(Hospital Team)",desc:"គ្រូពេទ្យពាក់ Stethoscope ឈុតពេទ្យ និងកុមារ",sky:"#CCFBF1",ground:"#E2E8F0",chars:[{g:"male",a:"adult",sh:"#FFFFFF",pa:"#1E293B",nk:"stethoscope",pose:"point"},{g:"female",a:"adult",sh:"#38BDF8",pa:"#0284C7",nk:"stethoscope",pose:"wave"},{g:"male",a:"kid",sh:"#F97316",pa:"#1E293B",pose:"stand"}]},
  {id:"royal_legend",title:"7. ក្រុមរឿងព្រេង & ស្ដេច (Royal Legend)",en:"(Royal Legend)",desc:"តួអង្គពាក់ម្កុដមាស សំពត់បុរាណ និងលោកតា",sky:"#FCE7F3",ground:"#FDE047",chars:[{g:"male",a:"adult",sh:"#DC2626",pa:"#F59E0B",hg:"crown",pose:"point"},{g:"female",a:"adult",sh:"#7C3AED",pa:"#1E293B",sk:true,hg:"crown",pose:"wave"},{g:"male",a:"elder",sh:"#F8FAFC",pa:"#1E293B",nk:"krama",pose:"stand"}]},
  {id:"sci_fi_adventure",title:"8. ក្រុមអវកាស (Space & Adventure)",en:"(Space & Adventure)",desc:"តួអង្គពាក់មួក Helmet ឈុតផ្សងព្រេងពណ៌ស និងទឹកក្រូច",sky:"#1E1B4B",ground:"#475569",chars:[{g:"male",a:"adult",sh:"#F8FAFC",pa:"#CBD5E1",hg:"helmet",pose:"wave"},{g:"female",a:"adult",sh:"#F97316",pa:"#334155",hg:"helmet",pose:"point"},{g:"male",a:"kid",sh:"#38BDF8",pa:"#1E293B",hg:"helmet",pose:"stand"}]},
  {id:"monk_heritage",title:"9. ក្រុមវត្តអារាម (Monks & Pagoda)",en:"(Monks & Pagoda)",desc:"ព្រះសង្ឃស្បង់ពណ៌ទឹកក្រូច ពុទ្ធបរិស័ទ និងក្មេងវត្ត",sky:"#FFEDD5",ground:"#4ADE80",chars:[{g:"male",a:"elder",sh:"#F97316",pa:"#EA580C",pose:"wave"},{g:"female",a:"adult",sh:"#F8FAFC",pa:"#1E293B",sk:true,nk:"krama",pose:"stand"},{g:"male",a:"kid",sh:"#38BDF8",pa:"#1E293B",hg:"cap",pose:"point"}]},
  {id:"martial_action",title:"10. ក្រុមក្បាច់គុន & កីឡា (Action & Sports)",en:"(Action & Sports)",desc:"តួអង្គកាយវិការស្វាហាប់ ឈុតក្រហម ស្វាយ និងខៀវ",sky:"#FEF2F2",ground:"#94A3B8",chars:[{g:"male",a:"adult",sh:"#DC2626",pa:"#1E293B",nk:"krama",pose:"point"},{g:"female",a:"adult",sh:"#7C3AED",pa:"#1E293B",pose:"wave"},{g:"male",a:"kid",sh:"#0284C7",pa:"#1E293B",hg:"cap",pose:"stand"}]}
];


function buildMiniCharSvg(c, cx, cy, sc){
  const isFem = c.g === "female", isEld = c.a === "elder";
  const hairC = isEld ? "#CBD5E1" : "#1E293B", skinC = isFem ? "#FDBA74" : "#F59E0B";
  const hairBack = isFem ? `<path d="M74 118 C74 52, 226 52, 226 118 L222 214 Q150 232 78 214 Z" fill="${hairC}" stroke="#1E293B" stroke-width="5"/>` : "";
  let hg = `<path d="M78 112 C78 52, 222 52, 222 112 C200 82, 100 82, 78 112 Z" fill="${hairC}" stroke="#1E293B" stroke-width="4.5"/>`;
  if(c.hg==="beanie") hg = `<path d="M80 104 C82 50, 218 50, 220 104 Z" fill="#F97316" stroke="#1E293B" stroke-width="5"/><rect x="78" y="94" width="144" height="18" rx="9" fill="#FDBA74" stroke="#1E293B" stroke-width="4"/>`;
  else if(c.hg==="bun") hg = `<circle cx="150" cy="48" r="24" fill="${hairC}" stroke="#1E293B" stroke-width="4.5"/>` + hg;
  else if(c.hg==="cap") hg = `<path d="M80 102 C84 54, 216 54, 220 102 Z" fill="#2563EB" stroke="#1E293B" stroke-width="4.5"/><rect x="80" y="94" width="168" height="15" rx="7" fill="#1D4ED8" stroke="#1E293B" stroke-width="4"/>`;
  else if(c.hg==="hat") hg = `<ellipse cx="150" cy="96" rx="96" ry="18" fill="#FDE047" stroke="#1E293B" stroke-width="4.5"/><path d="M98 94 C104 54, 196 54, 202 94 Z" fill="#FACC15" stroke="#1E293B" stroke-width="4.5"/>`;
  else if(c.hg==="crown") hg = `<polygon points="94,86 110,46 132,72 150,38 168,72 190,46 206,86" fill="#FACC15" stroke="#1E293B" stroke-width="4.5" stroke-linejoin="round"/>`;
  else if(c.hg==="helmet") hg = `<path d="M76 112 C76 46, 224 46, 224 112 Z" fill="#FACC15" stroke="#1E293B" stroke-width="5"/><rect x="70" y="102" width="160" height="15" rx="7" fill="#EAB308" stroke="#1E293B" stroke-width="4"/>`;

  let nk = "";
  if(c.nk==="krama") nk = `<path d="M104 196 Q150 228 196 196 L202 222 Q150 252 98 222 Z" fill="#EF4444" stroke="#1E293B" stroke-width="4.5"/><path d="M118 204 L118 226 M140 210 L140 234 M160 210 L160 234 M182 204 L182 226" stroke="#FFFFFF" stroke-width="3"/>`;
  else if(c.nk==="tie") nk = `<polygon points="150,202 141,254 150,268 159,254" fill="#FACC15" stroke="#1E293B" stroke-width="3.5"/>`;
  else if(c.nk==="stethoscope") nk = `<path d="M124 202 Q124 256 150 256 Q176 256 176 202" stroke="#334155" stroke-width="5" fill="none"/><circle cx="150" cy="264" r="10" fill="#94A3B8" stroke="#1E293B" stroke-width="3.5"/>`;

  const gl = (isEld && !isFem) ? `<g stroke="#1E293B" stroke-width="3.5" fill="none"><circle cx="126" cy="130" r="18"/><circle cx="174" cy="130" r="18"/><line x1="144" y1="130" x2="156" y2="130"/></g>` : "";
  const sk = c.sk ? `<path d="M104 260 L196 260 L204 308 L96 308 Z" fill="#6D28D9" stroke="#1E293B" stroke-width="4.5"/>` : "";
  let pr = "";
  if(c.pr==="basket") pr = `<g transform="translate(-14,76)"><circle cx="-8" cy="-4" r="10" fill="#22C55E" stroke="#1E293B" stroke-width="3.5"/><circle cx="8" cy="-4" r="10" fill="#EF4444" stroke="#1E293B" stroke-width="3.5"/><polygon points="-22,0 22,0 16,28 -16,28" fill="#F59E0B" stroke="#1E293B" stroke-width="4"/></g>`;
  else if(c.pr==="book") pr = `<rect x="-28" y="64" width="32" height="26" rx="4" fill="#38BDF8" stroke="#1E293B" stroke-width="3.5"/>`;
  else if(c.pr==="phone") pr = `<rect x="-22" y="60" width="20" height="32" rx="4" fill="#1E293B" stroke="#1E293B" stroke-width="3"/>`;
  else if(c.pr==="bag") pr = `<rect x="-26" y="70" width="30" height="28" rx="6" fill="#D97706" stroke="#1E293B" stroke-width="4"/>`;
  const armRot = (c.pose==="wave"||c.pose==="point") ? ` rotate(-65)` : "";

  return `<g transform="translate(${cx},${cy}) scale(${sc.toFixed(2)})">
    <ellipse cx="150" cy="370" rx="54" ry="12" fill="rgba(15,23,42,0.22)"/>
    <rect x="114" y="296" width="28" height="62" rx="10" fill="${c.pa}" stroke="#1E293B" stroke-width="4.5"/>
    <rect x="158" y="296" width="28" height="62" rx="10" fill="${c.pa}" stroke="#1E293B" stroke-width="4.5"/>
    <ellipse cx="126" cy="362" rx="18" ry="10" fill="#92400E" stroke="#1E293B" stroke-width="4"/>
    <ellipse cx="174" cy="362" rx="18" ry="10" fill="#92400E" stroke="#1E293B" stroke-width="4"/>
    <rect x="104" y="196" width="92" height="106" rx="24" fill="${c.sh}" stroke="#1E293B" stroke-width="5"/>
    ${sk}${nk}
    <g transform="translate(106,214)"><rect x="-26" y="0" width="28" height="72" rx="14" fill="${c.sh}" stroke="#1E293B" stroke-width="4.5"/><circle cx="-12" cy="76" r="14" fill="${skinC}" stroke="#1E293B" stroke-width="4"/>${pr}</g>
    <g transform="translate(194,214)${armRot}"><rect x="-2" y="0" width="28" height="72" rx="14" fill="${c.sh}" stroke="#1E293B" stroke-width="4.5"/><circle cx="12" cy="76" r="14" fill="${skinC}" stroke="#1E293B" stroke-width="4"/></g>
    ${hairBack}
    <circle cx="150" cy="126" r="70" fill="${skinC}" stroke="#1E293B" stroke-width="5"/>
    ${hg}
    <circle cx="126" cy="130" r="16" fill="#FFFFFF" stroke="#1E293B" stroke-width="4"/><circle cx="128" cy="130" r="5.5" fill="#1E293B"/>
    <circle cx="174" cy="130" r="16" fill="#FFFFFF" stroke="#1E293B" stroke-width="4"/><circle cx="172" cy="130" r="5.5" fill="#1E293B"/>
    ${gl}
    <path d="M134 162 Q150 176 166 162" stroke="#1E293B" stroke-width="5" fill="none" stroke-linecap="round"/>
  </g>`;
}

function buildGroupSvg(grp){
  const n = grp.chars.length;
  const parts = grp.chars.map((c, i) => {
    let sc = n <= 3 ? 0.72 : 0.62;
    if(c.a === "kid") sc *= 0.85;
    const step = 560 / (n + 1);
    const cx = Math.round(step * (i + 1) - 150 * sc);
    const cy = Math.round(28 + (0.72 - sc) * 260);
    return buildMiniCharSvg(c, cx, cy, sc);
  }).join("");
  return `<svg viewBox="0 0 560 310" xmlns="http://www.w3.org/2000/svg"><rect width="560" height="310" fill="${grp.sky}"/><rect x="0" y="232" width="560" height="78" fill="${grp.ground}" stroke="#1E293B" stroke-width="3"/>${parts}</svg>`;
}

function renderCharSelectorUI(){
  const activeGrp = CHAR_GROUPS.find(g => g.id === selectedCharPreset) || CHAR_GROUPS[0];
  document.getElementById("activeCharThumb").innerHTML = buildGroupSvg(activeGrp);
  document.getElementById("activeCharTitle").textContent = `${activeGrp.title} ${activeGrp.en}`;
  document.getElementById("activeCharDesc").textContent = activeGrp.desc;

  const grid = document.getElementById("modalCharGrid");
  grid.innerHTML = CHAR_GROUPS.map(g => `
    <div class="visual-char-card ${g.id === selectedCharPreset ? 'active' : ''}" onclick="chooseCharGroup('${g.id}')">
      <div class="vc-title">${g.title}</div>
      <div class="vc-en">${g.en}</div>
      <div class="vc-svg-box">${buildGroupSvg(g)}</div>
      <div class="vc-foot">
        <span class="vc-desc">${g.desc}</span>
        <span class="vc-badge">✓ បានរើស</span>
      </div>
    </div>
  `).join("");
}

function chooseCharGroup(id){
  selectedCharPreset = id;
  localStorage.setItem("kh2d_charPreset", id);
  renderCharSelectorUI();
}
function openCharModal(){ renderCharSelectorUI(); document.getElementById("charModal").classList.add("open"); }
function closeCharModal(){ document.getElementById("charModal").classList.remove("open"); }

function loadSavedKeys(){
  let h=false;
  KEY_FIELDS.forEach(i=>{const v=localStorage.getItem("kh2d_"+i);if(v){document.getElementById(i).value=v;h=true;}});
  if(h)document.getElementById("savedBadge").classList.add("show");
  const savedPreset = localStorage.getItem("kh2d_charPreset");
  if(savedPreset && CHAR_GROUPS.some(g=>g.id===savedPreset)) selectedCharPreset = savedPreset;
  renderCharSelectorUI();
}
function saveKeysToLocal(){KEY_FIELDS.forEach(i=>localStorage.setItem("kh2d_"+i,document.getElementById(i).value.trim()));document.getElementById("savedBadge").classList.add("show");}
function setLanguage(l){currentLang=l;document.getElementById("btnLangKm").classList.toggle("active",l==="km");document.getElementById("btnLangEn").classList.toggle("active",l==="en");document.getElementById("lblTopic").textContent=l==="en"?"Topic or Story (Enter a short prompt, AI builds full story & scenes)":"ប្រធានបទ ឬ សាច់រឿង (បោះប្រធានបទខ្លី ប្រព័ន្ធបង្កើតសាច់រឿង និងប្លង់អូតូ)";const ds=document.getElementById("enableDualSubtitle");if(ds)ds.value=(l==="en")?"false":"true";}
function handleLogoUpload(e){const f=e.target.files&&e.target.files[0];if(!f){window.uploadedLogoBase64=null;return;}const r=new FileReader();r.onload=()=>{window.uploadedLogoBase64=r.result;};r.readAsDataURL(f);}
window.uploadedMvAudioId=null;
async function handleMvAudioUpload(e){
  const f=e.target.files&&e.target.files[0];
  const st=document.getElementById("mvAudioStatus");
  if(!f){window.uploadedMvAudioId=null;if(st)st.style.display="none";return;}
  if(f.size>25*1024*1024){alert("ឯកសារបទចម្រៀងធំពេក (អតិបរមា 25MB)!");e.target.value="";return;}
  if(st){st.style.display="block";st.style.color="#fde68a";st.textContent="⏳ កំពុង Upload បទចម្រៀង...";}
  try{
    const r=await fetch("/api/upload-audio",{method:"POST",headers:{"Content-Type":f.type||"application/octet-stream","X-Filename":encodeURIComponent(f.name||"song.mp3")},body:f});
    const raw=await r.text();
    let d=null;
    try{d=JSON.parse(raw);}catch(_e){d=null;}
    if(!r.ok||!d||!d.audio_id){
      const clean=(raw||"").replace(/<[^>]*>/g," ").replace(/\s+/g," ").trim().slice(0,120);
      throw new Error((d&&d.detail)||`Upload failed (${r.status}) ${clean}`);
    }
    window.uploadedMvAudioId=d.audio_id;
    if(st){st.style.color="#86efac";st.textContent=`✓ បាន Upload រួច៖ ${f.name} (${(f.size/1048576).toFixed(1)} MB)`;}
  }catch(err){
    window.uploadedMvAudioId=null;
    if(st){st.style.color="#fca5a5";st.textContent=`❌ Upload បរាជ័យ៖ ${err.message}`;}
  }
}
function buildPayload(modeOverride){saveKeysToLocal();const om=(modeOverride||"cartoon");const bm=(om==="ai_poster"||om==="history_doc")?"ai_photo":document.getElementById("bgMode").value;return{topic:document.getElementById("topic").value.trim()||(om==="music_mv"?(currentLang==="en"?"Original Khmer MV":"បទចម្រៀងខ្មែរផ្ទាល់ខ្លួន"):""),mv_song_preset:document.getElementById("mvSongPreset")?document.getElementById("mvSongPreset").value:"khmer_acoustic_sad",mv_audio_id:window.uploadedMvAudioId||null,mv_lyrics:document.getElementById("mvLyrics")?document.getElementById("mvLyrics").value.trim()||null:null,mv_theme:document.getElementById("mvTheme")?document.getElementById("mvTheme").value:"auto",mv_fx:document.getElementById("mvFx")?document.getElementById("mvFx").value:"auto",mv_cast_style:document.getElementById("mvCastStyle")?document.getElementById("mvCastStyle").value:"village_original",mv_audio_mode:document.getElementById("mvAudioMode")?document.getElementById("mvAudioMode").value:"auto",language:currentLang,duration_minutes:parseInt(document.getElementById("durationMinutes").value,10)||1,voice:document.getElementById("voiceSelect").value,voice_mode_type:"normal",character_preset:selectedCharPreset,art_style:document.getElementById("artStyle").value,enable_subtitle:document.getElementById("enableSubtitle").value==="true",enable_dual_subtitle:document.getElementById("enableDualSubtitle").value==="true",subtitle_style:document.getElementById("subtitleStyle").value,bg_mode:bm,output_mode:om,aspect_ratio:document.getElementById("aspectRatio").value,resolution:document.getElementById("resolution").value,logo_base64:window.uploadedLogoBase64,logo_position:document.getElementById("logoPosition").value,logo_size:document.getElementById("logoSize").value,gemini_api_key:document.getElementById("geminiApiKey").value.trim()||null,claude_api_key:document.getElementById("claudeApiKey").value.trim()||null,fal_api_key:document.getElementById("falApiKey").value.trim()||null,access_code:document.getElementById("accessCode").value.trim()||null};}
let isStartingVideoJob=false;
async function startVideoJobPlan(modeOverride){
  if(isStartingVideoJob)return;
  isStartingVideoJob=true;
  const p=buildPayload(modeOverride);
  const statusBox=document.getElementById("statusBox");
  const statusMsg=document.getElementById("statusMsg");
  const progFill=document.getElementById("progressFill");
  const dlWrap=document.getElementById("downloadWrap");
  if(!p.topic){
    isStartingVideoJob=false;
    alert(currentLang==="en"?"Please enter a topic!":"សូមបញ្ចូលប្រធានបទជាមុនសិន!");
    return;
  }
  statusBox.style.display="block";
  dlWrap.style.display="none";
  progFill.style.width="3%";
  statusMsg.textContent=(p.output_mode==="music_mv")?"🎶 កំពុងចាប់ផ្ដើម MV ចម្រៀង 2D (Beat-Sync & Story Arc)...":(p.output_mode==="map_explainer")?"កំពុងចាប់ផ្ដើមវីដេអូផែនទីផ្កាយរណប (3D Map & Timeline)...":(p.output_mode==="history_doc")?"កំពុងចាប់ផ្ដើមវីដេអូឯកសារប្រវត្តិសាស្ត្រ (History Documentary)...":((p.output_mode==="ai_poster")?"កំពុងចាប់ផ្ដើម AI Poster (ទម្រង់មនុស្ស)...":"កំពុងចាប់ផ្ដើមវីដេអូតុក្កតា (Cartoon 2D)...");
  statusBox.scrollIntoView({behavior:"smooth",block:"nearest"});
  const pl=document.getElementById("videoPreview");
  pl.pause();
  pl.removeAttribute("src");
  try{
    const res=await fetch("/api/generate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(p)});
    const rawTxt=await res.text();
    let d=null;
    try{d=JSON.parse(rawTxt);}catch(_e){d=null;}
    if(!res.ok||!d||!d.job_id){
      const cleanPreview=(rawTxt||"").replace(/<[^>]*>/g," ").replace(/\s+/g," ").trim().slice(0,140);
      statusMsg.textContent=(d&&d.detail)?d.detail:`មានបញ្ហា Server (${res.status})៖ ${cleanPreview||"សូមព្យាយាមម្ដងទៀត"}`;
      isStartingVideoJob=false;
      return;
    }
    pollJobStatus(d.job_id);
  }catch(err){
    console.error("Start 2D error:",err);
    statusMsg.textContent=(err&&err.message)?`មានបញ្ហាបណ្ដោះអាសន្ន៖ ${err.message} (សូមពិនិត្យអ៊ីនធឺណិត ឬចុចម្ដងទៀត)`:"មានបញ្ហាបណ្ដោះអាសន្នក្នុងការតភ្ជាប់ សូមពិនិត្យអ៊ីនធឺណិត ឬសាកល្បងម្ដងទៀត។";
  }finally{
    isStartingVideoJob=false;
  }
}
async function pollJobStatus(jid){if(activePollTimer)clearInterval(activePollTimer);activePollTimer=setInterval(async()=>{try{const r=await fetch(`/api/status/${jid}`);const raw=await r.text();let st=null;try{st=JSON.parse(raw);}catch(_e){return;}if(!st)return;document.getElementById("statusMsg").textContent=st.message||st.status;document.getElementById("progressFill").style.width=`${st.progress||0}%`;if(st.status==="completed"){clearInterval(activePollTimer);const u=`/api/download/${jid}`;const pl=document.getElementById("videoPreview");pl.src=u;pl.load();const lk=document.getElementById("downloadLink");lk.href=u;lk.setAttribute("download",`Khmer2D_${jid}.mp4`);document.getElementById("downloadWrap").style.display="block";}else if(st.status==="failed"){clearInterval(activePollTimer);document.getElementById("statusMsg").textContent=st.message||"Failed";}}catch(e){}},2500);}
window.addEventListener("DOMContentLoaded",loadSavedKeys);
</script></body></html>"""


ADMIN_HTML = r"""<!DOCTYPE html>
<html lang="km">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Admin - គ្រប់គ្រងកូដភ្ញៀវ</title>
  <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Khmer:wght@400;600;700&display=swap" rel="stylesheet" />
  <style>
    * { box-sizing: border-box; font-family: 'Noto Sans Khmer', sans-serif; }
    body { margin: 0; padding: 18px 14px 40px; background: #120908; color: #fef3c7; display: flex; justify-content: center; min-height: 100vh; }
    .container { width: 100%; max-width: 720px; }
    h1 { margin: 0 0 6px; font-size: 22px; color: #facc15; text-align: center; }
    .sub { margin: 0 0 18px; font-size: 13px; color: #fed7aa; text-align: center; }
    .card { background: #1d1210; border: 1px solid rgba(245, 158, 11, 0.45); border-radius: 16px; padding: 16px; margin-bottom: 14px; }
    label { display: block; font-size: 13px; font-weight: 600; color: #fbbf24; margin-bottom: 6px; }
    input, select { width: 100%; background: #140d0b; color: #fffbeb; border: 1px solid rgba(245, 158, 11, 0.4); border-radius: 10px; padding: 10px 12px; font-size: 14px; outline: none; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
    .field { margin-top: 10px; }
    .btn { padding: 11px 14px; border: none; border-radius: 10px; font-weight: 700; font-size: 14px; cursor: pointer; }
    .btn-gold { width: 100%; margin-top: 14px; background: linear-gradient(135deg, #facc15, #d97706); color: #1c1008; }
    .btn-sm { padding: 6px 10px; font-size: 12px; border-radius: 8px; border: none; cursor: pointer; font-weight: 600; }
    .btn-copy { background: #2563eb; color: #fff; }
    .btn-ext { background: #16a34a; color: #fff; }
    .btn-lock { background: #d97706; color: #fff; }
    .btn-del { background: #dc2626; color: #fff; }
    .badge { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
    .bg-ok { background: #14532d; color: #86efac; }
    .bg-exp { background: #7f1d1d; color: #fca5a5; }
    .bg-off { background: #334155; color: #cbd5e1; }
    .lic-item { background: #140d0b; border: 1px solid rgba(245, 158, 11, 0.35); border-radius: 12px; padding: 12px; margin-top: 10px; }
    .lic-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
    .code-txt { font-size: 16px; font-weight: 700; color: #facc15; }
    .meta { font-size: 12px; color: #fed7aa; margin: 6px 0 10px; line-height: 1.6; }
    .actions { display: flex; gap: 6px; flex-wrap: wrap; }
    .stats { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 13px; color: #fef3c7; }
    .back-link { color: #fbbf24; text-decoration: none; font-size: 12.5px; font-weight: 600; }
    #panel { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <h1>🔐 Admin Panel - គ្រប់គ្រងកូដភ្ញៀវ</h1>
    <p class="sub">បង្កើតកូដមានថ្ងៃផុតកំណត់</p>
    <div id="loginBox" class="card">
      <label for="adminPass">ពាក្យសម្ងាត់ Admin</label>
      <input id="adminPass" type="password" placeholder="វាយពាក្យសម្ងាត់ Admin..." onkeydown="if(event.key==='Enter') loginAdmin()" />
      <button class="btn-gold btn" onclick="loginAdmin()">ចូលប្រព័ន្ធគ្រប់គ្រង</button>
    </div>
    <div id="panel">
      <div class="card"><div class="stats"><span>👥 ភ្ញៀវសរុប៖ <strong id="licCount" style="color: #4ade80;">0</strong> នាក់</span><a href="/" class="back-link">⬅️ ត្រឡប់ទៅផ្ទាំងបង្កើតវីដេអូ</a></div></div>
      <div class="card">
        <label>➕ បង្កើតកូដថ្មី</label>
        <div class="field"><input id="custName" type="text" placeholder="ឈ្មោះភ្ញៀវ" /></div>
        <div class="row">
          <div><label for="days">រយៈពេល</label><select id="days"><option value="3">៣ ថ្ងៃ</option><option value="7">៧ ថ្ងៃ</option><option value="30" selected>៣០ ថ្ងៃ</option><option value="90">៩០ ថ្ងៃ</option><option value="365">៣៦៥ ថ្ងៃ</option></select></div>
          <div><label for="maxPerDay">កំណត់/ថ្ងៃ</label><select id="maxPerDay"><option value="3">៣</option><option value="5" selected>៥</option><option value="10">១០</option><option value="20">២០</option><option value="0">VIP</option></select></div>
        </div>
        <div class="field"><input id="customCode" type="text" placeholder="កូដផ្ទាល់ខ្លួន (ទុកទទេ=អូតូ)" /></div>
        <button class="btn btn-gold" onclick="createLicense()">✨ បង្កើតកូដភ្ញៀវ</button>
      </div>
      <div class="card">
        <div style="display: flex; justify-content: space-between; align-items: center;"><label style="margin: 0;">📋 បញ្ជីកូដភ្ញៀវ</label><button class="btn-sm btn-copy" onclick="loadLicenses()">🔄 Refresh</button></div>
        <div id="licList"></div>
      </div>
    </div>
  </div>
  <script>
    let savedPass = '';
    async function apiPost(path, data) { const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }); const raw = await r.text(); let j = null; try { j = JSON.parse(raw); } catch (_e) {} if (!r.ok) throw new Error((j && j.detail) || `Server Error (${r.status})`); return j || {}; }
    async function loginAdmin() { const p = document.getElementById('adminPass').value.trim(); if (!p) return alert('វាយពាក្យសម្ងាត់!'); try { savedPass = p; await loadLicenses(); document.getElementById('loginBox').style.display = 'none'; document.getElementById('panel').style.display = 'block'; } catch (e) { alert(e.message); } }
    async function loadLicenses() { const d = await apiPost('/api/admin/list', { admin_password: savedPass }); document.getElementById('licCount').textContent = d.licenses.length; const el = document.getElementById('licList'); if (!d.licenses.length) { el.innerHTML = '<p style="font-size:13px;color:#fed7aa;">មិនទាន់មានកូដ។</p>'; return; } el.innerHTML = d.licenses.map(l => { const badge = !l.active ? '<span class="badge bg-off">ផ្អាក</span>' : (d.today > l.expires_at ? '<span class="badge bg-exp">ផុតកំណត់</span>' : '<span class="badge bg-ok">ដំណើរការ</span>'); const safeCode = String(l.code).replace(/'/g, "\\'"); return `<div class="lic-item"><div class="lic-top"><span class="code-txt">${l.code}</span>${badge}</div><div class="meta">👤 ${l.customer_name} | 📅 ${l.expires_at} | 🎬 ${l.used_today}/${l.max_per_day || 'VIP'}</div><div class="actions"><button class="btn-sm btn-copy" onclick="copyInvite('${safeCode}','${l.expires_at}')">📋 Copy</button><button class="btn-sm btn-ext" onclick="extendLic('${safeCode}',30)">+30d</button><button class="btn-sm btn-lock" onclick="toggleLic('${safeCode}')">${l.active ? '🔒' : '🔓'}</button><button class="btn-sm btn-del" onclick="deleteLic('${safeCode}')">🗑️</button></div></div>`; }).join(''); }
    async function createLicense() { const n = document.getElementById('custName').value.trim(); if (!n) return alert('បញ្ចូលឈ្មោះ!'); try { const d = await apiPost('/api/admin/create', { admin_password: savedPass, customer_name: n, days: +document.getElementById('days').value, max_per_day: +document.getElementById('maxPerDay').value, custom_code: document.getElementById('customCode').value.trim() || null }); document.getElementById('custName').value = ''; document.getElementById('customCode').value = ''; await loadLicenses(); copyInvite(d.license.code, d.license.expires_at); } catch (e) { alert(e.message); } }
    function copyInvite(code, exp) { const msg = `🎬 2D AI Video Studio\n🔗 ${window.location.origin}\n🔑 កូដ៖ ${code}\n📅 ផុតកំណត់៖ ${exp}`; navigator.clipboard.writeText(msg).then(() => alert('បាន Copy!')).catch(() => prompt('Copy:', msg)); }
    async function toggleLic(code) { await apiPost('/api/admin/toggle', { admin_password: savedPass, code }); await loadLicenses(); }
    async function extendLic(code, days) { await apiPost('/api/admin/extend', { admin_password: savedPass, code, days }); await loadLicenses(); }
    async function deleteLic(code) { if (!confirm('លុប ' + code + '?')) return; await apiPost('/api/admin/delete', { admin_password: savedPass, code }); await loadLicenses(); }
  </script>
</body>
</html>"""


def _verify_admin(password: str):
    cand = (password or "").strip().encode("utf-8")
    expected = ADMIN_PASSWORD.encode("utf-8")
    if not cand or not hmac.compare_digest(cand, expected):
        raise HTTPException(status_code=403, detail="ពាក្យសម្ងាត់ Admin មិនត្រឹមត្រូវទេ!")


from fastapi import Request
from fastapi.responses import JSONResponse

web_app = FastAPI()


@web_app.exception_handler(Exception)
async def global_json_exception_handler(request: Request, exc: Exception):
    print(f"[Unhandled Web Error] {type(exc).__name__}: {str(exc)[:240]}")
    return JSONResponse(status_code=500, content={"detail": "មានបញ្ហាបណ្ដោះអាសន្ននៅលើ Server សូមព្យាយាមម្ដងទៀត"})


@web_app.get("/", response_class=HTMLResponse)
def serve_mobile_app():
    return INDEX_HTML


@web_app.get("/banner.jpg")
def serve_banner():
    return FileResponse("/root/banner.jpg")


@web_app.get("/admin", response_class=HTMLResponse)
def serve_admin_panel():
    return ADMIN_HTML


@web_app.post("/api/admin/list")
def admin_list_licenses(req: AdminAuthRequest):
    _verify_admin(req.admin_password)
    today = get_kh_today()
    items = [{"code": c, "customer_name": l.get("customer_name", ""), "expires_at": l.get("expires_at", ""), "max_per_day": l.get("max_per_day", 5), "active": l.get("active", True), "used_today": int((l.get("daily_usage") or {}).get(today, 0)), "total_used": int(l.get("total_used", 0)), "created_at": l.get("created_at", "")} for c, l in licenses_db.items() if isinstance(l, dict)]
    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return {"today": today, "licenses": items}


@web_app.post("/api/admin/create")
def admin_create_license(req: CreateLicenseRequest):
    _verify_admin(req.admin_password)
    code = (req.custom_code or "").strip().upper() or ("KH-" + secrets.token_hex(3).upper())
    if code in licenses_db:
        raise HTTPException(status_code=400, detail=f"កូដ {code} មានរួចហើយ!")
    now_kh = datetime.now(KH_TZ)
    lic = {"code": code, "customer_name": req.customer_name.strip(), "expires_at": (now_kh + timedelta(days=max(1, req.days))).strftime("%Y-%m-%d"), "max_per_day": max(0, req.max_per_day), "active": True, "daily_usage": {}, "total_used": 0, "created_at": now_kh.isoformat()}
    licenses_db[code] = lic
    return {"license": lic}


@web_app.post("/api/admin/toggle")
def admin_toggle_license(req: LicenseActionRequest):
    _verify_admin(req.admin_password)
    code = req.code.strip().upper()
    if code not in licenses_db:
        raise HTTPException(status_code=404, detail="រកមិនឃើញកូដនេះទេ")
    lic = dict(licenses_db[code])
    lic["active"] = not lic.get("active", True)
    licenses_db[code] = lic
    return {"license": lic}


@web_app.post("/api/admin/extend")
def admin_extend_license(req: LicenseActionRequest):
    _verify_admin(req.admin_password)
    code = req.code.strip().upper()
    if code not in licenses_db:
        raise HTTPException(status_code=404, detail="រកមិនឃើញកូដនេះទេ")
    lic = dict(licenses_db[code])
    now_kh = datetime.now(KH_TZ)
    try:
        curr = datetime.strptime(lic["expires_at"], "%Y-%m-%d").replace(tzinfo=KH_TZ)
        base_dt = curr if curr > now_kh else now_kh
    except Exception:
        base_dt = now_kh
    lic["expires_at"] = (base_dt + timedelta(days=max(1, req.days))).strftime("%Y-%m-%d")
    lic["active"] = True
    licenses_db[code] = lic
    return {"license": lic}


@web_app.post("/api/admin/delete")
def admin_delete_license(req: LicenseActionRequest):
    _verify_admin(req.admin_password)
    code = req.code.strip().upper()
    licenses_db.pop(code, None)
    return {"deleted": code}


@web_app.post("/api/upload-audio")
async def upload_mv_audio(request: Request):
    max_bytes = 25 * 1024 * 1024
    allowed_exts = (".mp3", ".wav", ".m4a", ".ogg", ".aac", ".flac")
    cl_hdr = (request.headers.get("content-length") or "").strip()
    if cl_hdr.isdigit() and int(cl_hdr) > int(max_bytes * 1.4):
        raise HTTPException(status_code=413, detail="ឯកសារសំឡេងធំពេក (អតិបរមា 25MB)")

    ctype = (request.headers.get("content-type") or "").lower()
    orig_name = "song.mp3"
    raw = b""

    if "application/json" in ctype:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="ទិន្នន័យ JSON មិនត្រឹមត្រូវ")
        orig_name = str(body.get("filename") or "song.mp3").strip()
        b64_val = str(body.get("audio_base64") or "").strip()
        if not b64_val:
            raise HTTPException(status_code=400, detail="មិនមានទិន្នន័យសំឡេង audio_base64 ទេ")
        if "," in b64_val:
            b64_val = b64_val.split(",", 1)[1]
        try:
            raw = base64.b64decode(b64_val)
        except Exception:
            raise HTTPException(status_code=400, detail="Base64 សំឡេងមិនត្រឹមត្រូវ")
    elif "multipart/form-data" in ctype:
        try:
            form = await request.form()
        except Exception:
            raise HTTPException(status_code=400, detail="Server មិនទាន់មាន python-multipart សម្រាប់ FormData — សូម Upload ជា Raw Binary ឬ JSON")
        up = form.get("file")
        if up is None or not hasattr(up, "read"):
            raise HTTPException(status_code=400, detail="រកមិនឃើញឯកសារសំឡេង 'file' ទេ")
        orig_name = str(getattr(up, "filename", None) or "song.mp3").strip()
        raw = await up.read()
    else:
        raw_hdr = (request.headers.get("x-filename") or "").strip()
        orig_name = urllib.parse.unquote(raw_hdr) if raw_hdr else "song.mp3"
        raw = await request.body()

    orig_name = Path(orig_name.replace("\\", "/")).name or "song.mp3"
    ext = Path(orig_name).suffix.lower()
    if not ext:
        ext_by_mime = {"audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/ogg": ".ogg", "audio/aac": ".aac", "audio/flac": ".flac"}
        mime_base = ctype.split(";", 1)[0].strip()
        ext = ext_by_mime.get(mime_base, "")
    if ext not in allowed_exts:
        raise HTTPException(status_code=400, detail="សូមជ្រើសឯកសារសំឡេង .mp3, .wav, .m4a, .ogg, .aac ឬ .flac")
    if not raw or len(raw) < 2000:
        raise HTTPException(status_code=400, detail="ឯកសារសំឡេងទទេ ឬតូចពេក")
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail="ឯកសារសំឡេងធំពេក (អតិបរមា 25MB)")

    audio_id = f"mv_audio_{secrets.token_hex(6)}{ext}"
    out_p = f"/outputs/{audio_id}"
    Path(out_p).write_bytes(raw)
# [RAILWAY_REMOVED]     video_volume.commit()
    return {"audio_id": audio_id, "filename": orig_name, "size": len(raw)}


@web_app.post("/api/generate")
def start_generation(req: VideoRequest):
    # V3_START_GENERATION_START
    try:
        for _k in ("sc", "m", "req", "payload", "job", "scene"):
            if _k in locals():
                _doc_lock_obj_v3(locals()[_k])
    except Exception:
        pass
    # V3_START_GENERATION_END
    entered_code = (req.access_code or "").strip()
    code_upper = entered_code.upper()
    if code_upper and code_upper in licenses_db:
        lic = dict(licenses_db[code_upper])
        if not lic.get("active", True):
            raise HTTPException(status_code=403, detail="កូដនេះត្រូវបានផ្អាក!")
        today = get_kh_today()
        if today > lic.get("expires_at", "2000-01-01"):
            raise HTTPException(status_code=403, detail=f"កូដផុតកំណត់ហើយ ({lic.get('expires_at')})!")
        used_today = int((lic.get("daily_usage") or {}).get(today, 0))
        max_per_day = int(lic.get("max_per_day", 5))
        if max_per_day > 0 and used_today >= max_per_day:
            raise HTTPException(status_code=429, detail=f"អស់កូតាថ្ងៃនេះហើយ ({used_today}/{max_per_day})!")
        du = dict(lic.get("daily_usage") or {})
        du[today] = used_today + 1
        lic["daily_usage"] = du
        lic["total_used"] = int(lic.get("total_used", 0)) + 1
        licenses_db[code_upper] = lic

    # Strict BYOK: require user-provided API keys (no server env fallback)
    effective_gemini = (req.gemini_api_key or "").strip()
    effective_claude = (req.claude_api_key or "").strip()
    effective_fal = (req.fal_api_key or "").strip()
    if not effective_gemini and not effective_claude:
        raise HTTPException(
            status_code=400,
            detail="សូមដាក់ Gemini API Key ឬ Claude API Key ផ្ទាល់ខ្លួនរបស់បងមុនពេលបង្កើតវីដេអូ (BYOK)!",
        )

    payload = req.model_dump()
    payload["gemini_api_key"] = effective_gemini
    payload["claude_api_key"] = effective_claude
    payload["fal_api_key"] = effective_fal
    job_id = str(uuid.uuid4())[:8]
    jobs_db[job_id] = {"status": "queued", "progress": 0, "message": "កំពុងដាក់ចូលជួរ..."}
    threading.Thread(target=process_video_job, args=(job_id, payload), daemon=True).start()
    return {"job_id": job_id}


_JOB_ID_RE = re.compile(r"^[a-f0-9]{8}$")


@web_app.get("/api/status/{job_id}")
def check_status(job_id: str):
    if not _JOB_ID_RE.match((job_id or "").strip()):
        raise HTTPException(status_code=400, detail="លេខសម្គាល់ការងារមិនត្រឹមត្រូវទេ")
    if job_id not in jobs_db:
        raise HTTPException(status_code=404, detail="រកមិនឃើញការងារនេះទេ")
    return jobs_db[job_id]


@web_app.get("/api/download/{job_id}")
def download_video(job_id: str):
    if not _JOB_ID_RE.match((job_id or "").strip()):
        raise HTTPException(status_code=400, detail="លេខសម្គាល់ការងារមិនត្រឹមត្រូវទេ")
# [RAILWAY_REMOVED]     video_volume.reload()
    file_path = f"/outputs/{job_id}.mp4"
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="រកមិនឃើញវីដេអូទេ")
    return FileResponse(file_path, media_type="video/mp4", filename=f"Khmer2D_{job_id}.mp4")


# [RAILWAY_REMOVED] @app.function(image=image, volumes={"/outputs": video_volume})
def fastapi_app():
    return web_app

# === DOC_ENGINE_ERA_SCALE_PATCH_START ===
import math as _doc_math
import re as _doc_re

def doc_era_lock_config(topic: str, style_hint: str = "") -> dict:
    t = (topic or "").lower()
    s = (style_hint or "").lower()
    if any(k in t for k in ["បូកគោ", "bokor", "កំពត", "kampot", "សំណង់បុរាណ", "colonial", "heritage", "archive"]):
        return {
            "era_key": "kampot_bokor_heritage",
            "palette": "warm stone, misty highland slate, muted sepia, archival documentary",
            "positive_guard": "authentic Cambodian highland heritage architecture, misty Bokor mountain stone ruins, archival documentary photography, natural overcast lighting, coherent single era",
            "negative_guard": "space, sci-fi, astronaut, neon, cyberpunk, 3d render, cartoon, modern anime, unrelated angkor temple, gothic cathedral, watermark, blurry text",
            "force_disable_character_group": True,
        }
    if any(k in t for k in ["អង្គរ", "angkor", "ខ្មែរ", "khmer", "ប្រាសាទ", "temple"]):
        return {
            "era_key": "khmer_classical",
            "palette": "laterite sandstone, moss green, warm dusk gold, documentary",
            "positive_guard": "authentic classical Khmer stone architecture, historical documentary framing, consistent lighting",
            "negative_guard": "space, sci-fi, neon, modern city, cartoon, anime, watermark",
            "force_disable_character_group": True,
        }
    return {
        "era_key": "documentary_locked",
        "palette": "neutral archival slate, warm stone, documentary film",
        "positive_guard": f"historical documentary realism, consistent lighting, {style_hint}".strip(", "),
        "negative_guard": "space, sci-fi, neon, cyberpunk, cartoon, anime, watermark, random collage",
        "force_disable_character_group": "space" in s or "adventure" in s,
    }

def doc_safe_scale_factor(width: int, height: int, base_min_dim: float = 720.0) -> float:
    w = max(1, int(width or 1080))
    h = max(1, int(height or 1920))
    sf = min(w, h) / float(base_min_dim)
    return max(0.85, min(2.2, sf))

def doc_apply_prompt_lock(prompt: str, negative_prompt: str, topic: str, style_hint: str = ""):
    cfg = doc_era_lock_config(topic, style_hint)
    p = (prompt or "").strip()
    n = (negative_prompt or "").strip()
    if cfg["positive_guard"] not in p:
        p = f"{p}, {cfg['positive_guard']}".strip(", ")
    neg_parts = [x.strip() for x in _doc_re.split(r"[,;]+", n) if x.strip()]
    existing = {x.lower() for x in neg_parts}
    for bad in [x.strip() for x in cfg["negative_guard"].split(",") if x.strip()]:
        if bad.lower() not in existing:
            neg_parts.append(bad)
            existing.add(bad.lower())
    return p, ", ".join(neg_parts), cfg

def doc_patch_pill_css(css_text: str, width: int = 1080, height: int = 1920) -> str:
    if not css_text:
        return css_text
    sf = doc_safe_scale_factor(width, height)
    pill_fs = max(24, int(round(28 * sf)))
    title_fs = max(28, int(round(34 * sf)))
    pad_y = max(10, int(round(12 * sf)))
    pad_x = max(22, int(round(28 * sf)))
    out = css_text
    out = _doc_re.sub(
        r"(\.ps-pill\s*\{[^}]*?font-size\s*:\s*)[^;}]+",
        rf"\g<1>{pill_fs}px",
        out,
        flags=_doc_re.DOTALL,
    )
    out = _doc_re.sub(
        r"(\.pp-top-pill\s*\{[^}]*?font-size\s*:\s*)[^;}]+",
        rf"\g<1>{title_fs}px",
        out,
        flags=_doc_re.DOTALL,
    )
    out = _doc_re.sub(
        r"((?:\.ps-pill|\.pp-top-pill)\s*\{[^}]*?padding\s*:\s*)[^;}]+",
        rf"\g<1>{pad_y}px {pad_x}px",
        out,
        flags=_doc_re.DOTALL,
    )
    return out
# === DOC_ENGINE_ERA_SCALE_PATCH_END ===


# === DOC_ENGINE_V2_START ===
import re as _re_v2

def doc_resolve_era_v2(text: str, mode_hint: str = "") -> dict:
    src = f"{text or ''} {mode_hint or ''}".lower()
    if any(k in src for k in ["bokor", "បូកគោ", "kampot", "កំពត", "colonial", "អាណានិគម", "hill station"]):
        return {
            "era_id": "kampot_bokor_archive",
            "group_override": "Documentary Heritage",
            "style_override": "Archival Documentary",
            "anchor": "1920s-1940s Bokor highland stone architecture, misty mountain ridge, weathered laterite and concrete, overcast documentary film grain, consistent camera era",
            "palette": "muted slate grey, damp stone, warm sepia highlights, archival film",
            "negative": "space, astronaut, sci-fi, neon, cyberpunk, 3d cartoon, anime, modern supercar, unrelated gothic cathedral, random collage, watermark",
        }
    if any(k in src for k in ["angkor", "អង្គរ", "khmer", "ខ្មែរ", "temple", "ប្រាសាទ", "chenla", "funan"]):
        return {
            "era_id": "khmer_classical_archive",
            "group_override": "Historical Khmer",
            "style_override": "Historical Documentary",
            "anchor": "classical Khmer sandstone sanctuary, carved lintels and galleries, equatorial jungle canopy, museum documentary lighting, single coherent era",
            "palette": "weathered sandstone, moss olive, warm dusk bronze, archival documentary",
            "negative": "space, astronaut, sci-fi, neon, modern skyline, cartoon, anime, western church, watermark",
        }
    return {
        "era_id": "historical_documentary_v2",
        "group_override": "Documentary Heritage",
        "style_override": "Historical Documentary",
        "anchor": "authentic historical documentary frame, period-accurate architecture and attire, natural overcast lighting, coherent 7-scene continuity",
        "palette": "archival slate, warm stone, muted gold, documentary cinema",
        "negative": "space, astronaut, sci-fi, neon, cyberpunk, cartoon, anime, watermark, random collage",
    }

def doc_lock_payload_v2(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return payload
    topic_val = " ".join(
        str(payload.get(k) or "")
        for k in ("topic", "title", "chapter_title", "prompt", "lyrics", "script", "mode", "preset")
    )
    style_val = str(payload.get("art_style") or payload.get("style") or "")
    is_doc = any(w in (topic_val + " " + style_val).lower() for w in [
        "history", "documentary", "ប្រវត្តិ", "បុរាណ", "bokor", "បូកគោ", "angkor", "អង្គរ", "kampot", "កំពត"
    ])
    if not is_doc:
        return payload
    era = doc_resolve_era_v2(topic_val, style_val)
    grp = str(payload.get("character_group") or payload.get("char_group") or "").lower()
    if (not grp) or any(bad in grp for bad in ["space", "adventure", "អវកាស", "sci-fi"]):
        for gk in ("character_group", "char_group", "group_name"):
            if gk in payload:
                payload[gk] = era["group_override"]
    art = str(payload.get("art_style") or payload.get("style") or "").lower()
    if (not art) or any(bad in art for bad in ["modern 2d", "anime", "cyberpunk", "neon"]):
        for sk in ("art_style", "style"):
            if sk in payload:
                payload[sk] = era["style_override"]
    for pk in ("prompt", "scene_prompt", "visual_prompt", "image_prompt"):
        if isinstance(payload.get(pk), str):
            p = payload[pk]
            if era["anchor"] not in p:
                payload[pk] = f"{p} | {era['anchor']} | Palette: {era['palette']}".strip(" |")
    for nk in ("negative_prompt", "neg_prompt"):
        cur = str(payload.get(nk) or "")
        parts = [x.strip() for x in _re_v2.split(r"[,;]+", cur) if x.strip()]
        seen = {x.lower() for x in parts}
        for item in era["negative"].split(","):
            t = item.strip()
            if t and t.lower() not in seen:
                parts.append(t)
                seen.add(t.lower())
        payload[nk] = ", ".join(parts)
    return payload

def doc_scale_css_v2(css_text: str, width: int = 1080, height: int = 1920) -> str:
    if not isinstance(css_text, str) or not css_text:
        return css_text
    base = min(max(1, int(width or 1080)), max(1, int(height or 1920)))
    sf = max(0.9, min(2.2, base / 720.0))
    pill_fs = max(26, int(round(30 * sf)))
    title_fs = max(30, int(round(36 * sf)))
    pad_y = max(10, int(round(12 * sf)))
    pad_x = max(22, int(round(28 * sf)))
    out = _re_v2.sub(r"(\.ps-pill\s*\{[^}]*?font-size\s*:\s*)[^;}]+", rf"\g<1>{pill_fs}px", css_text, flags=_re_v2.DOTALL)
    out = _re_v2.sub(r"(\.pp-top-pill\s*\{[^}]*?font-size\s*:\s*)[^;}]+", rf"\g<1>{title_fs}px", out, flags=_re_v2.DOTALL)
    out = _re_v2.sub(r"((?:\.ps-pill|\.pp-top-pill)\s*\{[^}]*?padding\s*:\s*)[^;}]+", rf"\g<1>{pad_y}px {pad_x}px", out, flags=_re_v2.DOTALL)
    return out
# === DOC_ENGINE_V2_END ===


# === DOC_ENGINE_V3_START ===
import re as _re_v3

def _doc_era_v3(text: str) -> dict:
    s = (text or "").lower()
    if any(k in s for k in ["bokor", "បូកគោ", "kampot", "កំពត", "colonial", "អាណានិគម", "hill station"]):
        return {
            "anchor": "1920s-1940s Bokor highland stone architecture, misty mountain ridge, weathered stone ruins, overcast archival documentary photography, coherent single era",
            "neg": "space, astronaut, sci-fi, neon, cyberpunk, 3d cartoon, anime, modern supercar, unrelated gothic cathedral, random collage, watermark",
        }
    if any(k in s for k in ["angkor", "អង្គរ", "khmer", "ខ្មែរ", "temple", "ប្រាសាទ", "chenla", "funan"]):
        return {
            "anchor": "classical Khmer sandstone sanctuary, carved lintels and galleries, equatorial jungle canopy, archival documentary lighting, coherent single era",
            "neg": "space, astronaut, sci-fi, neon, modern skyline, cartoon, anime, western church, watermark",
        }
    return {
        "anchor": "authentic historical documentary frame, period-accurate architecture and attire, natural overcast lighting, coherent multi-scene continuity",
        "neg": "space, astronaut, sci-fi, neon, cyberpunk, cartoon, anime, watermark, random collage",
    }

def _doc_lock_obj_v3(obj, topic_hint: str = ""):
    if obj is None:
        return obj
    era = _doc_era_v3(topic_hint)
    if isinstance(obj, dict):
        t = " ".join(str(obj.get(k) or "") for k in ("topic", "title", "chapter_title", "prompt", "scene_prompt", "visual_prompt", "image_prompt", "mode", "art_style", "style", "character_group"))
        era = _doc_era_v3(topic_hint + " " + t)
        if any(w in (topic_hint + " " + t).lower() for w in ["history", "documentary", "ប្រវត្តិ", "បុរាណ", "bokor", "បូកគោ", "angkor", "អង្គរ", "kampot", "កំពត"]):
            for gk in ("character_group", "char_group", "group_name"):
                if str(obj.get(gk) or "").lower() in ("", "space & adventure", "ក្រុមអវកាស", "space", "sci-fi"):
                    obj[gk] = "Documentary Heritage"
            for sk in ("art_style", "style"):
                if str(obj.get(sk) or "").lower() in ("", "modern 2d", "anime", "neon", "cyberpunk"):
                    obj[sk] = "Historical Documentary"
            for pk in ("prompt", "scene_prompt", "visual_prompt", "image_prompt"):
                if isinstance(obj.get(pk), str) and era["anchor"] not in obj[pk]:
                    obj[pk] = f"{obj[pk]} | {era['anchor']}".strip(" |")
            for nk in ("negative_prompt", "neg_prompt"):
                cur = str(obj.get(nk) or "")
                parts = [x.strip() for x in _re_v3.split(r"[,;]+", cur) if x.strip()]
                seen = {x.lower() for x in parts}
                for item in era["neg"].split(","):
                    it = item.strip()
                    if it and it.lower() not in seen:
                        parts.append(it)
                        seen.add(it.lower())
                obj[nk] = ", ".join(parts)
        return obj
    for attr in ("topic", "title", "prompt", "scene_prompt", "visual_prompt", "negative_prompt", "art_style", "style", "character_group"):
        if hasattr(obj, attr):
            pass
    try:
        d = vars(obj)
        _doc_lock_obj_v3(d, topic_hint)
    except Exception:
        pass
    return obj

def _doc_scale_html_v3(html_str: str, w: int = 1080, h: int = 1920) -> str:
    if not isinstance(html_str, str) or not html_str:
        return html_str
    sf = max(1.0, min(2.2, min(max(1, int(w or 1080)), max(1, int(h or 1920))) / 720.0))
    pill_fs = int(round(32 * sf))
    title_fs = int(round(38 * sf))
    out = _re_v3.sub(r"(\.ps-pill\s*\{[^}]*?font-size\s*:\s*)[^;}]+", rf"\g<1>{pill_fs}px", html_str, flags=_re_v3.DOTALL)
    out = _re_v3.sub(r"(\.pp-top-pill\s*\{[^}]*?font-size\s*:\s*)[^;}]+", rf"\g<1>{title_fs}px", out, flags=_re_v3.DOTALL)
    return out
# === DOC_ENGINE_V3_END ===


# === DOC_ENGINE_V4_START ===
import re as _re_v4

def _doc_clean_tag_v4(val, max_len: int = 48) -> str:
    if not isinstance(val, str):
        return val
    s = _re_v4.sub(r"\s+", " ", val).strip(" |·-—")
    if len(s) > max_len:
        s = s[:max_len].rsplit(" ", 1)[0].strip() or s[:max_len]
    return s

def _doc_patch_overlay_dict_v4(d: dict) -> dict:
    if not isinstance(d, dict):
        return d
    limits = {
        "doc_header_tag": 36,
        "doc_kicker": 40,
        "doc_main_title": 64,
        "doc_sub_title": 64,
        "chapter_title": 56,
        "location_label": 44,
        "outro_kicker": 40,
        "outro_sub_title": 64,
    }
    for k, lim in limits.items():
        if isinstance(d.get(k), str):
            d[k] = _doc_clean_tag_v4(d[k], lim)
    for sk in ("font_size", "pill_font_size", "badge_font_size", "title_font_size"):
        if isinstance(d.get(sk), (int, float)) and d[sk] < 24:
            d[sk] = 36
    if isinstance(d.get("subtitle_font_size"), (int, float)) and d["subtitle_font_size"] < 28:
        d["subtitle_font_size"] = 44
    return d

def _doc_patch_ass_text_v4(text: str, play_res_x: int = 1080, play_res_y: int = 1920) -> str:
    if not isinstance(text, str) or "[Script Info]" not in text:
        return text
    base = min(max(1, int(play_res_x or 1080)), max(1, int(play_res_y or 1920)))
    fs = max(42, int(round(base * 0.046)))
    margin_v = max(70, int(round(max(1, int(play_res_y or 1920)) * 0.08)))
    lines = []
    for ln in text.splitlines():
        if ln.startswith("Style:"):
            parts = ln.split(",")
            if len(parts) >= 22:
                try:
                    cur_fs = float(parts[2])
                    if cur_fs < fs:
                        parts[2] = str(fs)
                except Exception:
                    parts[2] = str(fs)
                parts[21] = str(margin_v)
                ln = ",".join(parts)
        lines.append(ln)
    return "\n".join(lines)
# === DOC_ENGINE_V4_END ===


def _detect_historical_era(topic: str, wiki_query: str = "", narration: str = "") -> dict:
    return _detect_historical_era_safe(topic, wiki_query, narration)