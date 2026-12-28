"""Claude picks the clip of the day (owner 2026-12-23, first used on channel_7 / linnie3831).

Slot 1 "latest"  = the clip of the last `latest_days` days that is most likely to go viral (not simply the newest).
Slot 2 "popular" = the strongest clip of the creator's whole TikTok. A clip that is already on YouTube may go up again,
                   but only when its LAST upload is at least `repost_min_days` (15) days old.
Never an advert or a promotion, in either slot. No Claude = no upload (owner rule 2026-12-19).

How: TikTok list + every upload of the YouTube channel -> a view forecast fitted on this channel's own past uploads ->
the best few clips are downloaded, their speech is written out, and Claude sees them all in ONE call, marks promotions
and ranks the rest -> the winner gets a second, closer look for promotion -> upload.

Why reposts rank low: measured 23 Dec 2026 on our channels, 61 reposts got about a fifth of the views of a new upload
(none reached 100K; here a 13.5M Short came back with 785) and about 3% of the views its first upload had. So a repost is
expected to get the smaller of repost_factor x forecast and repost_share x its best YouTube views; the share is learned
from this channel's own reposts once there are five.
"""
import base64
import json
import logging
import math
import os
import re
import sqlite3
import tempfile
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import db

logger = logging.getLogger(__name__)

PICK_MODEL = "claude-opus-5-5"        # chooses between clips
CHECK_MODEL = "claude-sonnet-5-5"     # second look at the winner
# log10(views) = w0 + w1*log10(TikTok views) + w2*log10(seconds) + w3*log10(shares per 1000 views) + w4*(reply/stitch)
# fitted 23 Dec 2026 on 166 uploads (cross-validated rank correlation 0.73); refitted on every run from live numbers
DEFAULT_W = [2.453, 0.436, -0.566, 0.176, 0.212]
PULL = 15.0           # strength of the pull towards DEFAULT_W, in uploads
REPLY = re.compile(r"\s*(replying to|#stitch|#onthisday)", re.I)
MIN_SCORE = 35
# Ranking = 0.8 x log10(forecast) + 0.01 x Claude's score: 10 points count as much as a third more forecast views.
# Weights from a backtest (24 Dec 2026) on 40 past uploads with known views: rank correlation 0.73 together, 0.70 each
# alone; the clip chosen from each group of 8 had 41K views in the median, a random one 21K.
W_FORECAST, W_SCORE = 0.8, 0.01
BLOCKED = 6           # this many failed downloads in a row = TikTok blocks the machine, not a bad clip
PAUSE = 1.0           # seconds between downloads


# ── small helpers ─────────────────────────────────────────────────────────────
def _norm(s: Optional[str]) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s)).strip()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _con() -> sqlite3.Connection:
    con = sqlite3.connect(str(db._get_db_path()))
    con.execute("""CREATE TABLE IF NOT EXISTS smart_verdicts (
        channel_id TEXT, tiktok_video_id TEXT, is_promo INTEGER, ok INTEGER, score INTEGER, why TEXT, slot INTEGER,
        judged_at TEXT, PRIMARY KEY (channel_id, tiktok_video_id))""")
    con.execute("""CREATE TABLE IF NOT EXISTS reposts (
        id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id TEXT NOT NULL, source_yt_id TEXT NOT NULL, repost_yt_id TEXT,
        cycle INTEGER NOT NULL, views_at_pick INTEGER, run_date TEXT NOT NULL, slot INTEGER, reposted_at TEXT)""")
    from . import catalog
    catalog.ensure(con)
    return con


def _yt(path: str, **params) -> dict:
    params["key"] = os.environ["YT_API_KEY"]
    url = f"https://www.googleapis.com/youtube/v3/{path}?" + urllib.parse.urlencode(params)
    err = None
    for i in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as r:
                return json.load(r)
        except Exception as exc:  # noqa: BLE001
            err = exc
            time.sleep(2 + 3 * i)
    raise RuntimeError(f"YouTube API {path}: {type(err).__name__}")     # never log the url: it holds the key


def channel_uploads(uc: str) -> List[dict]:
    """Every upload of the channel: id, publish time, views, title, description, seconds."""
    ids, token = [], None
    while True:
        p = {"part": "contentDetails", "playlistId": "UU" + uc[2:], "maxResults": 50}
        if token:
            p["pageToken"] = token
        r = _yt("playlistItems", **p)
        ids += [i["contentDetails"]["videoId"] for i in r.get("items", [])]
        token = r.get("nextPageToken")
        if not token:
            break
    out = []
    for i in range(0, len(ids), 50):
        for v in _yt("videos", part="snippet,statistics,contentDetails", id=",".join(ids[i:i + 50])).get("items", []):
            m = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", v["contentDetails"].get("duration", ""))
            secs = sum(int(x or 0) * k for x, k in zip(m.groups(), (3600, 60, 1))) if m else 0
            out.append({"id": v["id"], "at": datetime.fromisoformat(v["snippet"]["publishedAt"].replace("Z", "+00:00")),
                        "views": int(v["statistics"].get("viewCount", 0)), "title": v["snippet"].get("title", ""),
                        "description": v["snippet"].get("description", ""), "seconds": secs})
    return out


# ── which clip was on YouTube, and when ───────────────────────────────────────
def history(con: sqlite3.Connection, channel_id: str, ups: List[dict], clips: List[dict]) -> Dict[str, List[dict]]:
    """TikTok id -> every upload of that clip on the channel (this automation, reposts, and uploads made by hand)."""
    of: Dict[str, str] = {}
    lost = []
    for y, t, at in con.execute("SELECT youtube_video_id, tiktok_video_id, posted_at FROM posted_videos "
                                "WHERE channel_id=? AND status='uploaded'", (channel_id,)):
        if str(t).startswith("repost:"):
            continue
        if y:
            of[y] = t
        lost.append((y, t, at))
    for y, t in con.execute("SELECT youtube_video_id, tiktok_video_id FROM video_catalog WHERE channel_id=?", (channel_id,)):
        if t and not str(t).startswith("repost:"):
            of.setdefault(y, t)
    for new, src in con.execute("SELECT repost_yt_id, source_yt_id FROM reposts WHERE channel_id=? AND repost_yt_id "
                                "IS NOT NULL ORDER BY id", (channel_id,)):
        if new not in of and src in of:
            of[new] = of[src]
    hist: Dict[str, List[dict]] = {}
    by_hand = []
    for u in ups:
        if u["id"] in of:
            hist.setdefault(of[u["id"]], []).append(u)
        else:
            by_hand.append(u)
    # uploads this automation does not know (made by hand): the title / description is the TikTok caption
    caps = [(_norm(c.get("description") or c.get("title")), c["id"]) for c in clips]
    for u in by_hand:
        for key in dict.fromkeys((_norm(u["description"]), _norm(u["title"]))):
            if len(key) < 5:
                continue
            hits = [i for n, i in caps if n == key or (min(len(key), len(n)) >= 14 and (n.startswith(key) or key.startswith(n)))]
            if hits:
                for i in hits:
                    hist.setdefault(i, []).append(u)
                break
    # uploaded according to our records but not on the channel any more (deleted, or only "already on YouTube")
    live = {u["id"] for u in ups}
    for y, t, at in lost:
        if y not in live and t not in hist and at:
            when = datetime.fromisoformat(at).replace(tzinfo=timezone.utc)
            hist.setdefault(t, []).append({"id": y, "at": when, "views": 0, "title": "", "description": "", "seconds": 0})
    return hist


# ── view forecast, learned from this channel ──────────────────────────────────
def _age(c: dict) -> float:
    return (_now().timestamp() - (c.get("timestamp") or 0)) / 86400


def features(c: dict) -> List[float]:
    a = _age(c)
    grow = 3.0 if a < 1 else 2.0 if a < 2 else 1.4 if a < 4 else 1.0          # a fresh clip is still collecting views
    v = max(1.0, float(c.get("view_count") or 1))
    return [1.0, math.log10(v * grow), math.log10(max(3.0, float(c.get("duration") or 10))),
            math.log10(((c.get("repost_count") or 0) + 1) / v * 1000 + 0.1), 1.0 if REPLY.match(c.get("title") or "") else 0.0]


def _solve(a: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                m[r] = [x - f * y for x, y in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit(clips: List[dict], hist: Dict[str, List[dict]]) -> List[float]:
    """Regression on the first upload of every clip that is at least 4 days old, pulled towards the known-good weights:
    TikTok's list is not the same length every time, and the forecast must not jump with it."""
    X, y = [], []
    for c in clips:
        first = min(hist.get(c["id"], []), key=lambda u: u["at"], default=None)
        if first and first["seconds"] and (_now() - first["at"]).days >= 4:
            X.append(features(c))
            y.append(math.log10(max(first["views"], 100)))
    if len(y) < 60:
        return DEFAULT_W
    k = len(X[0])
    pull = [0.01] + [PULL] * (k - 1)                            # the general level (w0) is learned freely
    a = [[sum(r[i] * r[j] for r in X) + (pull[i] if i == j else 0) for j in range(k)] for i in range(k)]
    logger.info("forecast fitted on %d uploads", len(y))
    return _solve(a, [sum(r[i] * v for r, v in zip(X, y)) + pull[i] * DEFAULT_W[i] for i in range(k)])


def forecast(w: List[float], c: dict) -> float:
    return 10 ** sum(a * b for a, b in zip(w, features(c)))


# ── candidates ────────────────────────────────────────────────────────────────
def promo_caption(channel: dict, c: dict) -> Optional[str]:
    """A brand / booking / discount word in the caption (channels.yaml promo_words): never offered to Claude."""
    text = f"{c.get('title') or ''} {c.get('description') or ''}".lower()
    for word in channel.get("promo_words") or []:
        w = str(word).lower()                                   # whole words only: "sale" is not "salesman"
        if re.search((r"(?<![a-z0-9])" if w[0].isalnum() else "") + re.escape(w) + (r"(?![a-z0-9])" if w[-1].isalnum() else ""), text):
            return str(word)
    return None


def repost_share(channel: dict, hist: Dict[str, List[dict]]) -> float:
    """Views of a repost as a share of the best earlier upload of the same clip (median of our own, else the setting)."""
    got = []
    for ups in hist.values():
        ups = sorted(ups, key=lambda u: u["at"])
        for i, u in enumerate(ups[1:], 1):
            best = max(x["views"] for x in ups[:i])
            if best >= 5000 and u["seconds"] and (_now() - u["at"]).days >= 4:
                got.append(u["views"] / best)
    if len(got) < 5:
        return float(channel.get("repost_share", 0.03))
    return min(0.5, max(0.002, sorted(got)[len(got) // 2]))


def candidates(channel: dict, slot: int, clips: List[dict], hist: Dict[str, List[dict]], w: List[float],
               verdicts: Dict[str, tuple], states: Dict[str, str]) -> List[dict]:
    latest = float(channel.get("latest_days", 30))
    gap = float(channel.get("repost_min_days", 15)) * 86400
    factor, share = float(channel.get("repost_factor", 0.2)), repost_share(channel, hist)
    longest = float(channel.get("smart_max_seconds", 60))
    fresh, popular = [], []
    for c in clips:
        i, secs = c["id"], float(c.get("duration") or 0)
        if not 3 <= secs <= longest or states.get(i) in ("failed_permanent", "skipped") or promo_caption(channel, c):
            continue
        v = verdicts.get(i)                                     # (is_promo, ok, score, judged_at)
        if v:
            days = (_now() - datetime.fromisoformat(v[3]).replace(tzinfo=timezone.utc)).days
            if v[0] or (not v[1] and days < 90) or ((v[2] or 0) < MIN_SCORE and days < 30):
                continue
        ups = hist.get(i) or []
        if ups and (_now() - max(u["at"] for u in ups)).total_seconds() < gap:
            continue
        expected = forecast(w, c)
        if ups:
            expected = max(1.0, min(expected * factor, max(u["views"] for u in ups) * share))
        item = dict(c, uploads=ups, expected=expected)
        (fresh if not ups and _age(c) <= latest else popular).append(item)
    best = lambda L: sorted(L, key=lambda c: -c["expected"])  # noqa: E731
    fresh, popular = best(fresh), best(popular)
    if slot == 1:
        if len(fresh) < 3:                                       # few new clips: the newest unposted older ones may join
            fresh = best(fresh + [c for c in popular if not c["uploads"] and _age(c) <= latest * 2])
        return fresh + [c for c in popular if c not in fresh]    # nothing good among the new ones -> the popular list
    return popular + fresh


# ── what Claude sees ──────────────────────────────────────────────────────────
def _speech(files: Dict[str, Path]) -> Dict[str, str]:
    """What is said in each clip (faster-whisper, small.en). Missing tool = no text, never an error."""
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel("small.en", device="cpu", compute_type="int8")
    except Exception as exc:  # noqa: BLE001
        logger.warning("speech to text not available: %s", str(exc)[:150])
        return {}
    out = {}
    for i, f in files.items():
        try:
            segs, _ = model.transcribe(str(f), vad_filter=True, beam_size=1)
            out[i] = " ".join(s.text.strip() for s in segs)[:900]
        except Exception as exc:  # noqa: BLE001
            logger.warning("speech to text failed for %s: %s", i, str(exc)[:100])
    return out


def _pictures(path: Path, n: int, width: int) -> List[dict]:
    from .ai_metadata import _frames
    blocks = []
    with tempfile.TemporaryDirectory(prefix="pick_") as tmp:
        for f in _frames(path, Path(tmp), n, width):
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                       "data": base64.b64encode(f.read_bytes()).decode()}})
    return blocks


PROMO_RULE = """PROMOTION (is_promo). The channel owner wants no adverts and no promotional clips at all. true when the clip
or its caption does any of these, even when nobody says "ad": tags or names a brand, shop, salon, studio or company
account together with its product, place or service; shows off, unboxes, tastes or reviews one brand's product in a way
that makes people want it; thanks a company or shows a gifted item; promotes the creator's own work, bookings, prices,
lash / nail / brow service, merch, shop or other accounts; has a discount code, giveaway, sale or "link in bio".
NOT promotion: tagging a friend, sibling, partner or another creator, naming a film, game, song or celebrity, a joke in
which an everyday product only happens to be visible. When you honestly cannot tell, answer true."""

SYSTEM = """You choose which TikTok clip a YouTube Shorts channel uploads next. The channel reposts one creator's own
clips. You see several candidate clips: a few frames in order, the creator's caption, what is said (automatic text; in
trend clips this is often the lyrics or a borrowed sound, not the creator), and its numbers.

For every candidate answer:
what_happens: one short sentence, the joke / moment / payoff as a viewer gets it.
is_promo + promo_reason: see PROMOTION below.
ok_for_channel: false when it is off-season for today's date, needs an earlier video or a missing comment to make sense,
insults a person or group, is sexual, shows drugs, drinking or vaping as the point of the clip, or would hurt a
monetised channel. A light joke, a mild swear word or everyday body humour is fine.
viral_score 0-100: how likely this clip is to go viral as a Short with strangers who do not know the creator. What
counts: understood within the first second, a feeling almost everybody knows or a real surprise, a clear payoff, short
(this channel's winners are nearly all under 12 seconds), makes people comment, share or rewatch. The forecast is a
statistical estimate from this channel's own history: use it as a strong hint, and move away from it when the frames
clearly say otherwise. The forecast cannot know that a moment has passed: a joke about an episode, trend, news or event of
months ago scores 30 or less, however many views it had then. Use the whole scale and do not give two clips the same score.
why: one short sentence.
best: the number n of the clip to upload now. Never a promotion, never a clip with ok_for_channel false.

A clip marked ALREADY ON YOUTUBE would be a repost. Reposts get about a fifth of the views of a new upload on our
channels (the forecast already includes that): choose one only when it is clearly stronger than the new ones.

""" + PROMO_RULE

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["clips", "best"],
    "properties": {
        "clips": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["n", "what_happens", "is_promo", "promo_reason", "ok_for_channel", "viral_score", "why"],
            "properties": {"n": {"type": "integer"}, "what_happens": {"type": "string"}, "is_promo": {"type": "boolean"},
                           "promo_reason": {"type": "string"}, "ok_for_channel": {"type": "boolean"},
                           "viral_score": {"type": "integer"}, "why": {"type": "string"}}}},
        "best": {"type": "integer"}}}

CHECK_SYSTEM = "You take a last close look at one clip before it goes on a monetised YouTube channel.\n" + PROMO_RULE
CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["what_happens", "is_promo", "reason"],
                "properties": {"what_happens": {"type": "string"}, "is_promo": {"type": "boolean"},
                               "reason": {"type": "string"}}}


def _facts(channel: dict, slot: int, ups: List[dict]) -> str:
    old = [u for u in ups if (_now() - u["at"]).days >= 4 and u["seconds"]]
    top = sorted(old, key=lambda u: -u["views"])[:14]
    weak = sorted([u for u in old if (_now() - u["at"]).days <= 90], key=lambda u: u["views"])[:10]
    row = lambda u: f"{u['views']:,} views, {u['seconds']} s: {u['title'][:90]}"  # noqa: E731
    recent = sorted(ups, key=lambda u: u["at"], reverse=True)[:8]
    return "\n".join([
        f"TODAY: {date.today():%d %B %Y}. Slot: " + ("LATEST - recent clips; which one can go viral?" if slot == 1 else
                                                     "POPULAR - the creator's proven clips; which one is strongest now?"),
        "CHANNEL: " + (channel.get("ai_niche") or channel.get("youtube_channel_name") or ""),
        "BEST SHORTS OF THIS CHANNEL:\n" + "\n".join(map(row, top)),
        "WEAKEST OF THE LAST 90 DAYS:\n" + "\n".join(map(row, weak)),
        "LAST UPLOADS (avoid the same joke or theme again right away):\n" + "\n".join(u["title"][:90] for u in recent)])


def _describe(n: int, c: dict, speech: Dict[str, str]) -> str:
    s = (f"CANDIDATE {n}\ncaption: {(c.get('description') or c.get('title') or '(none)')[:300]}\n"
         f"{int(c.get('duration') or 0)} seconds, on TikTok for {_age(c):.0f} days: {c.get('view_count') or 0:,} views, "
         f"{c.get('like_count') or 0:,} likes, {c.get('repost_count') or 0:,} shares, {c.get('comment_count') or 0:,} "
         f"comments. Forecast on this channel: about {c['expected']:,.0f} views.")
    if c["uploads"]:
        last, top = max(u["at"] for u in c["uploads"]), max(u["views"] for u in c["uploads"])
        s += f"\nALREADY ON YOUTUBE: {len(c['uploads'])}x, last {(_now() - last).days} days ago, best {top:,} views."
    return s + f"\nsaid in the clip: {speech.get(c['id']) or '(nothing or unknown)'}"


def ask(channel: dict, slot: int, group: List[dict], ups: List[dict], speech: Dict[str, str]) -> List[dict]:
    """One Claude call over all candidates. Returns them best first, promotions and unsuitable clips removed."""
    from . import claude_call
    content = [{"type": "text", "text": _facts(channel, slot, ups)}]
    for n, c in enumerate(group, 1):
        content.append({"type": "text", "text": _describe(n, c, speech)})
        content += _pictures(c["file"], 4, 300)
    rules = channel.get("ai_skip_rules")
    if rules:
        content.append({"type": "text", "text": "CHANNEL RULES (ok_for_channel false when broken): " + rules})
    d = claude_call.structured(SYSTEM, content, SCHEMA, model=PICK_MODEL, max_tokens=8000)
    seen = {}
    for r in d["clips"]:
        if 1 <= r["n"] <= len(group):
            seen[r["n"]] = r
    good = []
    for n, c in enumerate(group, 1):
        r = seen.get(n)
        if not r:                                               # not judged = not uploaded
            continue
        c["verdict"] = r
        logger.info("[%s] %s %s | score %s%s%s | forecast %s | %s | %s", channel["id"], "BEST" if d["best"] == n else "    ",
                    c["id"], r["viral_score"], " PROMO (" + r["promo_reason"][:70] + ")" if r["is_promo"] else "",
                    "" if r["ok_for_channel"] else " NOT OK", f"{c['expected']:,.0f}", (c.get("title") or "")[:50], r["why"][:140])
        if not r["is_promo"] and r["ok_for_channel"]:
            c["rank"] = W_FORECAST * math.log10(max(c["expected"], 1)) + W_SCORE * r["viral_score"]
            good.append(c)
    return sorted(good, key=lambda c: -c["rank"])


def second_look(channel: dict, c: dict, speech: Dict[str, str]) -> Optional[str]:
    """None = clean, otherwise why it is a promotion."""
    from . import claude_call
    content = _pictures(c["file"], 10, 384) + [{"type": "text", "text": (
        f"caption: {(c.get('description') or c.get('title') or '(none)')[:500]}\n"
        f"said in the clip: {speech.get(c['id']) or '(nothing or unknown)'}")}]
    d = claude_call.structured(CHECK_SYSTEM, content, CHECK_SCHEMA, model=CHECK_MODEL, max_tokens=1500)
    logger.info("[%s] second look at %s: promo=%s | %s", channel["id"], c["id"], d["is_promo"], d["reason"][:160])
    return d["reason"] if d["is_promo"] else None


# ── the run ───────────────────────────────────────────────────────────────────
def _tiktok_list(channel: dict, deep: bool) -> List[dict]:
    from .tiktok_downloader import get_profile_videos
    from .channel_runner import TikTokUnreachableError
    user, found = channel["tiktok_username"], {}
    first = get_profile_videos(user)
    if first is None:
        raise TikTokUnreachableError(f"TikTok profile @{user} is unreachable after retries")
    found.update({c["id"]: c for c in first})
    if deep:
        # TikTok sometimes cuts the long list short: ask again until it is as long as it should be or stops growing
        for _ in range(3):
            before = len(found)
            found.update({c["id"]: c for c in (get_profile_videos(user, end=None) or [])})
            if len(found) >= int(channel.get("tiktok_expected_clips", 0)) or (len(found) > 400 and len(found) < before * 1.05):
                break
    return [c for c in found.values() if c.get("id") and c.get("url")]


def _save(con, channel_id: str, slot: int, c: dict, promo: Optional[str] = None) -> None:
    v = c.get("verdict") or {}
    with con:
        con.execute("INSERT OR REPLACE INTO smart_verdicts VALUES (?,?,?,?,?,?,?,?)",
                    (channel_id, c["id"], int(bool(promo or v.get("is_promo"))), int(v.get("ok_for_channel", True)),
                     v.get("viral_score"), (promo or v.get("promo_reason") or v.get("why") or "")[:300], slot,
                     datetime.utcnow().isoformat()))


def _record(con, channel_id: str, slot: int, c: dict, yt_id: str) -> None:
    now = datetime.utcnow().isoformat()
    if not c["uploads"]:
        db.mark_uploaded(channel_id, c["id"], yt_id, format_type="short", tiktok_url=c.get("url"),
                         tiktok_title=c.get("title"), tiktok_timestamp=c.get("timestamp"))
        return
    src = max(c["uploads"], key=lambda u: u["views"])
    with con:
        con.execute("INSERT INTO reposts (channel_id, source_yt_id, repost_yt_id, cycle, views_at_pick, run_date, slot, "
                    "reposted_at) VALUES (?,?,?,0,?,?,?,?)",
                    (channel_id, src["id"], yt_id, src["views"], date.today().isoformat(), slot, now))
        con.execute("INSERT OR REPLACE INTO posted_videos (channel_id, tiktok_video_id, format_type, tiktok_url, tiktok_title,"
                    " youtube_video_id, posted_at, status) VALUES (?,?,'repost',?,?,?,?,'uploaded')",
                    (channel_id, f"repost:{src['id']}:{date.today().isoformat()}", c.get("url"), c.get("title"), yt_id, now))


def run(channel: Dict[str, Any], slot: int, run_id: int, dry_run: bool, result: Dict[str, Any]) -> None:
    from . import channel_runner as cr
    from .tiktok_downloader import PHOTO_POSTS, cleanup_download, download_video, is_short_video
    channel_id = channel["id"]
    con = _con()
    group: List[dict] = []

    def fail(text: str) -> None:
        logger.error("[%s] %s", channel_id, text)
        db.finish_run(run_id, "failed", error_message=text[:300])
        result["status"], result["error"] = "failed", text

    try:
        clips = _tiktok_list(channel, deep=True)
        ups = channel_uploads(channel["youtube_channel_id"])
        hist = history(con, channel_id, ups, clips)
        w = fit(clips, hist)
        verdicts = {r[0]: r[1:] for r in con.execute("SELECT tiktok_video_id, is_promo, ok, score, judged_at FROM "
                                                     "smart_verdicts WHERE channel_id=?", (channel_id,))}
        states = {r[0]: r[1] for r in con.execute("SELECT tiktok_video_id, status FROM posted_videos WHERE channel_id=?",
                                                  (channel_id,))}
        pool = candidates(channel, slot, clips, hist, w, verdicts, states)
        logger.info("[%s] smart pick, slot %d (%s): %d TikToks, %d uploads on YouTube, %d clips allowed, weights %s",
                    channel_id, slot, "latest" if slot == 1 else "popular", len(clips), len(ups), len(pool),
                    [round(x, 2) for x in w])
        want, chosen, speech = int(channel.get("smart_candidates", 8)), None, {}
        backup: List[dict] = []
        for _ in range(3):                                      # up to three groups of candidates
            batch, missed, in_a_row, photos = [], [], 0, 0
            while pool and len(batch) < want and in_a_row < BLOCKED:
                c = pool.pop(0)
                f = download_video(c["url"], c["id"], cr.DOWNLOADS_DIR / channel_id)
                if f:
                    c["file"], in_a_row = Path(f), 0
                    batch.append(c)
                    group.append(c)
                elif c["id"] in PHOTO_POSTS:                    # TikTok did answer, there is just no video in it: never again
                    in_a_row, photos = 0, photos + 1
                    if not dry_run:
                        db.mark_skipped(channel_id, c, "photo post, no video in it")
                else:
                    missed.append(c)
                    in_a_row += 1
                time.sleep(PAUSE)
            if photos:
                logger.info("[%s] %d photo posts passed over for good", channel_id, photos)
            blocked = in_a_row >= BLOCKED
            if blocked:
                logger.warning("[%s] %d downloads failed in a row: TikTok blocks this machine", channel_id, in_a_row)
                missed = missed[:-in_a_row]                     # those clips are fine, do not count it against them
            if not dry_run:                                     # three misses on three days and a clip is dropped
                for c in missed:
                    db.record_video_seen(channel_id, c)
                    db.mark_retry(channel_id, c["id"], "Download failed after retries", date.today() + timedelta(days=1), 3)
            if not batch:
                if blocked:
                    return fail("TikTok blocks the downloads on this machine - the retry run gets a fresh one")
                break
            speech.update(_speech({c["id"]: c["file"] for c in batch}))
            try:
                ranked = ask(channel, slot, batch, ups, speech)
                for c in batch:
                    if c.get("verdict") and not dry_run:
                        _save(con, channel_id, slot, c)
                for c in ranked:
                    if c["verdict"]["viral_score"] < MIN_SCORE:
                        backup.append(c)
                        continue
                    promo = second_look(channel, c, speech)
                    if promo:
                        if not dry_run:
                            _save(con, channel_id, slot, c, promo)
                        continue
                    chosen = c
                    break
            except RuntimeError as exc:
                return fail(f"Claude unavailable - no upload without AI supervision: {str(exc)[:200]}")
            if chosen or blocked:
                break
        if not chosen:                                          # only weak clips: the best clean one still beats an empty day
            for c in sorted(backup, key=lambda c: -c["verdict"]["viral_score"]):
                try:
                    if not second_look(channel, c, speech):
                        chosen = c
                        break
                except RuntimeError as exc:
                    return fail(f"Claude unavailable - no upload without AI supervision: {str(exc)[:200]}")
        if not chosen:
            return fail("no suitable clip found (all adverts, too weak or not downloadable)")

        c = chosen
        logger.info("[%s] CHOSEN %s | %s | score %s, forecast %s | %s | %s", channel_id, c["id"], (c.get("title") or "")[:80],
                    c["verdict"]["viral_score"], f"{c['expected']:,.0f}", "REPOST" if c["uploads"] else "new on YouTube",
                    c["verdict"]["what_happens"][:160])
        short = is_short_video(duration=c.get("duration"), width=c.get("width"), height=c.get("height"),
                               max_seconds=channel.get("shorts_max_seconds", 180))
        yt_id = cr._upload_video(channel, c, c["file"], short, slot, dry_run)
        if not yt_id:
            return fail("Upload returned no video ID")
        if dry_run:
            db.finish_run(run_id, "dry_run")
        else:
            _record(con, channel_id, slot, c, yt_id)
            db.finish_run(run_id, "success", videos_uploaded=1)
        result.update(status="success", video_uploaded=c.get("title") or c["id"],
                      youtube_url=f"https://www.youtube.com/watch?v={yt_id}")
    finally:
        for c in group:
            if c.get("file"):
                cleanup_download(c["file"])
        con.close()
