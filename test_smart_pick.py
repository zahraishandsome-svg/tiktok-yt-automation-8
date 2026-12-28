"""python -m unittest test_smart_pick   (no network, no Claude)"""
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import yaml

os.environ["DB_PAGE_ID"] = "test_smart"
from src import db, smart_pick as sp                                    # noqa: E402

CH = yaml.safe_load(Path("channels.yaml").read_text(encoding="utf-8"))["channels"][0]
NOW = datetime.now(timezone.utc)


def clip(i, days, views=50000, secs=7, title=None, shares=50):
    t = title or f"Caption number {i} is quite unique"
    return {"id": str(i), "url": f"https://t/{i}", "title": t, "description": t, "timestamp": NOW.timestamp() - days * 86400,
            "duration": secs, "view_count": views, "like_count": 1, "comment_count": 1, "repost_count": shares}


def up(y, days, views=1000, title="", secs=7):
    return {"id": y, "at": NOW - timedelta(days=days), "views": views, "title": title, "description": title, "seconds": secs}


def ids(slot, clips, hist=None, verdicts=None, states=None):
    return [c["id"] for c in sp.candidates(CH, slot, clips, hist or {}, sp.DEFAULT_W, verdicts or {}, states or {})]


class Rules(unittest.TestCase):
    def test_brand_and_booking_captions_never_reach_claude(self):
        for t in ("Mens undies just be soooo comfy @swagboxers_aus #aussie", "ft @SWAG Boxers Australia pjs", "January books are open 😛",
                  "Cat tree from @Kazoo Pet Co    #aussie", "Gotta do it #toothgems @V Energy Australia", "Discount code AU24yeet",
                  "Dm me on insta blue beauty", "10% off today", "@Good Dye Young be lasting forever", "my #smallbusiness"):
            self.assertTrue(sp.promo_caption(CH, clip(1, 5, title=t)), t)
            self.assertEqual(ids(1, [clip(1, 5, title=t)]) + ids(2, [clip(1, 50, title=t)]), [], t)

    def test_normal_captions_pass(self):
        for t in ("At least I’m a real freckle fart from Kmart 😑", "It really threw me off guard #highschool #teacher", "#stitch with @Emily Brock",
                  "@brad_pwrlifts #aussie #siblings", "Neither were fully grown which is the concerning part", "I had to say adios"):
            self.assertIsNone(sp.promo_caption(CH, clip(1, 5, title=t)), t)

    def test_fifteen_days(self):
        c = clip(1, 200)
        self.assertEqual(ids(2, [c], {"1": [up("a", 14.9)]}), [])
        self.assertEqual(ids(2, [c], {"1": [up("a", 15.1)]}), ["1"])
        self.assertEqual(ids(2, [c], {"1": [up("a", 200), up("b", 3)]}), [], "the LAST upload counts")

    def test_latest_is_recent_and_new_and_not_simply_the_newest(self):
        clips = [clip(1, 1, views=300), clip(2, 12, views=90000), clip(3, 200, views=9000000), clip(4, 9, views=80000)]
        got = ids(1, clips, {"4": [up("x", 40)]})
        self.assertEqual(got[0], "2")
        self.assertLess(got.index("1"), got.index("3"), "old clips only as the last resort of slot 1")

    def test_popular_takes_old_clips_and_ranks_reposts_down(self):
        clips = [clip(1, 5, views=500000), clip(2, 300, views=100000), clip(3, 300, views=120000)]
        got = ids(2, clips, {"3": [up("x", 100, views=3000000)]})
        self.assertEqual(got[:2], ["2", "3"])
        self.assertEqual(got[-1], "1", "a recent clip is left for slot 1")

    def test_a_repost_is_judged_by_what_it_did_on_youtube(self):
        big = clip(1, 300, views=16_600_000)                     # huge on TikTok, twice weak on YouTube (real case, July 2026)
        new = clip(2, 300, views=60000)
        self.assertEqual(ids(2, [big, new], {"1": [up("a", 160, 47149), up("b", 155, 41959)]}), ["2", "1"])
        c = sp.candidates(CH, 2, [clip(3, 300, views=9e6)], {"3": [up("h", 150, 666097)]}, sp.DEFAULT_W, {}, {})[0]
        self.assertLessEqual(c["expected"], 666097 * 0.03 + 1)

    def test_repost_share_is_learned_from_our_own_reposts(self):
        self.assertEqual(sp.repost_share(CH, {}), 0.03)
        h = {str(i): [up("a", 200, 100000), up("b", 20, 10000)] for i in range(5)}
        self.assertAlmostEqual(sp.repost_share(CH, h), 0.1)

    def test_rejected_clips_stay_away(self):
        at = datetime.utcnow().isoformat()
        c = [clip(1, 5), clip(2, 5), clip(3, 5), clip(4, 5), clip(5, 5), clip(6, 5, secs=90)]
        v = {"1": (1, 1, 90, at), "2": (0, 0, 80, at), "3": (0, 1, 20, at), "4": (0, 1, 60, at)}
        self.assertEqual(ids(1, c, None, v, {"5": "failed_permanent"}), ["4"])

    def test_refit_and_forecast(self):
        import random
        random.seed(3)
        clips = []
        for i in range(90):                                     # shares follow the views, as on TikTok
            v = 10 ** random.uniform(3.5, 6.5)
            clips.append(clip(i, 60, views=v, secs=random.randint(4, 58), shares=int(v * random.uniform(.0005, .01))))
        hist = {c["id"]: [up("y" + c["id"], 20, views=int(10 ** (1 + 0.6 * sp.features(c)[1] - 0.5 * sp.features(c)[2])))] for c in clips}
        w = sp.fit(clips, hist)
        self.assertAlmostEqual(w[1], 0.6, delta=0.12)
        self.assertGreater(w[1], sp.DEFAULT_W[1], "it learns")
        self.assertGreater(sp.forecast(w, clip(1, 60, views=1e6, secs=5)), sp.forecast(w, clip(1, 60, views=1e4, secs=50)))
        self.assertEqual(sp.fit(clips[:10], hist), sp.DEFAULT_W)


class History(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "t.db"
        self.p = mock.patch.object(db, "_get_db_path", lambda: self.path)
        self.p.start()
        db.init_db()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def test_automation_repost_and_manual_uploads_are_found(self):
        clips = [clip(1, 300), clip(2, 300), clip(3, 300, title="The full caption of a clip that somebody uploaded by hand #aussie")]
        db.mark_uploaded("channel_7", "1", "yt1", tiktok_title="x")
        con = sp._con()
        c = dict(clips[0], uploads=[up("yt1", 100, views=900)])
        sp._record(con, "channel_7", 2, c, "yt1again")
        ups = [up("yt1", 100), up("yt1again", 2), up("hand", 6, title="The full caption of a clip that somebody uplo…")]
        h = sp.history(con, "channel_7", ups, clips)
        self.assertEqual({u["id"] for u in h["1"]}, {"yt1", "yt1again"})
        self.assertEqual([u["id"] for u in h["3"]], ["hand"])
        self.assertNotIn("2", h)
        self.assertEqual(ids(2, clips, h), ["2"], "both others were on YouTube within 15 days")
        con.close()

    def test_a_deleted_upload_still_counts(self):
        db.mark_uploaded("channel_7", "2", "gone", tiktok_title="x")
        con = sp._con()
        self.assertEqual(ids(2, [clip(2, 300)], sp.history(con, "channel_7", [], [clip(2, 300)])), [])
        con.close()


class Run(unittest.TestCase):
    """The whole run with TikTok, YouTube and Claude replaced."""
    def go(self, slot, clips, ups, answers, looks, dry=False, bad=(), photos=()):
        from src import channel_runner as cr, tiktok_downloader as td
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "t.db"
        sent = []
        with mock.patch.object(db, "_get_db_path", lambda: path), mock.patch.object(sp, "_tiktok_list", lambda c, deep: clips), \
                mock.patch.object(sp, "channel_uploads", lambda uc: ups), mock.patch.object(sp, "_speech", lambda f: {}), \
                mock.patch.object(sp, "_pictures", lambda *a: []), mock.patch.object(td, "download_video", lambda u, i, d: None if i in bad else Path(self.tmp.name) / f"{i}.mp4"), \
                mock.patch.object(sp, "PAUSE", 0), \
                mock.patch.object(td, "PHOTO_POSTS", set(photos)), \
                mock.patch.object(cr, "_upload_video", lambda ch, v, f, s, sl, dr: sent.append(v["id"]) or "NEWID"), \
                mock.patch("src.claude_call.structured", side_effect=lambda system, content, schema, **k: (answers if schema is sp.SCHEMA else looks).pop(0)()):
            db.init_db()
            result = {}
            sp.run(CH, slot, db.start_run("channel_7", slot), dry, result)
            rows = sqlite3.connect(path).execute("SELECT status, videos_uploaded FROM runs").fetchall()
            self.states = dict(sqlite3.connect(path).execute("SELECT tiktok_video_id, status FROM posted_videos").fetchall())
            ver = sqlite3.connect(path).execute("SELECT tiktok_video_id, is_promo FROM smart_verdicts ORDER BY 1").fetchall()
        return sent, result, rows, ver

    @staticmethod
    def say(best, *rows):
        return lambda: {"best": best, "clips": [{"n": n, "what_happens": "", "is_promo": p, "promo_reason": "brand", "ok_for_channel": ok,
                                                 "viral_score": s, "why": ""} for n, p, ok, s in rows]}

    def test_promo_is_never_uploaded_even_when_claude_calls_it_best(self):
        c = [clip(1, 5, views=9e5), clip(2, 6, views=8e5), clip(3, 7, views=7e5)]
        sent, res, rows, ver = self.go(1, c, [], [self.say(1, (1, True, True, 99), (2, False, False, 90), (3, False, True, 50))], [lambda: {"what_happens": "", "is_promo": False, "reason": ""}])
        self.assertEqual((sent, res["status"], rows), (["3"], "success", [("success", 1)]))
        self.assertIn(("1", 1), ver)

    def test_second_look_moves_on_to_the_next_clip(self):
        c = [clip(1, 5, views=9e5), clip(2, 6, views=8e5)]
        look = lambda p: (lambda: {"what_happens": "", "is_promo": p, "reason": "says the brand"})
        sent, res, rows, ver = self.go(1, c, [], [self.say(1, (1, False, True, 90), (2, False, True, 60))], [look(True), look(False)])
        self.assertEqual((sent, ver), (["2"], [("1", 1), ("2", 0)]))

    def test_forecast_and_claude_decide_together(self):
        c = [clip(1, 5, views=9e6), clip(2, 6, views=2e4), clip(3, 7, views=1.8e4)]
        sent, *_ = self.go(1, c, [], [self.say(2, (1, False, True, 70), (2, False, True, 74), (3, False, True, 40))], [lambda: {"what_happens": "", "is_promo": False, "reason": ""}])
        self.assertEqual(sent, ["1"], "a small lead of Claude's does not beat a far stronger forecast")
        sent, *_ = self.go(1, [clip(1, 5, views=3e4), clip(2, 6, views=2.8e4), clip(3, 7, views=1e3)], [], [self.say(2, (1, False, True, 40), (2, False, True, 90), (3, False, True, 41))], [lambda: {"what_happens": "", "is_promo": False, "reason": ""}])
        self.assertEqual(sent, ["2"], "with equal forecasts Claude decides")
        # real case of the 24 Dec trial: forecasts 39K / 31K, scores 46 / 58
        g = [dict(clip(i, 90), expected=e, uploads=[], file=Path("x")) for i, e in ((1, 39352), (2, 31142))]
        with mock.patch.object(sp, "_pictures", lambda *a: []), mock.patch("src.claude_call.structured", side_effect=lambda *a, **k: self.say(2, (1, False, True, 46), (2, False, True, 58))()):
            self.assertEqual([c["id"] for c in sp.ask(CH, 2, g, [], {})], ["2", "1"])

    def test_no_claude_no_upload(self):
        def down():
            raise RuntimeError("no working Claude access")
        sent, res, rows, ver = self.go(2, [clip(1, 90)], [], [down], [])
        self.assertEqual((sent, res["status"], rows[0][0]), ([], "failed", "failed"))

    def test_a_blocked_machine_does_not_spoil_good_clips(self):
        c = [clip(i, 90, views=1e6 - i * 1e4) for i in range(1, 12)]
        sent, res, rows, ver = self.go(2, c, [], [], [], bad={str(i) for i in range(1, 12)})
        self.assertEqual((sent, res["status"], self.states), ([], "failed", {}))
        clean = [lambda: {"what_happens": "", "is_promo": False, "reason": ""}]
        sent, *_ = self.go(2, c, [], [self.say(1, (1, False, True, 70), (2, False, True, 60))], clean, bad={"1"} | {str(i) for i in range(4, 12)})
        self.assertEqual((sent, self.states["1"]), (["2"], "pending_retry"), "one photo post is noted, the block is not")
        self.assertNotIn("5", self.states)

    def test_photo_posts_are_no_block(self):
        """28 Dec 2026: the six best new clips were slideshows listed under /video/; two runs gave up and the day had one Short."""
        c = [clip(i, 5, views=1e6 - i * 1e4) for i in range(1, 12)]; six = {str(i) for i in range(1, 8)}
        clean = [lambda: {"what_happens": "", "is_promo": False, "reason": ""}]
        sent, res, *_ = self.go(1, c, [], [self.say(1, (1, False, True, 70), (2, False, True, 60))], clean, bad=six, photos=six)
        self.assertEqual((sent, res["status"]), (["8"], "success"))
        self.assertEqual({self.states[i] for i in six}, {"skipped"}, "a photo post never comes back")
        self.assertFalse(six & set(ids(1, c, states=self.states)), "nor is it a candidate again")
        sent, *_ = self.go(1, c, [], [self.say(1, (1, False, True, 70), (2, False, True, 60))], [lambda: {"what_happens": "", "is_promo": False, "reason": ""}], dry=True, bad=six, photos=six)
        self.assertEqual((sent, self.states), (["8"], {}), "a dry run notes nothing")

    def test_only_sound_means_photo_post(self):
        from src import tiktok_downloader as td
        def info(formats):
            y = mock.MagicMock(); y.return_value.__enter__.return_value.extract_info.return_value = {"formats": formats}
            return mock.patch.object(td.yt_dlp, "YoutubeDL", y)
        for formats, want in (([{"format_id": "audio", "vcodec": "none"}], True), ([], False), ([{"vcodec": "h264"}, {"vcodec": "none"}], False), ([{"format_id": "x"}], False)):
            with info(formats):
                self.assertIs(td._is_photo_post("u", {"format": "x"}), want, formats)
        with mock.patch.object(td.yt_dlp, "YoutubeDL", side_effect=RuntimeError("refused")):
            self.assertFalse(td._is_photo_post("u", {}), "a refusal is no photo post")

    def test_dry_run_leaves_no_trace(self):
        ok = [lambda: {"what_happens": "", "is_promo": False, "reason": ""}]
        sent, res, rows, ver = self.go(2, [clip(1, 90)], [], [self.say(1, (1, False, True, 70))], ok, dry=True)
        self.assertEqual((sent, rows, ver), (["1"], [("dry_run", 0)], []))


if __name__ == "__main__":
    unittest.main()
