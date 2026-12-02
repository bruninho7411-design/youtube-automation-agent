import re, sys, unittest, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pve import captions, config, timeline, visual
from pve.edl import write_edl
from pve.util import ff_path, deep_merge


def tl_with(clips, words=None, zoom=None):
    tl = {"schema": timeline.SCHEMA, "source": {"duration": 60.0, "path": "a.mp4"}, "output": {"width": 1080, "height": 1920, "fps": 30.0},
          "clips": [{"id": i, "src_in": a, "src_out": b, "reason": "x"} for i, (a, b) in enumerate(clips)],
          "video": {"zoom": zoom or [], "reframe": {}, "color": {}}, "captions": {"enabled": True, "style": {}, "vocabulary": {}},
          "audio": {"sfx": [], "voice": {}}, "words": words or [], "decisions": []}
    return tl


class TimelineTests(unittest.TestCase):
    def test_mapping_roundtrip(self):
        tl = tl_with([(1.0, 3.0), (5.0, 8.0)])
        self.assertAlmostEqual(timeline.src_to_out(tl, 6.0), 3.0)
        self.assertIsNone(timeline.src_to_out(tl, 4.0))
        self.assertEqual(timeline.out_to_src(tl, 3.5)[0], 1)
        self.assertEqual(timeline.cut_points(tl), [2.0])

    def test_validate_catches_problems(self):
        self.assertTrue(timeline.validate(tl_with([(3.0, 2.0)])))
        self.assertTrue(timeline.validate(tl_with([(0.0, 70.0)])))
        self.assertTrue(timeline.validate(tl_with([(0.0, 5.0), (4.0, 8.0)])))
        z = {"clip": 0, "t0": 0, "t1": 9, "from": 1.0, "to": 1.1, "ease_in": .3, "ease_out": .3, "kind": "emphasis"}
        self.assertTrue(timeline.validate(tl_with([(0.0, 5.0)], zoom=[z])))

    def test_reconcile_clamps_zoom(self):
        z = {"clip": 0, "t0": 0.5, "t1": 9.0, "from": 1.0, "to": 1.1, "ease_in": .3, "ease_out": .3, "kind": "emphasis"}
        tl = tl_with([(0.0, 5.0)], zoom=[z])
        timeline.reconcile(tl)
        self.assertEqual(tl["video"]["zoom"][0]["t1"], 5.0)
        self.assertFalse(timeline.validate(tl))


def ev(expr, **vars):
    """Evaluate an ffmpeg expression subset in Python (to test expressions without running ffmpeg)."""
    e = expr
    e = re.sub(r"\bif\(", "IF(", e)
    env = {"IF": lambda c, a, b: a if c else b, "lt": lambda a, b: 1.0 if a < b else 0.0, "gte": lambda a, b: 1.0 if a >= b else 0.0,
           "clip": lambda x, lo, hi: max(lo, min(hi, x)), **vars}
    return eval(e, {"__builtins__": {}}, env)


class VisualTests(unittest.TestCase):
    def test_window_norm(self):
        w, h = visual.window_norm(1920, 1080, 1080, 1920)
        self.assertAlmostEqual(w * 1920 / (h * 1080), 1080 / 1920, places=3)
        self.assertEqual(visual.window_norm(1920, 1080, 1280, 720), (1.0, 1.0))

    def test_pw_linear_hits_keys(self):
        keys = [(0.0, 10.0), (1.0, 20.0), (3.0, 0.0)]
        e = visual.pw_linear(keys)
        for t, v in keys:
            self.assertAlmostEqual(ev(e, t=t), v, places=3)
        self.assertAlmostEqual(ev(e, t=2.0), 10.0, places=3)
        self.assertAlmostEqual(ev(e, t=9.0), 0.0, places=3)

    def test_zoom_expr_is_smooth_and_bounded(self):
        e = visual.zoom_expr([{"to": 1.1, "t0": 1.0, "t1": 4.0, "ease_in": 0.4, "ease_out": 0.5}])
        vals = [ev(e, t=i / 100) for i in range(0, 500)]
        self.assertAlmostEqual(vals[0], 1.0)
        self.assertAlmostEqual(max(vals), 1.1, places=3)
        self.assertAlmostEqual(vals[-1], 1.0, places=3)
        self.assertLess(max(abs(b - a) for a, b in zip(vals, vals[1:])), 0.004)   # no jumps

    def test_simplify_keeps_endpoints_and_limit(self):
        keys = [[i * 0.1, math.sin(i / 7.0) * 0.1, 0.0] for i in range(120)]
        s = visual._simplify(keys, 0.002, 10)
        self.assertLessEqual(len(s), 10)
        self.assertEqual(s[0], keys[0]); self.assertEqual(s[-1], keys[-1])

    def test_color_plan_is_conservative(self):
        cfg = config.load("shorts-vertical")
        c = visual.plan_color({"frames": 8, "luma": 0.05, "p2": 0, "p98": 0.4, "gw_r": 1.6, "gw_b": 0.5}, cfg)
        self.assertLessEqual(c["gamma"] - 1, cfg["visual"]["color"]["max_gamma"] + 1e-6)
        self.assertLessEqual(abs(c["red_shift"]), cfg["visual"]["color"]["max_wb"])
        ok = visual.plan_color({"frames": 8, "luma": 0.45, "p2": 0.05, "p98": 0.9, "gw_r": 1.0, "gw_b": 1.0}, cfg)
        self.assertIsNone(visual.color_filter(ok), "a well exposed shot is left alone")


class CaptionTests(unittest.TestCase):
    def words(self, texts, t0=0.0, step=0.3):
        return [{"w": w, "n": w, "start": t0 + i * step, "end": t0 + i * step + 0.25, "p": 0.95, "emph": 0} for i, w in enumerate(texts)]

    def test_ass_events_do_not_overlap_and_active_word_changes(self):
        cfg = config.load("shorts-vertical")
        tl = tl_with([(0.0, 20.0)], words=self.words("Hoje eu vou mostrar três dicas simples para melhorar os seus vídeos agora mesmo.".split()))
        tl["output"] = {"width": 1080, "height": 1920, "fps": 30.0}
        out = captions.build(tl, cfg)
        ev_ = [l for l in out["ass"].splitlines() if l.startswith("Dialogue")]
        self.assertGreaterEqual(len(ev_), 12)
        def ts(x):
            h, m, s = x.split(":"); return int(h) * 3600 + int(m) * 60 + float(s)
        spans = [(ts(l.split(",")[1]), ts(l.split(",")[2])) for l in ev_]
        for (a, b), (c, d) in zip(spans, spans[1:]):
            self.assertLessEqual(b, c + 0.011)
            self.assertGreater(b, a)
        for c in out["cues"]:
            self.assertLessEqual(max(len(l) for l in c["text"].split("\n")), cfg["captions"]["max_chars_line"] + 3)
            self.assertLessEqual(len(c["text"].split("\n")), 2)

    def test_vocabulary_fixes_names(self):
        cfg = config.load("shorts-vertical")
        tl = tl_with([(0.0, 5.0)], words=self.words(["o", "faster", "uísper", "é", "bom"]))
        tl["captions"]["vocabulary"] = {"uísper": "Whisper"}
        self.assertIn("Whisper", captions.build(tl, cfg)["srt"])

    def test_cut_words_do_not_appear(self):
        cfg = config.load("shorts-vertical")
        tl = tl_with([(0.0, 1.0), (2.0, 3.0)], words=[{"w": "ficou", "n": "ficou", "start": 0.2, "end": 0.6, "p": 1, "emph": 0},
                                                      {"w": "cortado", "n": "cortado", "start": 1.2, "end": 1.6, "p": 1, "emph": 0},
                                                      {"w": "fim", "n": "fim", "start": 2.2, "end": 2.6, "p": 1, "emph": 0}])
        srt = captions.build(tl, cfg)["srt"]
        self.assertNotIn("cortado", srt)
        self.assertIn("fim", srt)

    def test_sentence_after_removed_stumble_is_capitalised(self):
        cfg = config.load("shorts-vertical")
        tl = tl_with([(0.0, 5.0)], words=self.words(["Fim.", "e", "a", "terceira", "dica", "vem", "agora"]))
        srt = captions.build(tl, cfg)["srt"]
        self.assertIn("E a terceira", srt)

    def test_margins_inside_safe_area(self):
        cfg = config.load("shorts-vertical")
        tl = tl_with([(0.0, 5.0)], words=self.words("uma legenda curta".split()))
        st = captions.build(tl, cfg)["style"]
        self.assertGreaterEqual(st["margin_v"], 1920 * 0.2)


class MiscTests(unittest.TestCase):
    def test_ff_path_windows(self):
        p = ff_path(r"C:\Users\Ana B\vídeos\it's.ass")
        self.assertEqual(p, r"C\:/Users/Ana B/vídeos/it\'s.ass")

    def test_deep_merge(self):
        self.assertEqual(deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 9}}), {"a": {"b": 9, "c": 2}})

    def test_edl_format(self, tmp=None):
        import tempfile
        tl = tl_with([(1.0, 3.0), (5.0, 8.0)]); tl["output"] = {"fps": 30.0}
        with tempfile.TemporaryDirectory() as d:
            p = write_edl(tl, Path(d) / "x.edl")
            txt = Path(p).read_text()
        self.assertIn("001  A", txt)
        self.assertIn("00:00:01:00 00:00:03:00 00:00:00:00 00:00:02:00", txt)
        self.assertIn("00:00:05:00 00:00:08:00 00:00:02:00 00:00:05:00", txt)

    def test_config_profiles_load_and_merge(self):
        for p in ("shorts-vertical", "youtube-landscape"):
            cfg = config.load(p)
            self.assertIn("planner", cfg)
        self.assertEqual(config.load("youtube-landscape")["output"]["width"], 1920)


if __name__ == "__main__":
    unittest.main()


class ClientProfileTests(unittest.TestCase):
    def test_client_profile_is_isolated_and_strict(self):
        base = config.load("shorts-vertical")
        cli = config.load("clients/dra-vanessa-natural")
        self.assertFalse(cli["planner"]["zoom"]["enabled"])
        self.assertFalse(cli["visual"]["color"]["auto"])
        self.assertFalse(cli["audio"]["voice_chain"])
        self.assertEqual(cli["visual"]["hdr_to_sdr"]["npl"], 203)
        # loading the client profile must not leak into the defaults used for everybody else
        again = config.load("shorts-vertical")
        self.assertTrue(again["planner"]["zoom"]["enabled"])
        self.assertTrue(again["visual"]["color"]["auto"])
        self.assertEqual(base, again)
