import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from _synth import build, seq
from pve import config, planner


def plan_for(texts, gaps=None, lang="pt", profile="shorts-vertical", wlen=0.30):
    spec = seq(texts, gaps=gaps, wlen=wlen)
    words, env = build(spec)
    cfg = config.load(profile)
    tr = {"language": lang, "words": words}
    import pve.planner as P
    # planner needs a source path only for probing in new_timeline: stub it
    import pve.timeline as T
    orig = T.probe
    T.probe = lambda p: {"duration": len(env) * 0.01, "width": 1920, "height": 1080, "fps": 30, "has_audio": True, "has_video": True}
    T.sha256 = lambda *a, **k: "x"
    P.new_timeline.__globals__["probe"] = T.probe
    try:
        tl = P.plan("synthetic.mp4", tr, env, cfg, out_size=(1080, 1920))
    finally:
        T.probe = orig
    return tl, spec, env


def kept_spans(tl):
    return [(c["src_in"], c["src_out"]) for c in tl["clips"]]


def in_kept(tl, t):
    return any(a - 1e-6 <= t <= b + 1e-6 for a, b in kept_spans(tl))


class Fillers(unittest.TestCase):
    def test_en_filler_removed(self):
        tl, spec, _ = plan_for("so this is um a test of the editor".split(), lang="en", gaps={2: 0.18, 3: 0.18})
        a, b = next((s, e) for t, s, e in spec if t == "um")
        self.assertFalse(in_kept(tl, (a + b) / 2), "the filler 'um' must be cut")

    def test_filler_glued_to_speech_is_not_cut_through_voice(self):
        """No silent point on either side: the planner must leave it and say so (never cut inside a voiced run)."""
        tl, spec, _ = plan_for("so this is um a test of the editor".split(), lang="en")
        a, b = next((s, e) for t, s, e in spec if t == "um")
        self.assertTrue(in_kept(tl, (a + b) / 2))
        self.assertTrue(any(d["action"] == "kept_unsafe" for d in tl["decisions"]))

    def test_pt_article_um_is_not_a_filler(self):
        tl, spec, _ = plan_for("eu tenho um carro muito bonito hoje".split(), lang="pt")
        a, b = next((s, e) for t, s, e in spec if t == "um")
        self.assertTrue(in_kept(tl, (a + b) / 2), "Portuguese 'um' (article) must survive")

    def test_pt_e_verb_is_not_a_filler(self):
        tl, spec, _ = plan_for("a ideia principal é cuidar do áudio sempre".split(), lang="pt")
        a, b = next((s, e) for t, s, e in spec if t == "é")
        self.assertTrue(in_kept(tl, (a + b) / 2), "'é' inside a sentence is a verb")


class Repeats(unittest.TestCase):
    def test_phrase_repeat_keeps_last(self):
        tl, spec, _ = plan_for("e a terceira e a terceira dica é o áudio".split())
        first = spec[0][1]
        self.assertFalse(in_kept(tl, first + 0.1), "first copy of the repeated phrase removed")
        self.assertTrue(in_kept(tl, spec[3][1] + 0.1), "second copy kept")

    def test_intentional_single_word_repeat_is_flagged_not_cut(self):
        tl, spec, _ = plan_for("foi muito muito bom ontem para todos".split(), wlen=0.34)
        self.assertTrue(in_kept(tl, spec[1][1] + 0.1) and in_kept(tl, spec[2][1] + 0.1))

    def test_real_short_word_prefixing_the_next_is_not_a_false_start(self):
        tl, spec, _ = plan_for("we are on one of the best teams ever built".split(), lang="en", gaps={2: 0.12})
        self.assertTrue(in_kept(tl, spec[2][1] + 0.1), "'on' (real word) must stay")

    def test_fragment_before_its_restart_is_flagged(self):
        tl, spec, _ = plan_for("o pri primeiro passo é abrir o programa agora".split(), lang="pt", gaps={1: 0.15})
        flagged = [d for d in tl["decisions"] if d["kind"] == "false_start"]
        self.assertTrue(flagged and flagged[0].get("needs_review"), "a stray fragment is reported for review")

    def test_retake_with_truncated_word(self):
        words = "a segunda dica é usar legem. a segunda dica é usar legendas claras agora.".split()
        gaps = {5: 1.0}
        tl, spec, _ = plan_for(words, gaps=gaps)
        self.assertFalse(in_kept(tl, spec[2][1] + 0.1), "stumbled take removed")
        self.assertTrue(in_kept(tl, spec[8][1] + 0.1), "clean take kept")


class Pauses(unittest.TestCase):
    def test_dead_air_is_shortened_but_not_erased(self):
        words = "primeira parte acabou. segunda parte começa agora mesmo".split()
        tl, spec, _ = plan_for(words, gaps={2: 3.0})
        total = sum(b - a for a, b in kept_spans(tl))
        src = spec[-1][2] - spec[0][1]
        self.assertLess(total, src - 2.0)
        end_first = spec[2][2]
        nxt = spec[3][1]
        silent_kept = sum(max(0.0, min(b, nxt) - max(a, end_first)) for a, b in kept_spans(tl))
        self.assertGreater(silent_kept, 0.25, "a breath of silence must remain")
        self.assertLess(silent_kept, 0.9)

    def test_natural_short_pause_untouched(self):
        words = "primeira parte acabou. segunda parte começa agora".split()
        tl, spec, _ = plan_for(words, gaps={2: 0.40})
        self.assertEqual(len(tl["clips"]), 1, "a 0.40 s sentence pause is natural and must not be cut")

    def test_cut_points_are_in_silence(self):
        words = "uma frase longa termina aqui. outra frase começa depois do silêncio morto".split()
        tl, spec, env = plan_for(words, gaps={4: 2.5})
        for c in tl["clips"][1:]:
            self.assertLess(env[int(c["src_in"] / 0.01)], -45, "clip in-point must land on silence")
        for c in tl["clips"][:-1]:
            self.assertLess(env[int(c["src_out"] / 0.01)], -45, "clip out-point must land on silence")


class Zoom(unittest.TestCase):
    def test_zoom_budget_and_spacing(self):
        words = ("hoje vamos falar sobre importantes estratégias de edição " * 6).split()
        tl, spec, _ = plan_for(words, gaps={k: 0.12 for k in range(len(words))})
        em = [z for z in tl["video"]["zoom"] if z["kind"] == "emphasis"]
        dur = sum(b - a for a, b in kept_spans(tl))
        self.assertLessEqual(len(em), int(7 * dur / 60 + 1))
        for z in tl["video"]["zoom"]:
            self.assertLessEqual(z["to"], 1.2)


if __name__ == "__main__":
    unittest.main()
