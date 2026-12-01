import re, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pve import assemble


def ev(expr, t):
    e = re.sub(r"\bclip\(", "CLIP(", expr)
    return eval(e, {"__builtins__": {}}, {"CLIP": lambda x, lo, hi: max(lo, min(hi, x)), "t": t})


class AssembleTests(unittest.TestCase):
    def test_zoom_expression_endpoints_and_smoothness(self):
        z = assemble._zexpr(1.0, 1.05, 4.0)
        self.assertAlmostEqual(ev(z, 0.0), 1.0)
        self.assertAlmostEqual(ev(z, 4.0), 1.05)
        self.assertAlmostEqual(ev(z, 9.0), 1.05)
        vals = [ev(z, i / 30) for i in range(121)]
        self.assertLess(max(abs(b - a) for a, b in zip(vals, vals[1:])), 0.0025)

    def test_offsets_account_for_dissolves(self):
        tl = {"clips": [{}, {}, {"transition_in": {"type": "dissolve", "frames": 6}}]}
        offs = assemble.output_offsets(tl, [30, 60, 30])
        self.assertEqual(offs[0], 0.0)
        self.assertAlmostEqual(offs[1], 1.0)
        self.assertAlmostEqual(offs[2], 3.0 - 6 / 30)

    def test_tonemap_chain_only_for_hdr(self):
        self.assertIn("tonemap", assemble.tonemap_chain(True, (1080, 1920), None))
        self.assertNotIn("tonemap", assemble.tonemap_chain(False, (1080, 1920), None))
        self.assertIn("eq=gamma=1.0", assemble.tonemap_chain(False, None, "eq=gamma=1.0"))

    def test_held_frame_cannot_zoom(self):
        with self.assertRaises(Exception):
            assemble.render_piece("x.mov", False, {"kind": "hold", "src_in": 0, "src_out": 1, "zoom": [1.0, 1.1]}, 0, Path("/tmp/x.mov"), 108, 192, None)


if __name__ == "__main__":
    unittest.main()
