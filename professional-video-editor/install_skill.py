"""Register this folder as a Claude Code skill without copying code.

    python install_skill.py            # user skill:    ~/.claude/skills/professional-video-editor/SKILL.md
    python install_skill.py --project  # project skill: <repo>/.claude/skills/professional-video-editor/SKILL.md

The installed SKILL.md is the repository's SKILL.md plus one header line with the absolute package path, so the
agent knows where to run `python -m pve`. Re-run after updating SKILL.md. Nothing else is touched."""
import argparse
from pathlib import Path

here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--project", action="store_true", help="install into the enclosing repository's .claude/skills instead of the user folder")
ap.add_argument("--dest", help="explicit skills folder (testing)")
a = ap.parse_args()
base = Path(a.dest) if a.dest else (here.parent / ".claude" / "skills" if a.project else Path.home() / ".claude" / "skills")
out = base / "professional-video-editor"
out.mkdir(parents=True, exist_ok=True)
text = (here / "SKILL.md").read_text(encoding="utf-8")
front, _, body = text.partition("\n---\n")[0] + "\n---\n", None, text.partition("\n---\n")[2]
note = f"\n> **Package directory (run every `python -m pve …` command with this as the working directory):** `{here}`\n"
(out / "SKILL.md").write_text(front + note + body, encoding="utf-8")
print("installed", out / "SKILL.md")
