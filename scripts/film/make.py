import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pace
from pace import FPS, OUT, ROOT, SPEECH, TAKES, layout

WORK = OUT / "jobs"
FILM = OUT / "story.mp4"
VOICE = ROOT.parent / "phonon-voiceover"
HARD = dict(s_net=30, s_whole=28, s_calm=27, s_need=27)
HELP = """steps, in order (all = mix render join page check):
  record  replay the robot runs and record the twin (only if episodes.pkl or twin.npz is missing in outputs/film)
  voice   speak and check the scenes whose text changed in scenes.py (needs ../phonon-voiceover)
  mix     lay the stored takes on the timeline
  render  draw the scenes; --only 3,26 for some of them
  join    scenes + sound -> outputs/film/story.mp4
  page    outputs/film/index.html, a player with chapters
  check   numbers on screen against the result files, subtitles, frames, every spoken word
  still   one picture: --only 26 --at 12.5"""


def load_scenes():
    import scenes

    return scenes


def clip(i, sc):
    return WORK / f"{i:02d}_{sc['name']}.mp4"


def stale(sc):
    S = load_scenes()
    return sc["name"] != "credits" and SPEECH["scenes"].get(sc["name"], {}).get("lines") != S.spoken(sc)


def current(S):
    old = [sc["name"] for sc in S.SC if stale(sc)]
    if old:
        sys.exit(f"the words changed in {old}: run make.py voice first")


def voice(a):
    S = load_scenes()
    todo = [sc for sc in S.SC if stale(sc) or sc["name"] in a.again]
    if not todo:
        return print("voice: nothing changed")
    WORK.mkdir(parents=True, exist_ok=True)
    goal = {k: SPEECH[k] for k in ("pitch", "rate")}
    ask = dict(same=SPEECH["same"], scenes=[dict(name=sc["name"], lines=S.spoken(sc))
                                            | (dict(own_tone=True) if sc["name"].startswith("card") else goal)
                                            for sc in todo])
    (WORK / "script.json").write_text(json.dumps(ask))
    subprocess.run([VOICE / ".venv/bin/python", VOICE / "voiceover.py", "takes", WORK / "script.json", WORK / "voice",
                    "--voice", SPEECH["voice"], "--pace", str(SPEECH["pace"]), "--takes", str(a.takes)], check=True)
    best = json.loads((WORK / "voice/takes.json").read_text())["best"]
    for sc in todo:
        name, t = sc["name"], best[sc["name"]]
        SPEECH["scenes"][name] = dict(lines=S.spoken(sc), seed=t["seed"], len=t["len"], cuts=t["cuts"])
        shutil.copy(WORK / f"voice/raw/{name}_{t['seed']}.wav", OUT / "takes" / f"{name}.wav")
    order = [sc["name"] for sc in S.SC if sc["name"] != "credits"]
    SPEECH["scenes"] = {n: SPEECH["scenes"][n] for n in order}
    TAKES.write_text(json.dumps(SPEECH, indent=1, ensure_ascii=False) + "\n")
    print("voice: new takes for", [sc["name"] for sc in todo])


def draw_scene(S, i):
    sc = S.SC[i]
    n = int(round(layout(sc["name"])["total"] * FPS))
    S.fresh()
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                          f"{S.OW}x{S.OH}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-threads", "4", "-crf",
                          str(HARD.get(sc["name"], 24)), "-preset", "slow", "-g", "60", "-pix_fmt", "yuv420p", clip(i, sc)], stdin=subprocess.PIPE)
    for j in range(n):
        p.stdin.write(S.frame(sc, j / FPS).tobytes())
    p.stdin.close()
    assert p.wait() == 0, sc["name"]
    print(f"{i:02d} {sc['name']} {n / FPS:.1f} s", flush=True)


def render(a):
    S = load_scenes()
    current(S)
    WORK.mkdir(parents=True, exist_ok=True)
    todo = [int(i) for i in a.only.split(",")] if a.only else list(range(len(S.SC)))
    if a.workers < 2 or len(todo) < 2:
        for i in todo:
            draw_scene(S, i)
        return
    share = [[0.0, []] for _ in range(a.workers)]
    for i in sorted(todo, key=lambda i: -layout(S.SC[i]["name"])["total"]):
        least = min(share, key=lambda s: s[0])
        least[0] += layout(S.SC[i]["name"])["total"]
        least[1].append(str(i))
    cap = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=3G", "-p", "MemorySwapMax=0"]
    runs = [subprocess.Popen([*cap, "env", "OMP_NUM_THREADS=1", sys.executable, "-B", __file__, "render", "--workers", "1",
                              "--only", ",".join(ids)]) for _, ids in share if ids]
    if any([r.wait() for r in runs]):
        sys.exit("a renderer failed")


def join(a):
    S = load_scenes()
    clips = [clip(i, sc) for i, sc in enumerate(S.SC)]
    missing = [c.name for c in clips if not c.exists()]
    if missing:
        sys.exit(f"render these first: {missing}")
    (WORK / "list.txt").write_text("".join(f"file '{c.name}'\n" for c in clips))
    run = ["ffmpeg", "-v", "error", "-y"]
    subprocess.run([*run, "-f", "concat", "-safe", "0", "-i", WORK / "list.txt", "-c", "copy", WORK / "silent.mp4"], check=True)
    subprocess.run([*run, "-i", WORK / "silent.mp4", "-i", WORK / "voice.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "112k", "-movflags", "+faststart", FILM], check=True)
    size = FILM.stat().st_size / 2**20
    print(f"{FILM.relative_to(ROOT)}: {size:.1f} MB" + (", too big for the page (32)" if size > 32 else ""))


def page(a):
    import sound

    S, plan = load_scenes(), sound.timeline()
    at = dict(plan["scenes"])
    marks = [[S.PARTS[0], round(at["s_what"], 3)], *[[S.PARTS[k], round(at[f"card{k}"], 3)] for k in range(1, 6)],
             ["Credits", round(plan["total"] - pace.CREDITS, 2)]]
    html = Path(__file__).with_name("page.html").read_text()
    (OUT / "index.html").write_text(html.replace("/*CHAPTERS*/[]", json.dumps(marks, separators=(",", ":"))))
    S.frame(S.SC[0], 3.0).save(OUT / "poster.jpg", quality=88)
    print("outputs/film/index.html")


def check(a):
    import numbers_check

    numbers_check.main()
    plan = json.loads((WORK / "timeline.json").read_text())
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=nb_frames", "-of",
                            "csv=p=0", FILM], capture_output=True, text=True, check=True).stdout
    assert int(probe.strip().strip(",")) == round(plan["total"] * FPS), "picture and sound differ in length"
    broken = subprocess.run(["ffmpeg", "-v", "error", "-i", FILM, "-f", "null", "-"], capture_output=True, text=True).stderr
    assert not broken, broken
    print(f"film: {plan['total']:.1f} s, picture and sound match, decodes cleanly")
    if not (VOICE / ".venv").exists():
        return print("spoken words not checked: ../phonon-voiceover is missing")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", FILM, "-ac", "1", WORK / "final.wav"], check=True)
    subprocess.run([VOICE / ".venv/bin/python", VOICE / "voiceover.py", "check", WORK / "final.wav", WORK / "timeline.json"],
                   check=True)


def still(a):
    S = load_scenes()
    i = int(a.only)
    out = WORK / f"still_{i:02d}_{a.at:g}.png"
    WORK.mkdir(parents=True, exist_ok=True)
    S.frame(S.SC[i], a.at).save(out)
    print(out.relative_to(ROOT))


def mix(a):
    import sound

    current(load_scenes())
    sound.mix()


def record(a):
    import record as r

    r.main()


def everything(a):
    for step in (mix, render, join, page, check):
        step(a)


def main():
    steps = dict(record=record, voice=voice, mix=mix, render=render, join=join, page=page, check=check, still=still,
                 all=everything)
    p = argparse.ArgumentParser(description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=steps)
    p.add_argument("--only", default="", help="scene numbers, for example 3,26")
    p.add_argument("--at", type=float, default=1.0, help="seconds into the scene, for still")
    p.add_argument("--workers", type=int, default=6, help="renderers side by side, about 0.6 GB each")
    p.add_argument("--takes", type=int, default=8, help="takes per scene, for voice")
    p.add_argument("--again", nargs="*", default=[], help="scene names to speak again even if unchanged")
    a = p.parse_args()
    steps[a.step](a)


if __name__ == "__main__":
    main()
