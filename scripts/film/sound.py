import json
import subprocess

import numpy as np
from scipy.io import wavfile

from pace import CREDITS, OUT, SPEECH, layout

RATE = 24000
WORK = OUT / "jobs"
LOUD = "loudnorm=I=-18.5:TP=-3:LRA=11"


def take(name):
    rate, a = wavfile.read(OUT / "takes" / f"{name}.wav")
    assert rate == RATE and a.dtype == np.int16, name
    return a.astype(np.float32) / 32768


def level(a):
    return float(np.sqrt((a[np.abs(a) > 0.02 * np.abs(a).max()] ** 2).mean()))


def timeline():
    now, words, scenes = 0.0, [], []
    for name in SPEECH["scenes"]:
        p = layout(name)
        scenes.append([name, now])
        words += [[round(now + a, 3), round(now + b, 3), name, x] for a, b, x in zip(p["on"], p["off"], p["parts"])]
        now += p["total"]
    return dict(total=now + CREDITS, words=words, scenes=scenes, same=SPEECH["same"])


def mix():
    WORK.mkdir(parents=True, exist_ok=True)
    plan, voices = timeline(), {n: take(n) for n in SPEECH["scenes"]}
    levels = {n: level(a) for n, a in voices.items()}
    usual = float(np.median(list(levels.values())))
    track, fade = np.zeros(int(round(plan["total"] * RATE)), np.float32), int(0.01 * RATE)
    for name, begins in plan["scenes"]:
        gain = min(1.6, max(0.6, usual / levels[name]))
        for a, b, at in layout(name)["clips"]:
            clip = voices[name][int(a * RATE):int(b * RATE)].copy() * gain
            clip[:fade] *= np.linspace(0, 1, fade)
            clip[-fade:] *= np.linspace(1, 0, fade)
            i = int(round((begins + at) * RATE))
            track[i:i + len(clip)] += clip
    track = track / max(1, np.abs(track).max() / 0.98)
    wavfile.write(WORK / "track.wav", RATE, np.clip(np.floor(track * 32768.0), -32768, 32767).astype(np.int16))
    said = subprocess.run(["ffmpeg", "-hide_banner", "-i", WORK / "track.wav", "-af", LOUD + ":print_format=json",
                           "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    m = json.loads(said[said.rindex("{"):said.rindex("}") + 1])
    even = (f"{LOUD}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
            f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true"
            ",aresample=48000,pan=stereo|c0=c0|c1=c0")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", WORK / "track.wav", "-af", even, WORK / "voice.wav"], check=True)
    (WORK / "timeline.json").write_text(json.dumps(plan))
    print(f"sound: {plan['total']:.2f} s")
