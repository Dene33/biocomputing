import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

from draw import (
    A,
    B,
    BRK,
    BRKC,
    CACHE,
    CE,
    Canvas,
    EL,
    GREY,
    GROUPS,
    H,
    INK,
    LIV,
    LIVC,
    LIVT,
    MID,
    N,
    OH,
    OW,
    PALE,
    RARE,
    RULE,
    RUNS,
    Stage,
    TW,
    TWC,
    TWT,
    W,
    WEB_LINKS,
    WHITE,
    Y1,
    YEL,
    blend,
    flash,
    glow,
    kind,
    last,
    mix,
    nodes,
    org,
    organ1,
    organ2,
    pose,
    push_at,
    rgb,
    specks,
    turn,
    twin,
    wave,
    web,
)
from pace import FPS, ROOT, Clock, ease, layout

NUMBERS = {
    "6,000": "six thousand",
    "150": "a hundred and fifty",
    "19": "nineteen",
    "18": "eighteen",
    "16": "sixteen",
    "13": "thirteen",
    "12": "twelve",
    "39": "thirty-nine",
    "32": "thirty-two",
    "26": "twenty-six",
    "56 of 100": "fifty-six of a hundred",
    "60 of 100": "sixty of a hundred",
    "51": "fifty-one",
    "52": "fifty-two",
    "58": "fifty-eight",
    "6": "six",
}
CARD = {
    "title": "A digital twin of a brain organoid. What it is, why we built it, and how we tested it.",
    "card1": "Part one. The problem.",
    "card2": "Part two. Why it is hard.",
    "card3": "Part three. Inside the twin.",
    "card4": "Part four. Calibration.",
    "card5": "Part five. The experiments.",
}
PARTS = ["The basics", "1. The problem", "2. Why it is hard", "3. Inside the twin", "4. Calibration", "5. The experiments"]
SC = []


def scene(part, head, subs):
    def d(fn):
        SC.append(dict(part=part, head=head, subs=subs, draw=fn, name=fn.__name__))
        return fn

    return d


def card(part, sub):
    def fn(C, t):
        C.text(640, 330, PARTS[part], 80, 750, INK, "mm")
        C.text(640, 424, sub, 36, 480, GREY, "mm")

    SC.append(dict(part=None, head=None, subs=[], draw=fn, name=f"card{part}", full=True))


def title(C, t):
    org(C, 640, 240, 140, "twin", glow(t.r, 170, rate=0.3), elec=1)
    C.text(640, 480, "A digital twin of a brain organoid", 62, 750, INK, "mm")
    C.text(640, 554, "What it is, why we built it, and how we tested it", 32, 480, GREY, "mm")


SC.append(dict(part=None, head=None, subs=[], draw=title, name="title", full=True))


@scene(
    0,
    "What is a brain organoid?",
    [
        "A brain organoid is a tiny ball of living human brain cells.",
        "It sits on eight electrodes that listen to it and send pulses.",
    ],
)
def s_what(C, t):
    e = t.p(1, 0.6, 1)
    org(
        C,
        640,
        345,
        205,
        "liv",
        glow(t.r, 260, rate=0.18) * (1 if t.t > 3 else 0),
        260,
        elec=e,
        show=min(1, 0.03 + 0.97 * ease((t.t - 0.5) / 4)),
    )
    if e > 0.5:
        C.line([(640 + 1.5 * 0.48 * 205 + 16, 345), (925, 345)], INK, 3)
        C.text(938, 345, "electrode", 28, 650, INK, "lm")
    if t.t > 3 and e < 0.1:
        C.text(905, 250, "brain cell", 28, 650, LIV, "lm")
        C.line([(797, 297), (893, 254)], LIV, 3)


@scene(
    0,
    "How do you talk to it?",
    [
        "When a cell fires, we call it a spike.",
        "We send a pulse, and the organoid answers with spikes.",
        "With use, the links between cells get stronger or weaker: learning.",
    ],
)
def s_talk(C, t):
    if t.k == 0:
        u = t.s(0)
        x0, x1, y = 520, 1160, 420
        ph = (u - 1) / 2.2
        pts = []
        for i in range(400):
            a = i / 399
            if a > max(0, min(1, ph)):
                break
            v = 6 * math.sin(a * 37) + 4 * math.sin(a * 91)
            z = (a - 0.62) / 0.012
            v += 250 * math.exp(-z * z) - 46 * math.exp(-(((a - 0.66) / 0.02) ** 2))
            pts.append((x0 + (x1 - x0) * a, y - v))
        C.rect(490, 150, 700, 350, WHITE, 10)
        if len(pts) > 1:
            C.line(pts, LIV, 5)
        f = max(0, 1 - abs(ph - 0.64) / 0.14)
        C.dot(290, 330, 86, mix(LIVC, LIV, f), LIV, 5)
        C.arcs(385, 330, 4 * f, LIV, r0=10, step=16, w=6)
        if ph > 0.7:
            C.text(945, 190, "one spike", 30, 700, LIV, "lm")
        C.text(290, 450, "one cell", 26, 600, GREY, "mm")
        C.text(510, 476, "its voltage over time (sketch)", 22, 480, GREY, "lm")
    elif t.k == 1:
        u = (t.s(1) - 1) % 6 if t.s(1) > 1 else -1
        P = CE[260]
        fr = wave(P, 2, u - 0.25, 1.5) if u > 0 else None
        org(C, 350, 340, 190, "liv", fr, 260, elec=1, hot=[1 if i == 2 and 0 < u < 0.45 else 0 for i in range(8)])
        ex = 350 + EL[2][0] * 190
        if u > 0:
            C.arrow(ex - 150 + min(1, u / 0.2) * 20, 340, ex - 22, 340, YEL, 10, 26) if u < 0.6 else None
        C.rect(640, 150, 560, 350, WHITE, 10)
        C.text(664, 166, "what the electrodes hear", 24, 600, GREY)
        g = np.random.default_rng(5)
        for i in range(8):
            yy = 248 + i * 30
            C.line([(670, yy), (1170, yy)], RULE, 2)
            n = int(g.integers(2, 6))
            ts = np.sort(0.3 + g.gamma(2, 0.12, n) + 0.05 * i)
            for q in ts:
                if u > q:
                    xx = 720 + q * 230
                    C.line([(xx, yy - 10), (xx, yy + 10)], LIV, 4) if xx < 1165 else None
        if u > 0:
            C.line([(720, 238), (720, 476)], YEL, 5)
            C.text(720, 222, "pulse", 22, 700, "#9a7400", "mm")
        if u > 1.1:
            C.text(900, 222, "reply", 22, 700, LIV, "mm")
    else:
        u = t.s(2)
        w = 9 + 17 * ease((u - 1) / 1.5) - 22 * ease((u - 3.6) / 1.6)
        C.line([(420, 340), (860, 340)], LIVC, w)
        for x in (400, 880):
            C.dot(x, 340, 80, LIVT, LIV, 5)
        C.text(640, 250, "stronger" if 1.3 < u < 3.6 else "weaker" if u > 4 else "link", 38, 700, LIV, "mm")
        if u > 1:
            q = ((u - 1) * 0.9) % 1
            C.dot(490 + 300 * q, 340, 11, YEL, INK, 3)


GOAL = RUNS[("s1", 14, 3)]
FALLS = [RUNS[("s2", "coached", 11, i)] for i in range(5)]


def stage(name, w, h, dist, az=135, z=0.62, el=-10):
    if name not in CACHE:
        CACHE[name] = Stage(int(w * 1.5), int(h * 1.5), dist, az, el, z)
    return CACHE[name]


IDEAS = np.random.default_rng(11).uniform(0.35, 1.0, (12, 5)).cumsum(1)
IDEAS = (IDEAS - IDEAS[:, :1]) / (IDEAS[:, -1:] - IDEAS[:, :1])
GOOD = (6, 9)


def monitor(C, x, y, w, h):
    C.rect(x, y, w, h, INK, 14)
    C.rect(x + 12, y + 12, w - 24, h - 24, WHITE, 6)
    C.rect(x + w / 2 - 34, y + h, 68, 34, INK)
    C.rect(x + w / 2 - 90, y + h + 30, 180, 14, INK, 6)


STOPS = ((56, 530, "1. Digital twin", "in silico: inside the computer", TW), (644, 280, "2. Living organoid", "in the wet lab", LIV), (982, 242, "3. Robot", "the distant goal", INK))


def road(C, t, lit, tags=("", "", ""), twin=1.0, reply=None):
    for i, (x, w, head, sub, c) in enumerate(STOPS):
        on, m = lit[i], x + w / 2
        if i == 2:
            st = stage("road", w, 336, 2.5, z=0.62)
            shot = np.minimum(st.shot(pose(GOAL, 0.4)) * (255 / np.array(rgb(PALE))), 255)
            C.img((255 - (255 - shot) * (0.25 + 0.75 * on)).astype(np.uint8), x, 206)
            C.rect(x, 138, w, 68, WHITE, 12)
            C.rect(x, 170, w, 36, WHITE)
        else:
            C.rect(x, 138, w, 404, WHITE, 12)
        C.text(m, 163, head, 27, 740, mix(GREY, c, on), "mm")
        C.text(m, 191, sub, 21, 540, GREY, "mm")
        if tags[i]:
            C.text(m, 512, tags[i], 26, 700, "#b3261e" if tags[i] == "not ready yet" else c, "mm")
        if i < 2:
            C.arrow(x + w + 9, 340, x + w + 50, 340, mix("#b9bfc7", INK, min(lit[i], lit[i + 1])), 8, 22)
    x, w = STOPS[0][0], STOPS[0][1]
    if twin > 0:
        monitor(C, x + w / 2 - 135, 222, 270, 200)
        org(C, x + w / 2, 322, 78, "twin" if lit[0] > 0.5 else "off", glow(t.r, 170, rate=0.25) * lit[0], 170, elec=1, show=twin)
    live = glow(t.r, 170, rate=0.25) if reply is None else reply
    org(C, 784, 322, 92, "liv" if lit[1] > 0.5 else "off", live * lit[1], 170, elec=1)


def idea(C, x, y, i):
    C.rect(x - 28, y - 20, 56, 40, WHITE, 7, line=INK, lw=2.5)
    for q in IDEAS[i]:
        C.line([(x - 18 + 36 * q, y - 10), (x - 18 + 36 * q, y + 10)], YEL, 4)


def tile(i):
    return 70 + i % 4 * 128, 208 + i // 4 * 111


@scene(0, "Where we are heading", ["Our distant goal is an organoid that controls a robot."])
def s_dream(C, t):
    tt = 1.6 + 0.8 * t.r
    rob(C, GOAL, tt)
    i, p = last(GOAL, tt)
    hit = p is not None and 0.04 < tt - p[0] / 50 < 1.0
    C.dash(410, 350, 560, 350, INK, 5)
    org(C, 270, 350, 125, "liv", wave(CE[170], 2, (tt - p[0] / 50) * 2, 1.2) if hit else glow(t.r, 170, rate=0.1) * 0.5, 170, elec=1)
    C.text(270, 505, "organoid", 26, 650, LIV, "mm")
    C.note("Robot: Asimov 1, in a physics simulator. Pink arrow: a shove.", 1224, 556, "ra")


@scene(
    0,
    "Our first try",
    [
        "We began right there, with an early model of an organoid. The robot fell within seconds.",
        "A smarter decoder kept it standing, but about as often without the model.",
        "So neither our model nor living organoids were ready for this.",
    ],
)
def s_first(C, t):
    if t.k == 0:
        e = RUNS["early"]
        rob(C, e, max(0, t.r - 1.6) * 0.85)
        C.dash(430, 330, 560, 330, INK, 5)
        monitor(C, 110, 190, 310, 230)
        org(C, 265, 305, 90, "off", glow(t.r, 170, rate=0.5), 170, elec=1)
        C.text(265, 497, "early model", 26, 650, GREY, "mm")
        C.note(f"All {len(N['first'])} tries fell, after {np.mean(N['first']):.1f} seconds on average. Shown: one of those controllers, run again for this film.", 1224, 556, "ra")
    elif t.k == 1:
        for i, (l, n, c, y) in enumerate((("With the model", N["dec"][0], INK, 150), ("Without the model", N["dec"][1], MID, 346))):
            g = ease((t.r - t.vs[1] - (0.12 + 0.5 * i) * (t.ve[1] - t.vs[1])) / 0.4)
            if g <= 0:
                continue
            C.rect(56, y, 1168, 180, WHITE, 12)
            C.text(84, y + 36, l, 29, 700, INK, "lm")
            if i == 0:
                org(C, 140, y + 112, 48, "off", glow(t.r, 110, rate=0.5), 110)
            else:
                C.dot(140, y + 112, 48, None, "#c3c9d1", 3)
                C.cross(140, y + 112, 34, "#b3261e", 6)
            C.arrow(204, y + 112, 262, y + 112, INK if i == 0 else MID, 6, 18)
            C.rect(276, y + 78, 158, 68, PALE, 10, line=INK, lw=3)
            C.text(355, y + 112, "decoder", 27, 650, INK, "mm")
            C.arrow(448, y + 112, 506, y + 112, INK, 6, 18)
            for k in range(20):
                C.dot(552 + k % 10 * 42, y + 88 + k // 10 * 46, 15, c if k < n * g else WHITE, c if k < n * g else RULE, 3)
            C.text(986, y + 110, f"{n * g:.0f}", 72, 780, c, "lm")
            C.text(1078, y + 98, "of 20", 24, 650, INK, "lm")
            C.text(1078, y + 126, "stood", 24, 520, GREY, "lm")
        C.note("Decoder: a trained program that turns signals into movements.", 640, 552, "ma")
    else:
        off = [ease((t.r - t.vs[2] - f * (t.ve[2] - t.vs[2])) / 0.35) for f in (0.2, 0.55)]
        road(C, t, (1 - off[0], 1 - off[1], 1), ["not ready yet" if o > 0.5 else "" for o in off] + [""])


@scene(
    0,
    "One step back",
    [
        "So we took a step back and built a better model: a digital twin.",
        "The early models are now our baseline: what the twin has to beat.",
    ],
)
def s_step(C, t):
    C.rect(56, 138, 372, 404, WHITE, 12)
    C.text(242, 174, "Early models", 32, 720, GREY, "mm")
    storm = max(0.0, 1 - ((t.r + 0.6) % 1.55) / 0.5)
    org(C, 242, 330, 106, "off", np.maximum(storm, 0.7 * glow(t.r, 170, rate=0.3)), 170, elec=1)
    u = t.p(0, 0.5, 1.4)
    for i in range(6):
        a = ease(u * 7 - i)
        if a > 0:
            x, y = 478 + 56 * i, 404 - 24 * i
            C.rect(x, y, 46, 12, mix(MID, TW, (i + 1) / 6), 5, o=255 * a)
    C.text(640, 222, "research and", 26, 650, INK, "mm", o=255 * min(1, 2 * u))
    C.text(640, 254, "development", 26, 650, INK, "mm", o=255 * min(1, 2 * u))
    C.text(640, 452, "over 100 recorded", 23, 540, GREY, "mm", o=255 * min(1, 2 * u))
    C.text(640, 480, "experiments", 23, 540, GREY, "mm", o=255 * min(1, 2 * u))
    C.rect(852, 138, 372, 404, WHITE, 12)
    v = t.p(0, 2.0, 0.8)
    C.text(1038, 174, "Digital twin", 32, 720, mix(GREY, TW, v), "mm")
    monitor(C, 893, 214, 290, 214)
    if v > 0:
        org(C, 1038, 321, 86, "twin", glow(t.r, 170, rate=0.25), 170, elec=1 if v >= 1 else 0, show=v)
        C.text(1038, 510, "a working copy of an organoid", 23, 600, TW, "mm", o=255 * v)
    if t.k == 1:
        g = t.p(1, 0.6, 0.4)
        C.rect(142, 484, 200, 46, GREY, 23, o=255 * g)
        C.text(242, 507, "our baseline", 26, 700, WHITE, "mm", o=255 * g)
    C.note("The twin is biophysical: it simulates cells, the links between them and their electrical signals.", 640, 552, "ma")


@scene(
    0,
    "Our goal: test ideas on the twin first",
    [
        "On the twin we can run many experiments quickly, before going into the wet lab.",
        "Only the best ideas then move on to living organoids, and one day to the robot.",
    ],
)
def s_goal(C, t):
    s, go = t.s(0) if t.k == 0 else 99, t.s(1) if t.k == 1 else 0
    far = ease((t.r - t.vs[1] - 0.72 * (t.ve[1] - t.vs[1])) / 0.5)
    reply = wave(CE[170], 2, (go - 1.8) % 2.2, 1.2) if go > 1.8 else 0 * CE[170][:, 0]
    road(C, t, (1, t.p(1, 0.4, 0.8) if t.k == 1 else 0, far), twin=0, reply=reply)
    for i in range(12):
        x, y = tile(i)
        done = max(0, min(1, (s - 0.5 - 0.2 * i) / 1.8))
        good = i in GOOD
        C.rect(x, y, 118, 101, TWT if done >= 1 and good else PALE, 9, line=TW if done >= 1 and good else None)
        run = glow(t.r * 2.2 + i, 110, seed=i, rate=0.5) if 0 < done < 1 else None
        org(C, x + 32, y + 50, 25, "off" if done >= 1 and not good else "twin", run, 110)
        if not (good and go > 0.4):
            idea(C, x + 85, y + 32, i)
        if done >= 1:
            (C.tick if good else C.cross)(x + 85, y + 75, 15, TW if good else MID, 5)
        elif done > 0:
            C.rect(x + 59, y + 71, 52, 8, RULE, 4)
            C.rect(x + 59, y + 71, max(8, 52 * done), 8, TW, 4)
    if go > 0.4:
        u = t.p(1, 0.4, 1.2)
        for j, i in enumerate(GOOD):
            x, y = tile(i)
            idea(C, x + 85 + (746 + 76 * j - x - 85) * u, y + 32 + (478 - y - 32) * u, i)
    C.note("Sketch. For scale: the five experiments in this film took under four days of graphics-card time.", 640, 552, "ma")


card(1, "What was missing")


@scene(
    1,
    "Why not start in the wet lab?",
    [
        "We have no living organoid, and real ones change every day.",
        "We can copy a twin, reset it and watch every cell. With living tissue, we can't.",
    ],
)
def s_need(C, t):
    if t.k == 0:
        for i in range(4):
            a = ease((t.t - 0.8 - i * 0.8) / 0.5)
            if a <= 0:
                continue
            x = 200 + i * 293
            org(C, x, 330, 108, "liv", glow(t.r + i, 170, seed=i, rate=[0.12, 0.5, 0.22, 0.05][i]), 170, elec=1)
            C.text(x, 480, f"Day {i + 1}", 30, 700, INK, "mm")
        C.note("Sketch.", 640, 540, "ma")
        return
    s, living = t.s(1), t.p(1, 3.5, 0.4)
    for i, (head, no) in enumerate((("Copy it", "no two are the same"), ("Reset it", "no way back"), ("Watch every cell", "most cells stay hidden"))):
        u = s - 0.3 - 0.95 * i
        if u <= 0:
            continue
        x = 56 + i * 396
        m = x + 188
        C.rect(x, 138, 376, 404, WHITE, 12)
        C.text(m, 174, head, 32, 720, TW, "mm")
        if i == 0:
            fire = glow(t.r, 110, rate=0.5)
            e = ease((u - 0.3) / 0.7)
            for q in (-1, 0, 1):
                org(C, m + q * 118 * e, 320, 52, "twin", fire, 110)
        elif i == 1:
            back = ease((u - 1.3) / 0.5)
            grown = [4 + 12 * ease(u / 0.9) * (1 - back) * ((k * 7) % 5) / 4 for k in range(len(WEB_LINKS))]
            C.dot(m, 320, 96, TWT, TW, 3)
            web(C, m, 320, 92, TW, width=grown)
            nodes(C, m, 320, 92, WHITE, size=9)
            if back > 0:
                C.d.arc([(m - 116) * 3, 204 * 3, (m + 116) * 3, 436 * 3], -60 - 240 * back, -60, fill=rgb(INK) + (255,), width=18)
                h = math.radians(-60 - 240 * back)
                px, py = m + 113 * math.cos(h), 320 + 113 * math.sin(h)
                C.arrow(px - 2 * math.sin(h), py + 2 * math.cos(h), px + 26 * math.sin(h), py - 26 * math.cos(h), INK, 6, 26)
        else:
            org(C, m, 320, 104, "twin", glow(t.r, 260, rate=0.7), 260)
        if living > 0:
            C.line([(x + 24, 462), (x + 352, 462)], RULE, 2, o=255 * living, cap=False)
            C.text(m, 484, "living tissue", 21, 650, LIV, "mm", o=255 * living)
            C.text(m, 514, no, 26, 650, INK, "mm", o=255 * living)
    C.note("Sketch.", 640, 552, "ma")


@scene(
    1,
    "What was missing",
    [
        "FinalSpark shared recordings of its living organoids for our research.",
        "One earlier model copied an organoid's quiet firing.",
        "We found none that also answers pulses and changes with use.",
    ],
)
def s_gap(C, t):
    if t.k == 0:
        org(C, 290, 335, 150, "liv", glow(t.r, 170, rate=0.3), 170, elec=1)
        C.arrow(480, 335, 590, 335, INK, 9, 28)
        C.rect(630, 170, 540, 330, WHITE, 10)
        u = ease((t.t - 1) / 3.5)
        g = np.random.default_rng(8)
        for i in range(8):
            yy = 200 + i * 38
            C.line([(655, yy), (1145, yy)], RULE, 2)
            for q in np.sort(g.uniform(0, 1, g.integers(6, 16))):
                if q < u:
                    C.line([(655 + 490 * q, yy - 11), (655 + 490 * q, yy + 11)], LIV, 4)
        C.note(
            "Drawing only. The recordings are confidential, so this film shows just summary numbers from them.",
            640,
            540,
            "ma",
        )
    else:
        C.rect(170, 150, 940, 350, WHITE, 12)
        C.text(720, 186, "Earlier model", 28, 650, GREY, "mm")
        C.text(970, 186, "What we need", 28, 650, TW, "mm")
        for i, (l, a) in enumerate((("Matches the quiet firing", 1), ("Answers pulses", 0), ("Changes with use", 0))):
            y = 258 + i * 84
            C.line([(200, y - 42), (1080, y - 42)], RULE, 2, cap=False)
            C.text(204, y, l, 32, 650, INK, "lm")
            if a and t.s(1) > 1:
                C.tick(720, y, 26, GREY, 7)
            if not a and t.k == 2 and t.s(2) > 1 + 0.5 * i - 0.5:
                C.cross(720, y, 24, "#b3261e", 7)
            if t.k == 2 and t.s(2) > 2.6:
                C.tick(970, y, 26, TW, 7)
        C.note(
            "Earlier model: Sethi, Faraz and Wong-Lin 2026, arXiv 2605.25224. We made a short search, not a full review.",
            640,
            540,
            "ma",
        )


card(2, "Four things that went wrong first")


@scene(2, "Most of it is hidden", ["Eight electrodes hear only some of the thousands of cells."])
def s_hidden(C, t):
    P = CE[900]
    cx, cy, r = 470, 342, 214
    u = t.p(0, 1.2, 1.2)
    C.dot(cx, cy, r, LIVT, LIV, 3)
    D = np.min(np.hypot(P[:, None, 0] - EL[None, :, 0], P[:, None, 1] - EL[None, :, 1]), 1)
    f = glow(t.r, 900, rate=0.35)
    for i in range(900):
        near = D[i] < 0.115
        C.dot(
            cx + P[i, 0] * r,
            cy + P[i, 1] * r,
            3.4,
            mix(LIVC, LIV, f[i]) if near else mix(mix(LIVC, LIV, f[i]), "#d9dde2", u),
        )
    for x, y in EL:
        C.dot(cx + x * r, cy + y * r, 0.115 * r, None, INK, 3)
        C.dot(cx + x * r, cy + y * r, 5, INK)
    if u > 0.5:
        C.dot(790, 285, 13, LIV)
        C.text(820, 285, "heard by an electrode", 30, 650, INK, "lm")
        C.dot(790, 345, 13, "#cfd4da")
        C.text(820, 345, "never heard", 30, 650, GREY, "lm")
        C.text(790, 410, "Nobody can see how they are wired.", 26, 500, GREY, "lm")


@scene(
    2,
    "Our early models fired wrongly",
    [
        "Real organoids burst about once a minute. Our early model: 39 times.",
        "A weak pulse also set off everything, far too often.",
    ],
)
def s_wrong(C, t):
    if t.k == 0:
        u = max(0, min(1, (t.t - 1) / 5))
        for y, l, n, lab, c, txt in (
            (235, "Real organoids", 0.85, "0.85", LIV, ""),
            (415, "Early model", 39, "39", GREY, ""),
        ):
            C.text(56, y - 30, l, 30, 700, c, "lm")
            C.rect(56, y, 930, 56, WHITE, 6)
            for i in range(max(1, int(round(n)))):
                q = (i + 0.5) / max(1, round(n))
                if q <= u:
                    C.rect(56 + 930 * q - 5, y + 6, 10, 44, c, 3)
            if u > 0.02:
                C.line([(56 + 930 * u, y - 6), (56 + 930 * u, y + 62)], INK, 3)
            C.text(1020, y + 28, lab, 64, 750, c, "lm")
        C.text(1020, 185, "bursts a minute", 24, 600, GREY, "lm")
        C.note(
            "A burst is many cells firing together. One minute, sped up. Counts are measured; the even spacing is drawn."
        )
    else:
        g = np.random.default_rng(2).permutation(100)
        e = t.p(1, 1, 2)
        for x, l, n, c in (
            (190, "Real organoids", round(N["feat"]["small_all8"]["median"] * 100), LIV),
            (700, "Early model", round(N["early_score"]["small_all8"]["value"] * 100 + 0.01), GREY),
        ):
            on = set(g[: int(n * e)].tolist())
            for i in range(100):
                C.dot(x + (i % 10) * 28, 205 + (i // 10) * 32, 10.5, c if i in on else WHITE, c if i in on else RULE, 2)
            C.text(x + 300, 300, f"{int(n * e)}", 76, 750, c, "lm")
            C.text(x + 300, 356, "of 100", 28, 600, GREY, "lm")
            C.text(x - 12, 160, l, 30, 700, c, "lm")
        C.note("Dark dots: weak pulses that set off the whole organoid. Measured on our second early model.")


def axes(C, x, y, w, h):
    C.rect(x, y, w, h, WHITE, 6)
    C.line([(x, y + h), (x + w, y + h)], INK, 3, cap=False)


@scene(
    2,
    "Learning made it run away",
    [
        "Then we let its links change with use, as in a brain.",
        "Within two minutes it fired almost seven times too much.",
    ],
)
def s_run(C, t):
    x, y, w, h = 130, 150, 820, 380
    axes(C, x, y, w, h)
    u = max(0, min(1, (t.r - 0.7) / (t.D - 2.0)))
    X = lambda i: x + w * (i + 1) / 12
    Yv = lambda v: y + h - h * v / 52
    for v in (0, 20, 40):
        C.text(x - 14, Yv(v), str(v), 24, 500, GREY, "rm")
        C.line([(x, Yv(v)), (x + w, Yv(v))], RULE, 2, cap=False) if v else None
    for m, l in ((6, "1 min"), (12, "2 min")):
        C.text(x + w * m / 12, y + h + 22, l, 24, 500, GREY, "mm")
    C.text(x + 14, y + 12, "spikes a second, per electrode", 24, 550, GREY)
    n = u * 11
    for v, c, l in ((N["run_off"], MID, "learning off"), (N["run_on"], "#b3261e", "learning on")):
        p = [(X(i), Yv(v[i])) for i in range(int(n) + 1)]
        f = n - int(n)
        if f > 0:
            i = int(n)
            p.append((X(i + f), Yv(v[i] + (v[i + 1] - v[i]) * f)))
        if len(p) > 1:
            C.line(p, c, 7)
        C.dot(*p[-1], 10, c)
        C.text(
            x + w + 24 if u >= 1 else p[-1][0] + 20,
            p[-1][1] + (-2 if u >= 1 else (-22 if v is N["run_on"] else -20)),
            l,
            28,
            700,
            c,
            "lm",
        )


@scene(
    2,
    "One signal took over",
    ["Two signals should stay on two separate paths.", "With learning on, signal A took over both."],
)
def s_take(C, t):
    u = t.p(1, 1, 2) if t.k == 1 else 0
    g0, g1 = np.maximum(N["gain_off"], 0), np.maximum(N["gain_on"], 0)
    g = g0 + (g1 - g0) * u
    X0, X1 = 330, 860
    ys = (240, 440)
    col = (RARE, "#5b6470")
    for o in range(2):
        for i in range(2):
            if g[o][i] > 0.3:
                C.line([(X0, ys[i]), (X1, ys[o])], col[i], 3 + g[o][i] * 1.5, o=255)
    for i in range(2):
        C.dot(X0, ys[i], 46, WHITE, col[i], 6)
        C.text(X0, ys[i], "AB"[i], 44, 750, col[i], "mm")
        C.text(X0 - 70, ys[i], f"signal {'AB'[i]}", 28, 650, col[i], "rm")
        C.rect(X1, ys[i] - 44, 88, 88, WHITE, 10, line=INK, lw=4)
        C.text(X1 + 44, ys[i], str(i + 1), 40, 750, INK, "mm")
    if u >= 1:
        C.text(X1 + 112, ys[0], f"{g1[0][0]:.0f} spikes from A", 28, 700, RARE, "lm")
        C.text(X1 + 112, 424, f"{g1[1][0]:.0f} spikes from A", 28, 700, RARE, "lm")
        C.text(X1 + 112, 462, f"{g1[1][1]:.0f} from B", 28, 700, col[1], "lm")
    C.text(
        595,
        170,
        "learning off" if u < 0.05 else "learning on, after 2 minutes",
        28,
        700,
        GREY if u < 0.05 else "#b3261e",
        "mm",
    )
    C.note("Line width shows the saved reply size.")


def lif():
    dt = 0.5
    v = -70.0
    w = 0.0
    V_ = []
    g = np.random.default_rng(4)
    sp = []
    for i in range(1700):
        I = (i - 420) * 0.075 if 420 < i < 740 else 24.0 if i >= 740 else 0
        v += dt * (-(v + 70) + I - w) / 11 + g.normal(0, 0.07)
        w *= math.exp(-dt / 420)
        if v > -52:
            V_.append(18.0)
            v = -67.0
            w += 0.85
            sp.append(i)
        else:
            V_.append(v)
    return np.array(V_), sp


card(3, "Four layers, built on the physics of real cells")


HOLDS, HEARD = 14, 50 * math.sqrt((98 / 30) ** (2 / 3) - 1)


@scene(
    3,
    "Layer 1: the network",
    [
        "The twin is a dome of 6,000 model cells, in three groups.",
        "Each cell links to about 150 others, almost all in its own group.",
    ],
)
def s_net(C, t):
    z = twin()
    X, Y, near = turn(z["pos"], 660, 338, 0.8, 0.6 + 0.16 * t.r)
    order, g = near.argsort(), z["cluster"]
    lit = np.array([rgb(GROUPS[k]) for k in g])
    if t.k == 0:
        shown = order[z["pos"][order, 2] <= 262 * ease(t.t / 1.6)]
        u = np.clip((t.s(0) - 2.6 - 0.55 * g) / 0.5, 0, 1)
        specks(C, X, Y, blend(np.tile(rgb("#9fb3b8"), (len(g), 1)), lit, u), 2.8 + near / 360, shown)
        a = ease((t.t - 1.4) / 0.6)
        if a > 0:
            C.line([(300, 532), (1020, 532)], MID, 3, o=254 * a, cap=False)
            for x in (300, 1020):
                C.line([(x, 522), (x, 542)], MID, 3, o=254 * a, cap=False)
            C.text(1036, 532, "0.9 mm", 26, 650, GREY, "lm", o=255 * a)
    else:
        me = CACHE.setdefault("hub", hub(z))
        specks(C, X, Y, blend(np.tile(rgb("#d3dadd"), (len(g), 1)), lit, np.full(len(g), 0.22)), 2.6 + near / 400, order)
        to = z["post"][z["pre"] == me].astype(int)
        far = np.hypot(*(z["pos"][to] - z["pos"][me])[:, :2].T)
        u = np.clip((t.s(1) - 0.7 - far / 260) / 0.7, 0, 1)
        for k, q in zip(to, u):
            if q > 0:
                out = g[k] != g[me]
                x, y = X[me] + (X[k] - X[me]) * q, Y[me] + (Y[k] - Y[me]) * q
                C.line([(X[me], Y[me]), (x, y)], RARE if out else TW, 3.4 if out else 1.6, cap=False)
                if q >= 1:
                    C.dot(X[k], Y[k], 6.5 if out else 4.6, RARE if out else TW)
        C.dot(X[me], Y[me], 12, YEL, INK, 3)
        if t.s(1) > 2.6:
            C.text(56, 150, f"{len(to)} links from one cell", 30, 700, TW, "lm")
            C.text(56, 188, f"{int((g[to] != g[me]).sum())} to another group", 26, 650, RARE, "lm")
    C.note(
        "The model's own cell positions. On its electrodes, a real organoid also settles into a dome."
        if t.k == 0
        else "One cell of the model, with its own links."
    )


def hub(z):
    n = np.bincount(z["pre"], minlength=len(z["pos"]))
    away = np.bincount(z["pre"][z["cluster"][z["pre"]] != z["cluster"][z["post"]]], minlength=len(n))
    ok = np.flatnonzero((np.abs(n - 150) <= 4) & (away == 1) & z["exc"] & (z["pos"][:, 2] > 130))
    return int(ok[np.hypot(*z["pos"][ok, :2].T).argmin()])


def neighbours(C, cx, cy, brake, s):
    q = max(0, s) % 1.9
    out, hit = min(1, q / 0.55), ease((q - 0.5) / 0.15) * (1 - ease((q - 1.2) / 0.5))
    main = BRK if brake else TW
    for i in range(6):
        a = i * math.pi / 3 + 0.5
        x, y = cx + 150 * math.cos(a), cy + 104 * math.sin(a)
        C.line([(cx, cy), (x, y)], BRKC if brake else TWC, 6)
        if 0 < q < 0.55:
            C.dot(cx + (x - cx) * out, cy + (y - cy) * out, 9, main)
        on = (1 - 0.9 * hit) if brake else hit
        C.dot(x, y, 25 * (1 + 0.12 * on), mix(WHITE, YEL, on), INK, 3)
    C.dot(cx, cy, 40, main, INK, 4)
    C.arcs(cx + 34, cy - 30, 2 * (1 - q / 0.3) if q < 0.3 else 0, main, r0=14, step=12, w=5)


@scene(
    3,
    "Layer 2: the cells",
    [
        "Four in five cells are drivers: they make others fire. One in five is a brake.",
        "Each cell charges up, fires, then needs a rest.",
        "Some drivers can stay switched on for a while. That makes long bursts.",
    ],
)
def s_cell(C, t):
    if t.k == 0:
        for x, brake, a, b in ((330, 0, "Driver cell", "4 of 5: makes others fire"), (950, 1, "Brake cell", "1 of 5: holds others back")):
            if brake and t.r < t.vs[0] + 0.62 * (t.ve[0] - t.vs[0]):
                continue
            C.rect(x - 270, 128, 540, 412, WHITE, 12)
            C.text(x, 162, a, 34, 750, BRK if brake else TW, "mm")
            neighbours(C, x, 340, brake, t.u - 0.4 if not brake else t.r - t.vs[0] - 0.62 * (t.ve[0] - t.vs[0]))
            C.text(x, 508, b, 28, 600, INK, "mm")
        C.note("Yellow: active. Scientists call the two kinds excitatory and inhibitory.")
    elif t.k == 1:
        v, sp = CACHE.setdefault("lif", lif())
        n = int(max(0, min(1, (t.s(1) - 0.5) / 3.6)) * len(v))
        x, y, w, h = 360, 140, 830, 380
        C.rect(x, y, w, h, WHITE, 8)
        X = lambda i: x + 20 + (w - 40) * i / len(v)
        Yv = lambda a: y + h - 30 - (a + 74) / 92 * (h - 110)
        if n > 2:
            C.line([(X(i), Yv(v[i])) for i in range(0, n)], TW, 4)
        f = max(0, 1 - min([n - s for s in sp if s <= n] or [999]) / 40)
        C.dot(200, 330, 92, mix(TWC, TW, f), TW, 5)
        C.arcs(300, 330, 3 * f, TW, r0=8, step=15, w=6)
        if n > sp[0] * 0.75:
            C.text(X(sp[0]) - 22, Yv(-48), "charges up", 26, 650, INK, "rm")
        if n > sp[0]:
            C.text(X(sp[0]) - 14, Yv(12), "fires", 26, 650, INK, "rm")
        if n > sp[4]:
            C.text(X(len(v)) - 6, y + 30, "then needs longer and longer rests", 26, 650, INK, "rm")
        C.note("Sketch of one cell.", 360, 540)
    else:
        z = twin()
        a, b, step = 61000, 68600, 8
        v = z["volts"][int(a * 2) : int(b * 2), HOLDS].astype(float)
        on = np.flatnonzero(z["held"][int(a * 2) : int(b * 2), HOLDS] > 0.5) / 2 + a
        ts = z["t"][z["cell"] == z["watch"][HOLDS]]
        x, y, w, h = 90, 140, 1100, 380
        C.rect(x, y, w, h, WHITE, 8)
        u = max(0, min(1, (t.s(2) - 0.3) / 4.2))
        X = lambda q: x + 20 + (w - 40) * (q - a) / (b - a)
        Yv = lambda q: y + h - 24 - (q + 82) / 92 * (h - 80)
        end = a + u * (b - a)
        if end > on[0]:
            C.rect(X(on[0]), y + 8, X(min(end, on[-1])) - X(on[0]), h - 16, "#fdf1cc", 4)
        n = int(u * len(v)) // step
        if n > 2:
            C.line([(X(a + i * step / 2), Yv(v[i * step : (i + 1) * step].mean())) for i in range(n)], TW, 2.5, cap=False)
        for q in ts[(ts >= a) & (ts < end)]:
            C.line([(X(q), Yv(-54)), (X(q), Yv(4))], TW, 2.5, cap=False)
        if end > on[-1]:
            C.text(X(on[-1]) + 16, y + 40, f"switched on for {(on[-1] - on[0]) / 1000:.1f} s", 28, 700, INK, "lm")
        if u > 0.75:
            C.text(X(66300), Yv(-52), "then a long rest", 28, 700, INK, "lm")
        C.note("Voltage of one cell in the model. One in four drivers can do this.", 90, 540)


@scene(
    3,
    "Layer 3: the electrodes",
    ["Each electrode hears only the cells close to it.", "Its pulse sets off fibres that pass nearby, even from cells far away."],
)
def s_elec(C, t):
    z = twin()
    S, y0 = 1.2, 470
    P, E = z["pos"], z["spots"]
    X, Y = 640 + S * P[:, 0], y0 - S * P[:, 2]
    slab = np.abs(P[:, 1]) < 75
    row = [2, 3, 4, 5]
    near = np.min([np.linalg.norm(P - E[e], axis=1) for e in row], 0) < HEARD
    if t.k == 0:
        u = ease((t.s(0) - 1.0) / 0.8)
        f = flash(60500 + 1000 * t.r)
        c = blend(np.tile(rgb("#c3d3d6"), (len(P), 1)), np.tile(rgb(TW), (len(P), 1)), near * np.maximum(0.55 * u, f))
        for e in row:
            C.d.pieslice(((640 + S * E[e][0] - S * HEARD * u) * 3, (y0 - S * HEARD * u) * 3, (640 + S * E[e][0] + S * HEARD * u) * 3, (y0 + S * HEARD * u) * 3), 180, 360, fill=rgb("#fbe7a6") + (255,))
        specks(C, X, Y, c, 4.2, np.flatnonzero(slab))
        if t.s(0) > 2.0:
            x = 640 + S * E[5][0]
            C.line([(x + 24, y0 - 62), (x + 104, y0 - 186)], INK, 3)
            C.text(x + 120, y0 - 238, "hears this far:", 26, 650, INK, "mm")
            C.text(x + 120, y0 - 206, f"{HEARD / 1000:.2f} mm", 26, 700, INK, "mm")
        C.note("Side view of a slice through the model.")
    else:
        e, s = 4, t.s(1)
        lit, to = z[f"lit{e}"].T
        specks(C, X, Y, [rgb("#d6e1e3")] * len(P), 3.6, np.flatnonzero(slab))
        ex = 640 + S * E[e][0]
        if 0.7 < s:
            q = min(1, (s - 0.7) / 0.35)
            C.dot(ex, y0, 20 + 26 * q, None, YEL, 6, o=255 * (1 - q * 0.6))
            u = ease((s - 1.0) / 0.5)
            for k, m in zip(lit, to):
                C.line([(X[k], Y[k]), (X[m], Y[m])], mix("#d6e1e3", "#e0a800", u), 2.2, cap=False)
            u = ease((s - 1.7) / 0.8)
            for k in lit:
                C.dot(X[k], Y[k], 4 + 4.5 * u, mix("#8fc4c9", TW, u), WHITE if u > 0.5 else None, 1.5)
            if s > 2.6:
                C.text(56, 150, f"{len(lit)} cells set off by one pulse", 30, 700, TW, "lm")
        C.note("One pulse in the model. Lines: fibres that pass the electrode. Dots: the cells they come from.")
    C.line([(120, y0 + 16), (1160, y0 + 16)], INK, 5)
    for i in row:
        C.rect(640 + S * E[i][0] - 17, y0 + 2, 34, 14, YEL if t.k and i == 4 and t.s(1) > 0.7 else WHITE, 3, line=INK)
    C.text(120, y0 + 42, "electrodes", 24, 600, GREY, "lm")


@scene(
    3,
    "Layer 4: learning",
    ["Links that are used a lot now get weaker, not stronger.", "A slow brake keeps the whole organoid balanced."],
)
def s_rule(C, t):
    if t.k == 0:
        w = 30 - 23 * t.p(0, 1.2, 4)
        C.line([(420, 320), (860, 320)], TWC, w)
        for x in (400, 880):
            C.dot(x, 320, 80, TWT, TW, 5)
        if t.t > 1:
            for j in range(3):
                q = ((t.t - 1) * 0.8 + j / 3) % 1
                C.dot(490 + 300 * q, 320, 11, YEL, INK, 3)
        C.text(640, 220, "used again and again", 30, 650, TW, "mm")
        C.note("Such a reversed rule was measured in adult human brain tissue (Verhoog et al. 2013).", 640, 500, "ma")
    else:
        s = t.s(1)
        a = 1.05 * math.exp(-max(0, s - 1.4) / 1.1) * ease((s - 0.6) / 0.6) * math.cos(max(0, s - 1.4) * 1.2)
        cx, cy, r = 640, 440, 250
        for i in range(61):
            th = math.pi * (1 - i / 60)
            q = abs(i - 30) / 30
            C.dot(
                cx + r * math.cos(th), cy - r * math.sin(th), 12, TW if q < 0.3 else "#d9dde2" if q < 0.7 else "#e6b8b3"
            )
        th = math.pi / 2 - a
        C.line([(cx, cy), (cx + (r - 46) * math.cos(th), cy - (r - 46) * math.sin(th))], INK, 9)
        C.dot(cx, cy, 18, INK)
        C.text(cx - r - 30, cy, "too quiet", 28, 650, GREY, "rm")
        C.text(cx + r + 30, cy, "too active", 28, 650, GREY, "lm")
        C.text(cx, cy - r - 34, "in balance", 28, 700, TW, "mm")
        C.note("Sketch.", 640, 500, "ma")


@scene(3, "Put together", ["Put together: one burst in the twin, spreading from one group to the next."])
def s_whole(C, t):
    z = twin()
    a, b = 60000, 66000
    now = a + (b - a) * min(1, t.r / (t.D - 0.5))
    X, Y, near = turn(z["pos"], 390, 366, 0.64, 0.6 + 0.1 * t.r, 0.6)
    f, g = flash(now), z["cluster"]
    pale, lit = (np.array([rgb(mix(PALE, GROUPS[k], q)) for k in g]) for q in (0.32, 1))
    specks(C, X, Y, blend(pale, lit, f), 2.3 + near / 480 + 3.2 * f, near.argsort())
    C.text(390, 150, "all 6,000 cells", 28, 700, TW, "mm")
    x, y, w = 800, 176, 420
    C.text(x + w / 2, 150, "what the 8 electrodes hear", 28, 700, TW, "mm")
    C.rect(x - 12, y, w + 24, 8 * 42 + 12, WHITE, 8)
    m = (z["heard_t"] >= a) & (z["heard_t"] < now)
    for q, e in zip(z["heard_t"][m], z["heard_ch"][m]):
        C.line([(x + w * (q - a) / (b - a), y + 11 + int(e) * 42), (x + w * (q - a) / (b - a), y + 45 + int(e) * 42)], TW, 2.2, cap=False)
    C.line([(x + w * (now - a) / (b - a), y + 4), (x + w * (now - a) / (b - a), y + 344)], INK, 2)
    C.note(f"Recorded from the model with learning off, shown at about real speed. {(now - a) / 1000:.1f} s")


card(4, "Does it behave like a real organoid?")
KINDS = {
    "On its own": "rate_hz bursts_min burst_ms rise_ms join_ms burst_hz within between local_share".split(),
    "Set off by a pulse": "small_all8 large_all8 trend single".split(),
    "Size of the reply": "same_fast same_slow other_fast other_slow rest_ratio wires".split(),
}
BAD = "#b3261e"


@scene(
    4,
    "What is calibration?",
    [
        "Calibration means tuning a model until it behaves like the real thing.",
        "We compared 19 measurements with recordings of real organoids.",
    ],
)
def s_cal(C, t):
    if t.k == 0:
        u = t.p(0, 1.4, 2.6)
        for i, (p, q) in enumerate(((0.2, 0.62), (0.85, 0.4), (0.3, 0.75))):
            y = 220 + i * 110
            C.line([(80, y), (420, y)], TWC, 8)
            C.dot(80 + 340 * (p + (q - p) * ease(t.s(0) / 1.3 - 0.8 - 0.45 * i)), y, 22, TW, WHITE, 4)
        C.text(250, 158, "settings", 28, 700, TW, "mm")
        x0, w, y0, h = 520, 690, 480, 280
        C.rect(x0 - 20, 130, w + 40, 396, WHITE, 10)
        g = np.linspace(0, 1, 90)
        real = 0.15 + 0.75 * np.exp(-(((g - 0.5) / 0.13) ** 2))
        off = 0.55 + 0.32 * np.sin(g * 34)
        C.line([(x0 + w * a, y0 - h * b) for a, b in zip(g, real)], LIVC, 34)
        C.line([(x0 + w * a, y0 - h * (b * u + c * (1 - u))) for a, b, c in zip(g, real, off)], TW, 6)
        C.text(x0 + 10, 160, "real organoids", 28, 700, LIV, "lm")
        C.text(x0 + w - 10, 160, "model", 28, 700, TW, "rm")
        C.note("Sketch.")
        return
    for j, (name, rows) in enumerate(KINDS.items()):
        a = ease((t.s(1) - 0.5 - 0.95 * j) / 0.4)
        if a <= 0:
            continue
        x, w = 56 + j * 396, 376
        C.rect(x, 128, w, 412, WHITE, 12)
        C.text(x + w / 2, 166, name, 32, 750, INK, "mm")
        C.text(x + w / 2, 440, f"{len(rows)}", 54, 780, TW, "mm")
        C.text(x + w / 2, 482, "measurements", 24, 600, TW, "mm")
        ask = ("how often it fires, how bursts look", "does everything fire at once?", "how strong, and does it stay local?")[j]
        C.text(x + w / 2, 516, ask, 21, 520, GREY, "mm")
        cx = x + w / 2
        if j == 0:
            r = np.random.default_rng(4)
            for e in range(6):
                for q in np.r_[r.uniform(0, 300, 7), r.normal(190, 13, 11 if e % 3 else 5)]:
                    C.line([(x + 38 + q, 206 + e * 30), (x + 38 + q, 226 + e * 30)], TW, 3, cap=False)
        elif j == 1:
            org(C, cx + 34, 300, 88, "twin", np.clip(ease((t.s(1) % 1.8 - 0.5) / 0.2) - ease((t.s(1) % 1.8 - 1.0) / 0.5), 0, 1) * np.ones(110), 110)
            C.arrow(cx - 150, 300, cx - 66, 300, INK, 9, 26)
        else:
            for i, (n, h) in enumerate((("near", 146), ("far", 14))):
                bx = cx - 100 + i * 120
                C.rect(bx, 364 - h, 80, h, TW if i == 0 else TWC, 5)
                C.text(bx + 40, 384, n, 22, 600, GREY, "mm")


@scene(
    4,
    "What counts as a match?",
    [
        "For each one, we took the range that real organoids cover.",
        "The twin has to land inside it. Here: how long a burst lasts.",
    ],
)
def s_range(C, t):
    f = N["feat"]["burst_ms"]
    X = lambda ms: 190 + 900 * ms / 3000
    C.text(640, 172, "Example: how long a burst lasts", 32, 650, INK, "mm")
    C.line([(190, 330), (1090, 330)], MID, 5)
    g = 1 if t.k else t.p(0, 1.0, 1.2)
    m = (f["p5"] + f["p95"]) / 2
    a, b = X(m + (f["p5"] - m) * g), X(m + (f["p95"] - m) * g)
    if g > 0:
        C.rect(a, 296, b - a, 68, LIVC, 8)
        C.text(X(m), 262, "middle 90% of real recordings", 27, 650, LIV, "mm")
    for s in range(4):
        C.text(X(s * 1000), 392, f"{s} s", 24, 500, GREY, "mm")
    if t.k:
        a, b = N["early_score"]["burst_ms"]["value"], N["pool"]["vals"]["burst_ms"]
        u = t.p(1, 1.3, 1.6)
        C.dot(X(a), 330, 19, WHITE, GREY, 6)
        C.text(X(a) - 20, 452, "early model", 26, 650, GREY, "mm")
        C.line([(X(a), 356), (X(a), 432)], GREY, 2)
        if u > 0:
            x = X(a + (b - a) * u)
            C.dot(x, 330, 21, TW, WHITE, 4)
            C.text(x, 452 if u > 0.5 else 500, "twin", 28, 700, TW, "mm")
            C.tick(x + 62, 450, 24, TW, 7) if u >= 1 else None
    C.note("12 of the 19 ranges were taken this way. The other 7 rest on far less data, mostly two organoids.", 640, 530, "ma")


@scene(4, "Then lock it", ["Then we locked every setting before the final tests."])
def s_lock(C, t):
    u = t.p(0, 1.6, 0.7)
    for i, q in enumerate((0.35, 0.7, 0.5, 0.25, 0.6)):
        y = 190 + i * 66
        m = 0.12 * math.sin(t.t * 2.1 + i * 2) * (1 - u)
        C.line([(180, y), (700, y)], MID if u > 0.9 else TWC, 8)
        C.dot(180 + 520 * (q + m), y, 20, GREY if u > 0.9 else TW, WHITE, 4)
    cx, cy = 930, 360
    lift = 60 * (1 - u)
    C.d.arc(
        ((cx - 62) * 3, (cy - 150 - lift) * 3, (cx + 62) * 3, (cy - 26 - lift) * 3),
        180,
        360,
        fill=rgb(INK) + (255,),
        width=66,
    )
    for sx in (-1, 1):
        C.rect(cx + sx * 51 - 11, cy - 90 - lift, 22, (90 if sx < 0 else 90) if u >= 1 or sx < 0 else 50, INK)
    C.rect(cx - 100, cy - 20, 200, 150, INK, 16)
    C.dot(cx, cy + 42, 18, WHITE)
    C.rect(cx - 7, cy + 46, 14, 40, WHITE, 4)


SWEEP = 5.5


def rasters():
    if "ras" in CACHE:
        return CACHE["ras"]
    import public_data_targets as P

    t, e, d = P.tum_record(Path(str(ROOT) + "/outputs/public_data/raw/tum_organoids/indiv/fs426-org2.mat"))
    z = np.load(str(ROOT) + "/outputs/stage2ab_bracket_v2/jobs/s2a_card_b2_a6_mid_s0_fef040b9.npz")
    tt = z["quiet_t_ms"] / 1000
    c = z["quiet_ch"]
    q = c < 8
    out = []
    for a, b in ((t, e.astype(int)), (tt[q], c[q].astype(int))):
        bs = [x for x in P.network_bursts(a[a < 600], b[a < 600], 600.0, 8)[2]]
        st = [float(x[0]) for x in bs]
        best = None
        for w in np.arange(0, 540, 5.0):
            n = sum(w + 8 <= s < w + 52 for s in st)
            if n == 1:
                best = w
                break
        out.append((a[(a >= best) & (a < best + 60)] - best, b[(a >= best) & (a < best + 60)], best, len(st)))
    CACHE["ras"] = out
    return out


@scene(
    4,
    "A real organoid and our twin",
    [
        "Top: a real organoid. Each mark is one spike.",
        "Bottom: our twin, drawn the same way.",
        "Both fire here and there, then many cells burst together.",
    ],
)
def s_real(C, t):
    X0, w = 330, 880
    u = max(0, min(1, (t.r - 0.5) / (60 / SWEEP)))
    for j, (a, b, _, _) in enumerate(rasters()):
        y = 132 + j * 208
        col = (LIV, TW)[j]
        C.rect(X0 - 14, y, w + 28, 192, WHITE, 8)
        C.text(56, y + 30, ("Real organoid", "Our twin")[j], 30, 700, col, "lm")
        cur = u * 60
        hot = [0] * 8
        for q, e in zip(a, b):
            if q <= cur:
                x = X0 + w * q / 60
                yy = y + 14 + e * 21
                C.d.rectangle((x * 3 - 3, yy * 3, x * 3 + 3, (yy + 17) * 3), fill=rgb(col) + (255,))
                hot[e] = max(hot[e], 1 - (cur - q) / 0.5)
        for i, (ex, ey) in enumerate(EL):
            C.dot(170 + ex * 110, y + 122 + ey * 100, 14, mix(WHITE, col, hot[i]), INK, 3)
        if 0 < u < 1:
            C.line([(X0 + w * u, y + 4), (X0 + w * u, y + 188)], INK, 2)
    C.note(
        f"One minute with one burst from each, at {SWEEP:g}x speed. Real: TU Munich, Zenodo 22755004, CC BY 4.0.",
        1224,
        553,
        "ra",
    )


def spot(f, v):
    r = N["feat"][f]
    lo = r["p5"] or 0.0
    return (v - lo) / (r["p95"] - lo)


@scene(
    4,
    "Calibration, then a held-out test",
    [
        "Our early model matched 6 of the 13 we could measure.",
        "The twin matched 18 of 19 on a chip used for tuning.",
        "On two new chips, with nothing changed, it matched 16.",
    ],
)
def s_score(C, t):
    early = {k: v["value"] for k, v in N["early_score"].items()}
    vals, card_, c = (
        (early, N["early"], GREY),
        (N["tune"]["vals"], N["tune"], TW),
        (N["new"]["vals"], N["new"], TW),
    )[t.k]
    miss = {x for m in card_["missed"].values() for x in m}
    unread = set(card_["unread"])
    x0, dx, ya, yb = 190, 41, 270, 440
    C.rect(56, 122, 1168, 420, WHITE, 12)
    C.text(82, 152, ("Early model, our baseline", "Twin, tuning chip", "Held-out test: twin, two new chips")[t.k], 32, 750, c, "lm")
    n, i = 19 * max(0, min(1, (t.t - 100 * t.k - 0.6) / 2.2)), 0
    for name, rows in KINDS.items():
        a = x0 + i * dx + 14 * list(KINDS).index(name)
        w = len(rows) * dx
        C.rect(a, ya, w, yb - ya, LIVT, 6)
        C.line([(a, ya), (a + w, ya)], LIVC, 3, cap=False)
        C.line([(a, yb), (a + w, yb)], LIVC, 3, cap=False)
        C.text(a + w / 2, 520, name, 22, 650, GREY, "mm")
        for k, f in enumerate(rows):
            x = a + dx * (k + 0.5)
            if i < n:
                if f in unread:
                    C.text(x, (ya + yb) / 2, "?", 28, 650, MID, "mm")
                else:
                    y = yb - (yb - ya) * max(-0.27, min(1.27, spot(f, vals[f])))
                    C.dot(x, y, 13, BAD if f in miss else c, WHITE, 3)
                    if f in miss:
                        C.cross(x, y, 13, WHITE, 3.4)
            i += 1
    C.text(176, (ya + yb) / 2 - 14, "real", 23, 650, LIV, "rm")
    C.text(176, (ya + yb) / 2 + 14, "range", 23, 650, LIV, "rm")
    if n >= 19:
        C.text(1204, 300, f"{card_['inside']}", 84, 780, c, "rm")
        C.text(1204, 372, f"of {19 - len(unread)}", 34, 650, GREY, "rm")
    extra = ("?: not measured. One chip carries four organoids.", "A second tuning chip matched 17.", "Both chips together.")[t.k]
    C.note(f"Each dot is one measurement. Red: outside the real range. {extra}")


@scene(
    4,
    "What it still gets wrong",
    [
        "It missed three. Not enough events stay small and local.",
        "Bursts take too long to spread, and quick replies are a bit weak.",
    ],
)
def s_miss(C, t):
    half = t.vs[1] + 0.48 * (t.ve[1] - t.vs[1])
    for j, (f, l, tw, real, at) in enumerate(
        (
            ("local_share", "Events that stay small", "60 of 100", "real: at least 74", t.vs[0] + 1.4),
            ("join_ms", "Time for a burst to spread", "0.47 s", "real: up to 0.44 s", t.vs[1] + 0.3),
            ("same_fast", "Quick reply", "a bit too small", "real range, from two organoids", half),
        )
    ):
        y = 196 + j * 132
        a = ease((t.r - at) / 0.5)
        C.text(56, y, l, 30, 650, INK if a > 0 else MID, "lm")
        lo, hi = 640, 940
        C.line([(450, y), (1010, y)], MID, 4)
        C.rect(lo, y - 24, hi - lo, 48, LIVC, 6)
        C.text((lo + hi) / 2, y + 46, real, 23, 600, LIV, "mm")
        if a > 0:
            v = lo + (hi - lo) * spot(f, N["new"]["vals"][f])
            C.dot(v, y, 19, BAD, WHITE, 4, o=255 * a)
            C.text(1036, y, tw, 30, 700, BAD, "lm", o=255 * a)
    C.note("The twin on two new chips. Calibration is not proof: it hasn't been checked on organoids outside these recordings.")


card(5, "On chips the twin had never seen")


@scene(
    5,
    "Does it stay stable?",
    [
        "With learning on, we sent pulses into 32 new virtual organoids for an hour.",
        "None ran away. In 26, both paths still worked and stayed separate.",
    ],
)
def s_calm(C, t):
    if t.k == 0:
        x0, y0, w, h = 120, 490, 1060, 330
        X, Yv = (lambda m: x0 + w * m / 60), (lambda v: y0 - h * v / 8)
        C.rect(x0 - 64, 126, w + 108, 414, WHITE, 12)
        for v in (1, 4, 8):
            C.line([(x0, Yv(v)), (x0 + w, Yv(v))], RULE, 2, cap=False)
            C.text(x0 - 12, Yv(v), f"{v}x", 24, 600, GREY, "rm")
        for m in range(0, 61, 10):
            C.text(X(m), y0 + 26, f"{m}" if m else "0 min", 23, 550, GREY, "mm")
        u = max(0, min(1, (t.s(0) - 0.7) / 0.9))
        early = np.r_[1, np.array(N["run_on"]) / np.array(N["run_off"])]
        k = int(u * len(early))
        if k > 1:
            C.line([(X(i / 6), Yv(early[i])) for i in range(k)], BAD, 5)
        if u >= 1:
            C.text(X(2) + 24, Yv(early[-1]) - 4, "early model: almost 7 times too much after 2 minutes", 27, 700, BAD, "lm")
        u = max(0, min(1, (t.s(0) - 1.8) / 2.6))
        for o in N["hour_org"]:
            v = [1.0, *o["rel_blocks"]]
            p = [(X(10 * i), Yv(v[i])) for i in range(7) if i <= 6 * u]
            j = len(p) - 1
            if j < 6 and u > 0:
                q = 6 * u - j
                p.append((X(10 * (j + q)), Yv(v[j] + (v[j + 1] - v[j]) * q)))
            if len(p) > 1:
                C.line(p, TW, 2.4, cap=False)
        if u >= 1:
            C.text(X(60), Yv(1) - 40, "32 virtual organoids: stay at about 1x", 27, 700, TW, "rm")
        C.note("Firing with learning on, compared with learning off. Twin: averages over ten minutes.")
        return
    for i, o in enumerate(sorted(N["hour_org"], key=lambda o: not o["pass_core"])):
        a = ease((t.s(1) - 0.3 - 0.06 * i) / 0.3)
        if a <= 0:
            continue
        r, c = divmod(i, 8)
        x, y = 130 + c * 146, 176 + r * 100
        ok = o["pass_core"]
        org(C, x, y, 38 * a, "twin", glow(t.r, 110, seed=i, rate=0.2), 110)
        if a < 1:
            continue
        C.dot(x + 44, y + 22, 16, TW if ok else WHITE, TW if ok else GREY, 3)
        C.tick(x + 44, y + 22, 13, WHITE, 4) if ok else C.text(x + 44, y + 21, "~", 26, 700, GREY, "mm")
    C.note("~: a path became too weak (5) or the two paths mixed (1). Two chips ran for three hours and stayed calm too (exploratory).")


RAW = RUNS["reply"]
COM = np.interp(np.linspace(0, 1, 200), np.linspace(0.05, 0.95, 10), RAW["0"])
RAR = float(np.mean(RAW["1"][-3:]))


def replybar(C, v, c):
    x, y0, h = 1000, 500, 330
    C.rect(x, y0 - h, 104, h, WHITE, 6)
    C.rect(x, y0 - h * v / 6, 104, h * v / 6, c, 6)
    C.text(x + 52, y0 - h * v / 6 + 34, f"{v:.1f}", 40, 750, WHITE, "mm")
    C.text(x + 52, y0 + 28, "spikes in reply", 24, 550, GREY, "mm")


@scene(
    5,
    "It gets used to what repeats",
    [
        "We tap one spot again and again. The twin gets used to it.",
        "A rare tap on another spot still gets a strong reply.",
    ],
)
def s_rare(C, t):
    if t.k == 0:
        u = ease((t.t - 1) / 5.5)
        v = COM[int(u * 199)]
        p = 0.42
        q = (t.t % p) / p
        lv = (1 + 3 * (v - COM[-1]) / (COM[0] - COM[-1])) if 0.35 < q < 0.95 else 0
        organ1(C, 520, 342, 165, 0, None if q > 0.45 else q / 0.45, lv, GREY)
        replybar(C, v, GREY)
        C.text(56, 150, f"Tap {int(1 + u * 299)} of 300", 30, 700, GREY, "lm")
    else:
        s = t.s(1)
        q = (s % 1.7) / 1.7
        organ1(C, 520, 342, 165, 1, None if q > 0.4 or s < 0.5 else q / 0.4, 4 if 0.35 < q < 0.9 else 0, RARE)
        replybar(C, RAR, RARE)
    C.note("Average organoid on 12 new chips, sped up. We chose this rule on two other chips, partly because it showed this effect.")


OLD, OPP = "#a9b0b9", "#c85400"
WIDE = np.random.default_rng(2).uniform(2.5, 9.5, len(WEB_LINKS))


def twinlet(C, x, y, r, links, cells_, name=None, c=TW, o=255):
    C.dot(x, y, r, WHITE, INK, 4)
    if links:
        web(C, x, y, r, links, width=WIDE if links != OLD else None, w=4.5, o=o)
    nodes(C, x, y, r, cells_)
    if name:
        C.text(x, y - r - 28, name, 27, 700, c, "mm")


@scene(
    5,
    "Where is that memory?",
    [
        "Is this memory in the links, or are the cells just tired?",
        "In a twin, we can swap only the links. So we did.",
    ],
)
def s_where(C, t):
    if t.k == 0:
        u = t.p(0, 1.0, 1.0)
        for x in (640 - 300 * u, 640 + 300 * u):
            C.dot(x, 320, 150, WHITE, INK, 4)
        if u < 0.02:
            web(C, 640, 320, 150, TW, width=WIDE)
            nodes(C, 640, 320, 150, TWC)
        else:
            web(C, 640 - 300 * u, 320, 150, TW, width=WIDE)
            nodes(C, 640 + 300 * u, 320, 150, TWC)
        C.text(640 - 300 * u, 512, "in the links?", 32, 700, TW, "mm") if u >= 1 else None
        C.text(640 + 300 * u, 512, "just tired cells?", 32, 700, GREY, "mm") if u >= 1 else None
        if u >= 1:
            C.text(640, 320, "or", 40, 600, GREY, "mm")
    else:
        u = t.p(1, 1.0, 1.6)
        for x, c in ((340, TWC), (940, WHITE)):
            C.dot(x, 320, 150, WHITE, INK, 4)
            nodes(C, x, 320, 150, c)
        web(C, 340 + 600 * u, 320 - 90 * math.sin(math.pi * u), 150, TW, width=WIDE)
        for x, c in ((340, TWC), (940, WHITE)):
            nodes(C, x, 320, 150, c)
        C.arrow(520, 320, 520 + 240 * max(0.2, u), 320, MID, 7, 22) if u < 1 else None
        C.text(340, 512, "trained twin", 30, 700, TW, "mm")
        C.text(940, 512, "untrained twin", 30, 700, GREY, "mm")
    C.note("Sketch. In a living organoid, this swap isn't possible.")


def lead(C, v, on, c):
    x0, x1, y = 300, 980, 482
    X = lambda q: (x0 + x1) / 2 + (x1 - x0) / 2 * q / 1.5
    C.line([(x0, y), (x1, y)], MID, 6)
    C.line([(X(0), y - 22), (X(0), y + 22)], INK, 4)
    C.text(x0 - 20, y - 14, "common tap", 25, 650, GREY, "rm")
    C.text(x0 - 20, y + 16, "is louder", 25, 650, GREY, "rm")
    C.text(x1 + 20, y - 14, "rare tap", 25, 650, RARE, "lm")
    C.text(x1 + 20, y + 16, "is louder", 25, 650, RARE, "lm")
    if on > 0:
        C.line([(X(0), y), (X(v), y)], c, 18)
        C.dot(X(v), y, 17, c, WHITE, 4)
        if on >= 1:
            C.text(max(x0 + 90, min(x1 - 90, X(v))), y - 42, f"{v:+.1f} spikes".replace("-", "\u2212"), 30, 750, c, "mm")


@scene(
    5,
    "Swap the links",
    [
        "Trained links in an untrained twin: the memory came with them.",
        "The old links put back: the memory was gone.",
        "Links trained the opposite way: the memory turned around.",
    ],
)
def s_swap(C, t):
    S = {k: v["delta_raw_all7"] for k, v in N["swap"]["60"].items()}
    s = t.s(t.k)
    u, g = ease((s - 0.6) / 1.3), ease((s - 2.2) / 0.8)
    a, b, y, r = 400, 880, 276, 112
    left, right, col, cells_, old, end = (
        ("Trained twin", "Untrained twin", TW, WHITE, OLD, S["B"]),
        ("Links from before training", "Trained twin", OLD, TWC, TW, S["C"]),
        ("Trained the opposite way", "Trained twin", OPP, TWC, TW, S["E"]),
    )[t.k]
    begin = (S["D"], S["A"], S["A"])[t.k]
    twinlet(C, a, y, r, None, TWC if t.k == 0 else WHITE if t.k == 1 else "#f0c29c", left, col if t.k != 1 else GREY)
    C.dot(b, y, r, WHITE, INK, 4)
    if u < 0.55:
        web(C, b, y, r, old, width=WIDE if old != OLD else None, w=4.5, o=254 * (1 - u / 0.55))
    web(C, a + (b - a) * u, y - 46 * math.sin(math.pi * u), r, col, width=WIDE if col != OLD else None, w=4.5)
    nodes(C, a, y, r, TWC if t.k == 0 else WHITE if t.k == 1 else "#f0c29c")
    nodes(C, b, y, r, cells_)
    C.text(b, y - r - 28, right, 27, 700, GREY if t.k == 0 else TW, "mm")
    if u < 1:
        C.arrow(a + r + 40, y, b - r - 40, y, MID, 6, 20)
    lead(C, begin + (end - begin) * g, 1, OPP if t.k == 2 and g > 0.6 else GREY if t.k == 1 and g > 0.6 or t.k == 0 and g < 0.4 else TW)
    C.note("Sketch of the links; the scale shows the measured result, one minute later. Average organoid on 12 new chips.", 640, 545, "ma")


@scene(5, "The memory sits in the links", ["All 12 new chips showed it, and it was still there after five minutes."])
def s_swapres(C, t):
    x0, y0, k = 210, 338, 52
    C.rect(56, 122, 1168, 420, WHITE, 12)
    for v in (-2, 0, 2):
        C.line([(x0 - 30, y0 - k * v), (1200, y0 - k * v)], INK if v == 0 else RULE, 3 if v == 0 else 2, cap=False)
        C.text(x0 - 44, y0 - k * v, f"{v:+d}".replace("-", "\u2212") if v else "0", 25, 600, GREY, "rm")
    C.text(82, 148, "Extra spikes for the rare tap, average organoid", 25, 650, INK, "lm")
    late = ease((t.r - t.vs[0] - 0.55 * (t.ve[0] - t.vs[0])) / 0.5)
    rows = (("A", "Trained", "", TW), ("B", "Trained links", "moved in", TW), ("C", "Old links", "put back", GREY), ("D", "Never", "trained", GREY), ("E", "Opposite", "links", OPP))
    for i, (key, l1, l2, c) in enumerate(rows):
        x = x0 + 80 + i * 200
        a = ease((t.t - 0.5 - 0.35 * i) / 0.4)
        C.text(x, 494 if l2 else 508, l1, 25, 700, c, "mm")
        C.text(x, 522, l2, 25, 700, c, "mm")
        if a <= 0:
            continue
        for j, v in enumerate(N["swap"]["60"][key]["per_chip_delta_raw_all7"]):
            C.dot(x - 34 + (j % 4 - 1.5) * 11, y0 - k * v * a, 7.5, mix(WHITE, c, 0.5), WHITE, 1.5)
        for q, dl, on in ((-34, "60", a), (44, "300", late)):
            if on > 0:
                v = N["swap"][dl][key]["delta_raw_all7"]
                C.line([(x + q - 30, y0 - k * v * a), (x + q + 30, y0 - k * v * a)], c, 8, o=255 if on >= 1 else 254 * on, cap=False)
        if late > 0:
            C.text(x + 44, y0 - k * N["swap"]["300"][key]["delta_raw_all7"] + (-22 if key in "AB" else 24), "5 min", 21, 600, c, "mm", o=255 * late)
    C.note("Dots: the 12 chips after one minute. Bars: averages, after one minute and after five.")


def louder(C, y, l, v, g, c):
    x, w = 860, 640
    C.text(520, y, l, 28, 650, INK, "rm")
    C.rect(min(x, x + w * (v - 0.5) * g), y - 21, abs(w * (v - 0.5) * g), 42, c, 3)
    if g >= 1:
        C.text(x + w * (v - 0.5) + (16 if v > 0.5 else -16), y, f"{100 * v:.0f}", 36, 750, c, "lm" if v > 0.5 else "rm")


@scene(
    5,
    "Which links do the work?",
    [
        "Drivers link to other drivers, and to brakes.",
        "Learning only on links to drivers works best.",
        "Learning only on links to brakes does the opposite: repeated taps get louder.",
    ],
)
def s_which(C, t):
    on = (0, 1, 2)[t.k]
    for i, (x, brake) in enumerate(((330, 0), (950, 1))):
        hot = on == 0 or on == i + 1
        C.rect(x - 270, 124, 540, 116, WHITE, 12, line=(BRK if brake else TW) if on == i + 1 else None, lw=4)
        w = 9 if hot else 5
        C.line([(x - 150, 182), (x + 150, 182)], (BRK if brake else TW) if hot else RULE, w, cap=False)
        q = (t.r * 0.9 + 0.4 * i) % 1
        if hot:
            C.dot(x - 110 + 220 * q, 182, 9, YEL, INK, 2.5)
        C.dot(x - 170, 182, 30, TW, INK, 4)
        C.dot(x + 170, 182, 30, BRK if brake else TW, INK, 4)
        C.text(x, 146, "link to a brake" if brake else "link to a driver", 25, 650, BRK if brake else TW, "mm")
    C.rect(56, 256, 1168, 286, WHITE, 12)
    if on == 0:
        C.text(640, 380, "We let only one kind of link learn at a time.", 32, 600, INK, "mm")
        C.text(640, 428, "Then: is the rare tap still the louder one?", 32, 600, INK, "mm")
        C.note("Sketch.")
        return
    R = N["which"]
    C.line([(860, 300), (860, 526)], INK, 3, cap=False)
    C.text(860, 280, "coin flip: 50", 23, 650, GREY, "mm")
    C.text(1204, 280, "rare tap louder", 23, 650, GREY, "rm")
    C.text(560, 280, "common tap louder", 23, 650, GREY, "lm")
    louder(C, 340, "Only links to drivers learn", R["ee_only"], t.p(1, 0.8, 0.8) if on == 1 else 1, TW)
    louder(C, 410, "Both learn (our twin)", R["full"], t.p(1, 1.9, 0.8) if on == 1 else 1, GREY)
    if on == 2:
        louder(C, 480, "Only links to brakes learn", R["ei_only"], t.p(2, 0.8, 0.9), BRK)
    C.note("In how many of 100 pairs of replies the rare tap beats the common one. 12 new chips. Learning off: 45.")


@scene(
    5,
    "Rare, or surprising?",
    [
        "Does the twin notice a surprise, or only that a tap is rare?",
        "We gave the same rare tap with and without a pattern to break.",
        "Both got almost the same reply. As far as we can measure, it only notices what is rare.",
    ],
)
def s_surp(C, t):
    rows = (("breaks a pattern", "aaaaBaaaaaaBaaaa"), ("has no pattern to break", "cadeBdcaeecBdace"))
    ink = dict(a=GREY, c="#c9a227", d="#5c8a3a", e="#4a78b5", B=RARE)
    if t.k < 2:
        for j, (l, q) in enumerate(rows):
            if t.k == 0 and j:
                continue
            y = 250 + 180 * j if t.k else 330
            s = t.t if t.k == 0 else 20 + t.s(1) - 1.2 * j
            C.text(56, y - 74, "The rare tap " + l if t.k else "One spot again and again, then a different one", 29, 650, INK, "lm")
            for i, ch in enumerate(q):
                a = ease((s - 0.5 - 0.17 * i) / 0.15) if t.k == 0 else ease((t.s(1) - 0.3 - 1.0 * j - 0.1 * i) / 0.15)
                if a > 0:
                    C.dot(92 + i * 73, y, (30 if ch == "B" else 21) * a, ink[ch], INK if ch == "B" else None, 4)
        C.note("Each dot is one tap; the colour says which spot. Pink: the same spot, equally rare in both.")
        return
    S = N["surprise"]["means"]
    bars = (("Common tap", "", S["b_std_pl"], GREY), ("Rare tap,", "breaks a pattern", S["b_dev_pl"], RARE), ("Same rare tap,", "no pattern", S["b_ms_pl"], RARE))
    C.rect(56, 122, 1168, 420, WHITE, 12)
    for i, (a, b, v, c) in enumerate(bars):
        g = t.p(2, 0.4 + 0.5 * i, 0.7)
        x, y0 = 250 + i * 320, 460
        C.rect(x, y0 - 92 * v * g, 160, 92 * v * g, c, 5)
        if g >= 1:
            C.text(x + 80, y0 - 92 * v - 32, f"{v:.1f}", 46, 760, c, "mm")
        C.text(x + 80, y0 + 28, a, 25, 650, INK, "mm")
        C.text(x + 80, y0 + 57, b, 25, 650, INK, "mm")
    C.note("Spikes in the reply at one electrode, 12 new chips. An extra effect below 0.25 spikes would escape this test.")


@scene(
    5,
    "Can feedback teach it a choice?",
    [
        "Two paths, one is right. After each mistake, pulses weaken the wrong one.",
        "Then the right answer switches. It ended up right in 56 of 100, against 51 with learning off.",
        "But replaying the same pulses blindly did just as well: 58.",
    ],
)
def s_choose(C, t):
    turned = t.k > 0 and t.r > t.vs[1] + 0.12 * (t.ve[1] - t.vs[1])
    cx, r = (640, 150) if t.k == 0 else (330, 116)
    s = t.s(0)
    hit = t.k == 0 and s > 3.0
    y = 330
    organ2(
        C,
        cx,
        y,
        r,
        names=False,
        wB=16 - 9 * ease((s - 3.4) / 1.5) if t.k == 0 else 7 if not turned else 16,
        wA=16 if not turned else 16 - 9 * ease((t.r - t.vs[1] - 2.0) / 1.5) if t.k == 1 else 7,
        pulse=(s - 0.8) / 0.9 if t.k == 0 and s > 0.8 else None,
        lA=max(0, min(1, (s - 1.7) * 5)) if t.k == 0 and s < 3.2 else 0,
        lB=max(0, min(4, (s - 1.7) * 5)) if t.k == 0 and s < 3.2 else 0,
        flash=(1, min(1, (s - 3.0) / 1.4)) if hit else None,
    )
    right = y + (0.42 if turned else -0.42) * r
    x = cx - r * 1.25 - 92
    C.dot(x, right, 25, TW)
    C.tick(x, right, 21, WHITE, 6)
    C.text(max(x, 134), right + (48 if turned else -46), "right answer", 24, 700, TW, "mm")
    if t.k == 0:
        if 2.1 < s < 3.2:
            C.text(cx + r * 1.25 + 120, y + 0.42 * r, "picks B: wrong", 29, 700, BAD, "lm")
        C.note("Sketch. The louder reply is its choice.")
        return
    C.rect(590, 128, 634, 414, WHITE, 12)
    n = N["choice"]
    rows = [("Feedback", n["coached"], TW, 1, 0.42), ("Learning off", n["yoked_frozen"], MID, 1, 0.78), ("Blind replay", n["yoked_replay"], "#5aa0a6", 2, 0.35)]
    X = lambda v: 770 + 380 * v
    C.text(X(0.5), 156, "guessing", 22, 600, GREY, "mm")
    C.dash(X(0.5), 172, X(0.5), 510, GREY, 3, 8, 7)
    for i, (l, m, c, k, at) in enumerate(rows):
        if t.k < k:
            continue
        g = ease((t.r - t.vs[k] - at * (t.ve[k] - t.vs[k])) / 0.7) if t.k == k else 1
        v, yy = m["rev_late_acc"], 200 + i * 106
        C.text(756, yy + 34, l, 26, 650, INK, "rm")
        C.rect(X(0), yy, max(1, X(v * g) - X(0)), 68, c, 4)
        C.text(X(v) + 14, yy + 34, f"{100 * v:.0f}", 42, 760, c if c != MID else GREY, "lm") if g >= 1 else None
    C.note("Right answers of 100, late in each round, average of two switches. After the first switch alone: 55 against 55.")


def rob(C, e, tt, label=False, hold=0.5):
    st = stage("full", 1280, Y1, 2.7, z=0.70)
    C.img(st.shot(pose(e, tt), push=push_at(e, tt, hold), **kind(e)), 0, 0)
    if label:
        X, Y = st.px(st.d.xpos[st.pel])
        X /= 1.5
        Y /= 1.5
        C.line([(X - 52, Y - 16), (X - 190, Y - 60)], B, 4)
        C.text(X - 200, Y - 62, "20 kg load", 32, 700, B, "rm")


@scene(
    5,
    "Back to the robot",
    [
        "We also tried the twin on a robot that carries a hidden load.",
        "Coached by its falls, it stood in 60 of 100 trials, against 52 with learning off.",
    ],
)
def s_robot(C, t):
    if t.k == 0:
        s = t.s(0)
        rob(C, FALLS[1], min(0.35, 0.1 * s) if s < 2.0 else 0.35 + (s - 2.0) * 0.9, label=s < 2.0)
        C.note("Robot: Asimov 1, in a physics simulator. Pink arrow: a shove.")
    else:
        rob(C, FALLS[4], t.u * 2.5, hold=0.6)
        for i, (l, k, c) in enumerate((("Coached", "coached", A), ("Learning off", "frozen", GREY))):
            g = ease((t.r - t.vs[1] - (0.3 + 0.45 * i) * (t.ve[1] - t.vs[1])) / 0.5)
            if g > 0:
                C.rect(56, 176 + i * 130, 270, 112, WHITE, 12, o=254 * g)
                C.text(76, 232 + i * 130, f"{100 * N['s2'][k]:.0f}", 72, 780, c, "lm", o=254 * g)
                C.text(178, 216 + i * 130, l, 24, 700, INK, "lm", o=254 * g)
                C.text(178, 248 + i * 130, "of 100 stood", 22, 520, GREY, "lm", o=254 * g)
        C.note("A small effect, on 12 other chips. Balancing the robot directly always failed: 40 tries with learning, 40 without.")


@scene(
    5,
    "Where this leaves us",
    [
        "All of this is simulation. Nothing has run on a living organoid yet.",
        "But now we have a twin to try ideas on first.",
        "Living organoids are the next step. The robot is still far away.",
    ],
)
def s_end(C, t):
    a, b = t.p(1, 0.6, 0.4) if t.k == 1 else float(t.k > 1), t.p(2, 0.4, 0.5) if t.k == 2 else 0
    road(C, t, (1, b, 0), ("ready to try ideas on" if a > 0.5 else "", "next step" if b > 0.5 else "", ""))


def credits(C, t):
    C.text(640, 96, "Data and credits", 48, 750, INK, "mm")
    L = [
        (
            "Real recordings behind the calibration and the real numbers",
            "FinalSpark Neuroplatform (finalspark.com; Jordan et al. 2024), used for research, and TU Munich",
        ),
        ("Real activity shown in part 4", "TU Munich, FinalSpark organoids, Zenodo 10.5281/zenodo.22755004, CC BY 4.0"),
        ("Earlier model", "Sethi, Faraz and Wong-Lin 2026, arXiv 2605.25224"),
        ("Learning rule", "Verhoog et al. 2013"),
        ("Robot", "Asimov 1 by Menlo Research, in the MuJoCo simulator"),
        ("Everything else shown is simulated", "Drawings marked as sketches are illustrations, not data"),
    ]
    for i, (a, b) in enumerate(L):
        y = 186 + i * 84
        C.text(120, y, a, 28, 700, INK, "lm")
        C.text(120, y + 34, b, 24, 480, GREY, "lm")


SC.append(dict(part=None, head=None, subs=[], draw=credits, name="credits", full=True))


def aloud(line):
    for figure in sorted(NUMBERS, key=len, reverse=True):
        line = re.sub(rf"(?<![\w,]){figure}(?![\w]|,\d)", NUMBERS[figure], line)
    return line


def spoken(sc):
    if sc["name"] == "credits":
        return []
    return [aloud(x) for x in sc["subs"]] or [CARD[sc["name"]]]


def frame(sc, now):
    p = layout(sc["name"])
    t, C = Clock(sc["name"], now), Canvas()
    sc["draw"](C, t)
    if sc["head"]:
        C.text(56, 26, PARTS[sc["part"]], 23, 650, GREY)
        C.text(56, 56, sc["head"], 46, 760, INK)
    C.flush()
    shown = min(1, now / 0.2, (p["total"] - now) / 0.2)
    if shown < 1:
        C.base = Image.blend(Image.new("RGB", (OW, OH), PALE), C.base, max(0, shown))
    if not sc.get("full"):
        C.rect(0, Y1, W, H - Y1, INK)
        gap = 0.07 if t.k < len(p["start"]) - 1 else 0
        if sc["subs"] and now - p["start"][t.k] < p["dur"][t.k] - gap:
            rows = C.lines(sc["subs"][t.k], 36, 600, 1080)
            y = Y1 + (H - Y1) / 2 - (len(rows) - 1) * 23
            for i, row in enumerate(rows):
                C.text(640, y + i * 46, row, 36, 600, WHITE, "mm")
        C.flush()
    return C.base


def fresh():
    for v in CACHE.values():
        if isinstance(v, Stage):
            v.look = None
