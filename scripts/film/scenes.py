import math
from pathlib import Path

import numpy as np
from PIL import Image

from draw import (
    A,
    B,
    CACHE,
    CE,
    Canvas,
    EL,
    GREY,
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
    WHITE,
    Y1,
    YEL,
    glow,
    hbars,
    kind,
    last,
    mix,
    org,
    organ1,
    organ2,
    pose,
    push_at,
    rgb,
    wave,
)
from pace import FPS, ROOT, Clock, ease, layout

SAY = {
    "Real organoids burst about once a minute. Our early model: 39 times.": "Real organoids burst about once a minute. Our early model: thirty-nine times.",
    "We wrote 19 checks from recordings of real organoids.": "We wrote nineteen checks from recordings of real organoids.",
    "Our early model passed 6 of the 13 checks we could measure.": "Our early model passed six of the thirteen checks we could measure.",
    "The twin passed 18 of 19 on the chip used for tuning.": "The twin passed eighteen of nineteen on the chip used for tuning.",
    "On two chips it had never seen, it passed 16 of 19.": "On two chips it had never seen, it passed sixteen of nineteen.",
    "In one-hour runs, none of 8 organoids ran away. Six passed fully.": "In one-hour runs, none of eight organoids ran away. Six passed fully.",
    "It caught 33 of 100 rare taps. Guessing would catch 15.": "It caught thirty-three of a hundred rare taps. Guessing would catch fifteen.",
    "This robot carries a hidden 20 kg load.": "This robot carries a hidden twenty kilogram load.",
    "After three falls, trial 5 picks the right fix.": "After three falls, trial five picks the right fix.",
    "The robot falls. Pulses then weaken the path that chose.": "The robot falls.|Pulses then weaken the path that chose.",
    "Now the robot stays up for the full 20 seconds.": "Now the robot stays up for the full twenty seconds.",
    "Coached by its falls, the robot stood in 60 of 100 trials.": "Coached by its falls, the robot stood in sixty of a hundred trials.",
    "With learning off: 52. A small effect, but it held on 12 new chips.": "With learning off, fifty-two. A small effect, but it held on twelve new chips.",
    "The twin could not balance the robot directly: 0 of 40 tries.": "The twin could not balance the robot directly: zero of forty tries.",
}
CARD = {
    "title": "A digital twin of a brain organoid. What it is, why we built it, and how we tested it.",
    "card1": "Part one. The problem.",
    "card2": "Part two. Why it is hard.",
    "card3": "Part three. Our approach.",
    "card4": "Part four. The result.",
    "card5": "Part five. Testing the twin.",
}
PARTS = ["The basics", "1. The problem", "2. Why it is hard", "3. Our approach", "4. The result", "5. Testing the twin"]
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


e1 = RUNS[("s1", "live_plastic", 14, 3)]
e1o = RUNS[("s1", "stdp_off", 14, 3)]
T11 = [RUNS[("s2", "coached", 11, i)] for i in range(5)]


def stage(name, w, h, dist, az=135, z=0.62, el=-10):
    if name not in CACHE:
        CACHE[name] = Stage(int(w * 1.5), int(h * 1.5), dist, az, el, z)
    return CACHE[name]


def slowmap(e, t0, speed, slow, span=0.7):
    k = (id(e), t0, speed, slow)
    if k not in CACHE:
        t = t0
        o = []
        while t < len(e["q"]) / 50:
            o.append(t)
            t += (slow if any(p[0] / 50 - 0.15 <= t < p[0] / 50 + span for p in e["push"]) else speed) / FPS
        CACHE[k] = o
    return CACHE[k]


def at(m, s):
    return m[max(0, min(len(m) - 1, int(s * FPS)))]


@scene(0, "Our goal", ["We want an organoid to help a robot stay on its feet."])
def s_goal(C, t):
    st = stage("full", 1280, Y1, 2.7, z=0.70)
    m = slowmap(e1, 2.0, 1.1, 0.45)
    tt = at(m, max(0, t.r - t.vs[0] - 0.3))
    C.img(st.shot(pose(e1, tt), push=push_at(e1, tt)), 0, 0)
    i, p = last(e1, tt)
    hit = p is not None and 0.04 < tt - p[0] / 50 < 1.0
    C.dash(410, 350, 560, 350, INK, 5)
    org(
        C,
        270,
        350,
        125,
        "liv",
        wave(CE[170], 2, (tt - p[0] / 50) * 2, 1.2) if hit else glow(t.r, 170, rate=0.1) * 0.5,
        170,
        elec=1,
    )
    C.text(270, 505, "organoid", 26, 650, LIV, "mm")
    C.note("Robot: Asimov 1, in a physics simulator. Pink arrow: a shove.", 1224, 556, "ra")


card(1, "What was missing")


def monitor(C, x, y, w, h):
    C.rect(x, y, w, h, INK, 14)
    C.rect(x + 12, y + 12, w - 24, h - 24, WHITE, 6)
    C.rect(x + w / 2 - 34, y + h, 68, 34, INK)
    C.rect(x + w / 2 - 90, y + h + 30, 180, 14, INK, 6)


@scene(
    1,
    "We need something to practise on",
    [
        "We have no living organoid, and real ones change every day.",
        "So we need a digital twin: a copy inside the computer.",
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
    else:
        org(C, 300, 330, 140, "liv", glow(t.r, 170, rate=0.25), 170, elec=1)
        C.text(300, 510, "living organoid", 28, 650, LIV, "mm")
        u = t.p(1, 0.8, 0.7)
        if u > 0:
            C.arrow(490, 330, 490 + 190 * u, 330, INK, 9, 28)
        monitor(C, 740, 160, 400, 300)
        u2 = t.p(1, 1.6, 0.8)
        if u2 > 0:
            org(C, 940, 310, 120, "twin", glow(t.r, 170, rate=0.25), 170, elec=1 if u2 >= 1 else 0, show=u2)
        C.text(1165, 310, "digital", 28, 650, TW, "lm")
        C.text(1165, 344, "twin", 28, 650, TW, "lm")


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


card(3, "Four steps")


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


@scene(3, "Step 1: rebuild the cells", ["We rebuilt the cells and links to follow the physics of real ones."])
def s_cell(C, t):
    if "lif" not in CACHE:
        CACHE["lif"] = lif()
    v, sp = CACHE["lif"]
    u = max(0, min(1, (t.t - 1) / 5))
    n = int(u * len(v))
    x, y, w, h = 360, 160, 830, 350
    C.rect(x, y, w, h, WHITE, 8)
    X = lambda i: x + 20 + (w - 40) * i / len(v)
    Yv = lambda a: y + h - 30 - (a + 74) / 92 * (h - 110)
    if n > 2:
        C.line([(X(i), Yv(v[i])) for i in range(0, n)], TW, 4)
    near = min([n - s for s in sp if s <= n] or [999])
    f = max(0, 1 - near / 40)
    C.dot(200, 330, 92, mix(TWC, TW, f), TW, 5)
    C.arcs(300, 330, 3 * f, TW, r0=8, step=15, w=6)
    if n > sp[0] * 0.75:
        C.text(X(sp[0]) - 22, Yv(-48), "charges up", 26, 650, INK, "rm")
    if n > sp[0]:
        C.text(X(sp[0]) - 14, Yv(12), "fires", 26, 650, INK, "rm")
    if n > sp[4]:
        C.text(X(len(v)) - 6, y + 30, "a slow brake spaces the spikes out", 26, 650, INK, "rm")
    C.note("Sketch of one cell. The twin has 6,000 per organoid.", 360, 530)


@scene(
    3,
    "Step 2: set an exam",
    ["We wrote 19 checks from recordings of real organoids.", "On each one, the twin must land inside the real range."],
)
def s_exam(C, t):
    if t.k == 0:
        n = 19 * min(1, max(0, (t.t - 1) / 2.6))
        for i in range(19):
            r, c = divmod(i, 10)
            C.rect(
                150 + c * 100 + (50 if r else 0),
                220 + r * 120,
                78,
                78,
                WHITE if i < n else PALE,
                10,
                line=INK if i < n else RULE,
                lw=4,
            )
            if i < n:
                C.text(189 + c * 100 + (50 if r else 0), 259 + r * 120, str(i + 1), 30, 650, GREY, "mm")
        C.note("For example: how often it fires, how long its bursts last, how it answers a pulse.", 640, 500, "ma")
    else:
        u = t.p(1, 1.3, 1.8)
        C.text(640, 190, "Example: how long bursts last", 32, 650, INK, "mm")
        f = N["feat"]["burst_ms"]
        X = lambda ms: 190 + 900 * ms / 3000
        C.line([(190, 330), (1090, 330)], MID, 5)
        C.rect(X(f["p5"]), 296, X(f["p95"]) - X(f["p5"]), 68, LIVC, 8)
        C.text((X(f["p5"]) + X(f["p95"])) / 2, 268, "range of real organoids", 26, 650, LIV, "mm")
        for s in range(4):
            C.text(X(s * 1000), 392, f"{s} s", 24, 500, GREY, "mm")
        a, b = N["early_score"]["burst_ms"]["value"], N["pool"]["vals"]["burst_ms"]
        C.dot(X(a), 330, 19, WHITE, GREY, 6)
        C.text(X(a), 452, "early model", 26, 650, GREY, "mm")
        C.line([(X(a), 356), (X(a), 432)], GREY, 2)
        if u > 0:
            x = X(a + (b - a) * u)
            C.dot(x, 330, 21, TW, WHITE, 4)
            C.text(x, 452 if u > 0.5 else 500, "twin", 28, 700, TW, "mm")
            C.tick(x + 62, 450, 24, TW, 7) if u >= 1 else None


@scene(
    3,
    "Step 3: learning that calms down",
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


@scene(3, "Step 4: lock it", ["Then we locked every setting before the final tests."])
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


card(4, "How good is the twin?")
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


@scene(
    4,
    "The exam",
    [
        "Our early model passed 6 of the 13 checks we could measure.",
        "The twin passed 18 of 19 on the chip used for tuning.",
        "On two chips it had never seen, it passed 16 of 19.",
    ],
)
def s_score(C, t):
    rows = (
        ("Early model", N["early"]["inside"], 6, GREY),
        ("Twin, tuning chip", N["tune"]["inside"], 0, TW),
        ("Twin, two new chips", N["new"]["inside"], 0, TW),
    )
    for r, (l, ok, un, c) in enumerate(rows):
        if t.k < r:
            continue
        y = 205 + r * 120
        n = int(19 * min(1, max(0, (t.s(r) - 0.8) / 2)))
        C.text(56, y - 36, l, 28, 700, c, "lm")
        for i in range(n):
            x = 56 + i * 52
            st = 0 if i < ok else 2 if i >= 19 - un else 1
            C.rect(
                x,
                y - 12,
                44,
                44,
                c if st == 0 else WHITE,
                7,
                line=c if st == 0 else "#b3261e" if st == 1 else RULE,
                lw=3,
            )
            if st == 0:
                C.tick(x + 22, y + 10, 16, WHITE, 5)
            elif st == 1:
                C.cross(x + 22, y + 10, 15, "#b3261e", 5)
            else:
                C.text(x + 22, y + 10, "?", 24, 600, MID, "mm")
        if n == 19:
            C.text(1066, y + 10, f"{ok} of {19 - un}", 40, 750, c, "lm")
    C.note("One chip carries four organoids. ?: not measured.")


@scene(
    4,
    "It stays calm",
    [
        "With learning on, the early model ran away. The twin did not.",
        "In one-hour runs, none of 8 organoids ran away. Six passed fully.",
    ],
)
def s_calm(C, t):
    if t.k == 0:
        g = t.p(0, 1, 1.8)
        C.text(56, 158, "Firing with learning on, compared with learning off", 28, 600, INK, "lm")
        x = 360
        ww = 96
        C.line([(x + ww, 196), (x + ww, 480)], INK, 3)
        C.text(x + ww, 508, "same as learning off", 24, 600, GREY, "mm")
        for y, l, v, c in ((230, "Early model, 2 min", N["run_x"], "#b3261e"), (370, "Twin, 10 min", N["twin_x"], TW)):
            C.text(x - 20, y + 38, l, 28, 650, INK, "rm")
            C.rect(x, y, ww * v * g, 76, c, 4)
            C.text(x + ww * v * g + 20, y + 38, f"{v:.1f} times", 42, 750, c, "lm") if g >= 1 else None
    else:
        for i in range(8):
            a = ease((t.s(1) - 0.8 - i * 0.25) / 0.4)
            if a <= 0:
                continue
            r, c = divmod(i, 4)
            x = 300 + c * 226
            y = 235 + r * 190
            org(C, x, y, 72, "twin", glow(t.r, 110, seed=i, rate=0.2), 110)
            ok = i not in (3, 6)
            C.dot(x + 70, y + 52, 22, TW if ok else WHITE, TW if ok else GREY, 3)
            C.tick(x + 70, y + 52, 18, WHITE, 5) if ok else C.text(x + 70, y + 51, "~", 32, 700, GREY, "mm")
        C.note(
            "One hour of steady pulses, learning on, on the two chips used in tuning. ~: one of its paths became too weak.",
            640,
            540,
            "ma",
        )


@scene(4, "What it still gets wrong", ["Still wrong: too few small, local events, and bursts that run long."])
def s_miss(C, t):
    for j, (l, f, sc, un, mx) in enumerate(
        (
            ("Events that stay small, out of 100", "local_share", 100, "", 100),
            ("How long a burst lasts, in seconds", "burst_ms", 0.001, " s", 3),
        )
    ):
        y = 230 + j * 180
        F_ = N["feat"][f]
        tw = N["pool"]["vals"][f] * sc
        X = lambda v: 120 + 920 * v / mx
        a = ease((t.t - 1 - j * 2) / 0.8)
        C.text(120, y - 52, l, 30, 650, INK, "lm")
        C.line([(120, y), (1040, y)], MID, 5)
        C.rect(X(F_["p5"] * sc), y - 24, X(F_["p95"] * sc) - X(F_["p5"] * sc), 48, LIVC, 6)
        m = F_["median"] * sc
        C.line([(X(m), y - 30), (X(m), y + 30)], LIV, 7)
        C.text(X(m), y + 54, f"typical real {m:.0f}" if j == 0 else f"typical real {m:.1f} s", 24, 650, LIV, "mm")
        if a > 0:
            C.dot(X(tw), y, 20, TW, WHITE, 4, o=255 * a)
            C.text(X(tw), y + 54, f"twin {tw:.0f}" if j == 0 else f"twin {tw:.1f} s", 26, 700, TW, "mm", o=255 * a)
    C.rect(1085, 196, 34, 34, LIVC, 5)
    C.text(1130, 213, "real range", 22, 600, GREY, "lm")


card(5, "Two studies on 12 new chips")
RAW = RUNS["reply"]
COM = np.interp(np.linspace(0, 1, 200), np.linspace(0.05, 0.95, 10), RAW["0"])
RAR = float(np.mean(RAW["1"]))


def replybar(C, v, c):
    x, y0, h = 1000, 500, 330
    C.rect(x, y0 - h, 104, h, WHITE, 6)
    C.rect(x, y0 - h * v / 24, 104, h * v / 24, c, 6)
    C.text(x + 52, y0 - h * v / 24 + 34, f"{v:.0f}", 40, 750, WHITE, "mm")
    C.text(x + 52, y0 + 28, "spikes in reply", 24, 550, GREY, "mm")


@scene(
    5,
    "Test 1: can it notice something rare?",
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
        lv = (1 + 3 * (v - 15.6) / 5.7) if 0.35 < q < 0.95 else 0
        organ1(C, 520, 342, 165, 0, None if q > 0.45 else q / 0.45, lv, GREY)
        replybar(C, v, GREY)
        C.text(56, 150, f"Tap {int(1 + u * 299)} of 300", 30, 700, GREY, "lm")
    else:
        s = t.s(1)
        q = (s % 1.7) / 1.7
        organ1(C, 520, 342, 165, 1, None if q > 0.4 or s < 0.5 else q / 0.4, 4 if 0.35 < q < 0.9 else 0, RARE)
        replybar(C, RAR, RARE)
    C.note("Average of 12 chips, sped up.")


def lamp(C, x, y, on, a, b):
    C.rect(x, y, 200, 60, RARE if on else WHITE, 10, line=None if on else MID)
    C.text(x + 100, y + 30, a if on else b, 27, 700, WHITE if on else INK, "mm")


@scene(
    5,
    "Test 1: its alarm helps a robot",
    [
        "In this test, a rare tap means the robot is shoved.",
        "A strong reply raises an alarm, and the robot may step.",
        "With its learning rule off, the twin misses the second shove.",
    ],
)
def s_two(C, t):
    v = t.vs
    tt = float(
        np.interp(
            t.r,
            [
                0,
                v[0] + 0.73 * (t.ve[0] - v[0]),
                v[0] + 0.73 * (t.ve[0] - v[0]) + 2.75,
                v[2] + 0.36 * (t.ve[2] - v[2]),
                v[2] + 0.36 * (t.ve[2] - v[2]) + 2.25,
                t.D,
            ],
            [1.1, 2.94, 4.0, 5.94, 7.0, 7.9],
        )
    )
    for j, e in enumerate((e1, e1o)):
        st = stage(f"half{j}", 638, Y1 - 112, 2.6, z=0.5)
        x = j * 642
        q = min(tt, len(e["q"]) / 50)
        C.img(st.shot(pose(e, q), push=push_at(e, q)), x, 112)
        i, p = last(e, q)
        fell = tt >= e["surv"]
        C.text(x + 320, 146, ("Learning on", "Learning rule off")[j], 30, 700, (RARE, GREY)[j], "mm")
        if fell:
            C.rect(x + 30, 186, 200, 60, WHITE, 10, line=MID)
            C.text(x + 130, 216, f"fell at {e['surv']:.1f} s", 28, 700, INK, "mm")
        elif p is not None and 0.04 < q - p[0] / 50 < 1.54:
            lamp(C, x + 30, 186, p[2], "ALARM", "no alarm")
    C.rect(638, 112, 4, Y1 - 112, WHITE)
    C.note(
        f"Chip 14, one of the better runs. The left robot fell later, at {e1['surv']:.1f} s. Average: {N['s1']['live_plastic'][1]:.1f} s against {N['s1']['stdp_off'][1]:.1f} s.",
        640,
        556,
        "ma",
    )


@scene(
    5,
    "Test 1: the result",
    ["It caught 33 of 100 rare taps. Guessing would catch 15.", "It still misses most, but learning clearly helps."],
)
def s_res1(C, t):
    hbars(
        C,
        [
            ("Learning on", round(N["s1"]["live_plastic"][0] * 100), RARE),
            ("Learning rule off", round(N["s1"]["stdp_off"][0] * 100), MID),
            ("Guessing", 15, MID),
        ],
        360,
        190,
        40,
        640,
        step=104,
        h=62,
        g=t.p(0, 1, 1.4),
    )
    C.note("Average of 12 new chips, with 15 false alarms per 100 common taps. The rule is called STDP.")


def paths(C, cx, cy, r, **k):
    organ2(C, cx, cy, r, **k)


def fixbadge(C, ch):
    C.rect(900, 176, 310, 70, WHITE, 10, line=(A, B)[ch], lw=4)
    C.text(1055, 211, ("Knee fix on", "Load fix on")[ch], 30, 700, (A, B)[ch], "mm")


def rob(C, e, tt, ch=None, label=False, hold=0.5):
    st = stage("full", 1280, Y1, 2.7, z=0.70)
    C.img(st.shot(pose(e, tt), push=push_at(e, tt, hold), **kind(e)), 0, 0)
    if label:
        X, Y = st.px(st.d.xpos[st.pel])
        X /= 1.5
        Y /= 1.5
        C.line([(X - 52, Y - 16), (X - 190, Y - 60)], B, 4)
        C.text(X - 200, Y - 62, "20 kg load", 32, 700, B, "rm")
    if ch is not None:
        fixbadge(C, ch)


@scene(
    5,
    "Test 2: can it learn from falls?",
    [
        "This robot carries a hidden 20 kg load.",
        "The louder of two paths picks the fix. Here, the wrong one.",
        "The robot falls. Pulses then weaken the path that chose.",
        "After three falls, trial 5 picks the right fix.",
        "Now the robot stays up for the full 20 seconds.",
    ],
)
def s_learn(C, t):
    s = t.u
    o = t.r - t.u
    v = [x - o for x in t.vs]
    e = [x - o for x in t.ve]
    if t.k == 1:
        s /= max(1, (e[1] - v[1]) / 3.6)
    if t.k == 0:
        rob(C, T11[1], min(0.4, s * 0.08), label=True)
    elif t.k == 1:
        paths(
            C,
            690,
            335,
            180,
            pulse=(s - 0.5) / 1.1 if s > 0.5 else None,
            lA=max(0, min(4, (s - 1.6) * 5)),
            lB=max(0, min(1, (s - 1.6) * 5)),
        )
        C.text(1000, 505, "picks the knee fix", 32, 700, A, "mm") if s > 2.5 else None
    elif t.k == 2:
        if s < v[3] - 0.2:
            rob(C, T11[1], 0.4 + s * 1.05, 0)
        else:
            paths(
                C,
                690,
                335,
                180,
                flash=(0, max(0, min(1, (s - v[3] + 0.1) / 1.5))),
                wA=16 - 6 * ease((s - v[3] - 0.25) / 1.6),
            )
    elif t.k == 3:
        if s < 2.3:
            i = 2 if s < 1.15 else 3
            rob(C, T11[i], 0.95 + (s % 1.15) * 1.05, 0)
            C.text(56, 180, f"Trial {i + 1}", 40, 750, INK, "lm")
        else:
            q = (s - 2.3) * 1.3 / max(1.3, v[4] + 0.8 * (e[4] - v[4]) - 2.3)
            paths(
                C,
                690,
                335,
                180,
                pulse=(q - 0.1) / 0.8 if q > 0.1 else None,
                lA=max(0, min(1, (q - 0.95) * 5)),
                lB=max(0, min(4, (q - 0.95) * 5)),
                wA=8,
            )
            C.text(56, 180, "Trial 5", 40, 750, INK, "lm")
            C.text(1000, 505, "picks the load fix", 32, 700, B, "mm") if q > 1.3 else None
    else:
        rob(C, T11[4], s * 5, 1, hold=0.9)
        C.text(56, 180, f"{min(20, s * 5):.0f} s", 44, 750, INK, "lm")
    C.note(
        {
            0: "Chip 11, trial 2 of 60. In trial 1 it happened to pick the right fix.",
            1: "Nobody tells it what the problem is.",
            2: "Line width is a sketch.",
            3: "Replies are noisy, so one round of pulses may not be enough.",
            4: "Shown at 5x speed. Pink arrows: shoves.",
        }[t.k]
    )


@scene(
    5,
    "Test 2: the result",
    [
        "Coached by its falls, the robot stood in 60 of 100 trials.",
        "With learning off: 52. A small effect, but it held on 12 new chips.",
    ],
)
def s_res2(C, t):
    n = N["s2"]
    hbars(
        C,
        [
            ("Coached by falls", round(n["coached"] * 100), A),
            ("Learning off", round(n["frozen"] * 100), MID),
            ("Random pulses", round(n["random"] * 100), MID),
            ("No fix at all", round(n["nofix"] * 100), MID),
        ],
        360,
        158,
        70,
        640,
        step=92,
        h=56,
        g=t.p(0, 1, 1.4),
    )
    C.note("Halfway through, the hidden problem is swapped. After the swap the gain was too small to be sure of.")


@scene(
    5,
    "What did not work",
    [
        "The twin could not balance the robot directly: 0 of 40 tries.",
        "In a pole-balancing game, learning did not help.",
    ],
)
def s_fail(C, t):
    for j, x in enumerate((56, 660)):
        if t.k < j:
            continue
        C.rect(x, 150, 564, 370, WHITE, 12)
    C.text(338, 196, "Balancing the robot directly", 28, 650, GREY, "mm")
    C.text(338, 330, "0 of 40", 92, 780, "#b3261e", "mm")
    C.text(338, 420, "stayed up for 20 seconds", 28, 550, GREY, "mm")
    if t.k >= 1:
        C.text(942, 196, "Pole balancing, average time", 28, 650, GREY, "mm")
        a = 0.16 * math.sin(t.r * 2.4)
        bx = 1100 + 20 * math.sin(t.r * 2.4 + 1)
        C.rect(bx - 44, 440, 88, 32, INK, 6)
        C.line([(bx, 440), (bx + 120 * math.sin(a), 440 - 120 * math.cos(a))], YEL, 11)
        for i, (l, v, c) in enumerate((("Learning off", N["pole_off"], INK), ("Learning on", N["pole_on"], GREY))):
            C.text(700, 280 + i * 90, l, 28, 600, c, "lm")
            C.text(700, 316 + i * 90, f"{v:.1f} s", 42, 750, c, "lm")


@scene(
    5,
    "Where this leaves us",
    [
        "All of this is simulation. Nothing has run on a living organoid yet.",
        "But now we have a twin to try ideas on first.",
    ],
)
def s_end(C, t):
    monitor(C, 150, 170, 400, 300)
    org(C, 350, 320, 120, "twin", glow(t.r, 170, rate=0.3), 170, elec=1)
    C.text(350, 540, "our twin: ready to use", 28, 650, TW, "mm")
    C.dash(600, 320, 600 + 190 * (1 if t.k == 1 else 0.999), 320, INK if t.k == 1 else MID, 8, 20, 16)
    C.d.polygon(
        [(830 * 3, 320 * 3), (798 * 3, 300 * 3), (798 * 3, 340 * 3)], fill=rgb(INK if t.k == 1 else MID) + (255,)
    )
    C.text(705, 280, "next step", 28, 700, INK if t.k == 1 else GREY, "mm")
    org(C, 1000, 320, 135, "liv", glow(t.r, 170, rate=0.3) * (1 if t.k == 1 else 0.0), 170, elec=1)
    C.text(1000, 540, "a living organoid", 28, 650, LIV, "mm")


def credits(C, t):
    C.text(640, 96, "Data and credits", 48, 750, INK, "mm")
    L = [
        (
            "Real recordings behind the checks and the real numbers",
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


def spoken(sc):
    if sc["name"] == "credits":
        return []
    return [SAY.get(x, x) for x in sc["subs"]] or [CARD[sc["name"]]]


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
