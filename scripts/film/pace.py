import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/film"
TAKES = Path(__file__).with_name("takes.json")
SPEECH = json.loads(TAKES.read_text())
FPS, CREDITS = 30, 8.0

LEAD, TAIL, PRE = 0.30, 0.5, 0.15
PAD_IN, PAD_OUT = 0.06, 0.18
GAP_MIN, GAP_MAX = 0.50, 0.70
CALM = ("title s_what s_talk s_goal card1 s_need s_gap card2 s_hidden s_wrong s_run s_take card3 s_cell s_exam s_rule "
        "s_lock").split()
CALM_GAP, CALM_LEAD, CALM_TAIL = 0.40, 0.20, 0.45

PLAN = {
    "title": dict(lead=0.7, tail=0.75),
    **{f"card{i}": dict(lead=0.30, tail=0.5) for i in range(1, 6)},
    "s_what": dict(busy=[4.5, 1.6]),
    "s_talk": dict(busy=[3.2, 3.9, 5.2], tail=0.55),
    "s_goal": dict(tail=1.1),
    "s_need": dict(busy=[3.7, 2.4], tail=0.55),
    "s_gap": dict(busy=[4.5, 1.5, 3.0], tail=0.75),
    "s_hidden": dict(busy=[2.6], tail=0.8),
    "s_wrong": dict(busy=[6.0, 3.0], gap={0: 0.7}, tail=0.7),
    "s_run": dict(gap={0: 0.7}, tail=0.75),
    "s_take": dict(busy=[1.0, 3.0], tail=0.85),
    "s_cell": dict(busy=[6.0], tail=0.7),
    "s_exam": dict(busy=[3.6, 3.1], tail=0.55),
    "s_rule": dict(busy=[5.2, 3.5], tail=0.5),
    "s_lock": dict(busy=[2.3], tail=0.7),
    "s_real": dict(tail=0.8),
    "s_score": dict(busy=[2.8, 2.8, 2.8], tail=0.95),
    "s_calm": dict(busy=[2.8, 3.0], tail=0.65),
    "s_miss": dict(busy=[3.8], tail=1.25),
    "s_rare": dict(busy=[6.5, 3.0], tail=0.55),
    "s_two": dict(gap={1: 0.8}, tail=1.4),
    "s_res1": dict(busy=[2.4, 1.0], gap={0: 0.7}, tail=0.8),
    "s_learn": dict(gap={0: 0.6, 1: 0.8, 2: 0.95, 3: 1.2, 4: 0.75}, pre={2: 0.35, 3: 0.9, 4: 0.3}, tail=1.5),
    "s_res2": dict(busy=[2.4, 1.0], gap={0: 0.7}, tail=1.0),
    "s_fail": dict(busy=[1.0, 1.0], gap={0: 0.65}, tail=0.75),
    "s_end": dict(busy=[1.0, 2.0], gap={0: 0.7}, tail=1.7),
}


def layout(name):
    if name == "credits":
        return dict(start=[0.0], dur=[CREDITS], total=CREDITS, on=[], off=[], clips=[], gaps=[], busy=[1.0], parts=[])
    more_gap, more_lead, more_tail = (CALM_GAP, CALM_LEAD, CALM_TAIL) if name in CALM else (0.0, 0.0, 0.0)
    plan, take = PLAN[name], SPEECH["scenes"][name]
    parts = [(k, p) for k, line in enumerate(take["lines"]) for p in line.split("|")]
    length, cuts = take["len"], take["cuts"]
    edges = [0.0, *[(a + b) / 2 for a, b in cuts], length]
    shift = plan.get("lead", LEAD) + more_lead - PAD_IN
    clips, on, off, gaps = [], [], [], []
    for j in range(len(parts)):
        first = PAD_IN if j == 0 else cuts[j - 1][1]
        last = length - PAD_OUT if j == len(parts) - 1 else cuts[j][0]
        clips.append((edges[j], edges[j + 1], edges[j] + shift))
        on.append(first + shift)
        off.append(last + shift)
        if j < len(cuts):
            spoken = cuts[j][1] - cuts[j][0]
            gap = plan.get("gap", {}).get(j, min(GAP_MAX, max(GAP_MIN, spoken))) + more_gap
            shift += gap - spoken
            gaps.append(gap)
    opens = [next(j for j, (k, _) in enumerate(parts) if k == q) for q in range(len(take["lines"]))]
    total = round((off[-1] + plan.get("tail", TAIL) + more_tail) * FPS) / FPS
    start = [0.0, *[on[j] - plan.get("pre", {}).get(q, PRE) for q, j in enumerate(opens) if q]]
    dur = [b - a for a, b in zip(start, [*start[1:], total])]
    return dict(start=start, dur=dur, total=total, on=on, off=off, clips=clips, gaps=gaps,
                busy=plan.get("busy", [1.0] * len(start)), parts=[p for _, p in parts])


class Clock:
    def __init__(self, name, now):
        p = layout(name)
        self.r, self.D, self.vs, self.ve = now, p["total"], p["on"], p["off"]
        self.k = max(i for i, a in enumerate(p["start"]) if a <= now + 1e-9)
        self.u = now - p["start"][self.k]
        settle = 0.3
        speed = max(1.0, (p["busy"][self.k] - 1) / (p["dur"][self.k] - settle - 0.3))
        drawn = self.u / settle if self.u < settle else 1 + (self.u - settle) * speed
        self.t = 100.0 * self.k + drawn

    def s(self, k):
        return self.t - 100.0 * k

    def p(self, k, delay=1.0, dur=1.0):
        return ease((self.s(k) - delay) / dur)


def ease(u):
    u = max(0, min(1, u))
    return u * u * (3 - 2 * u)
