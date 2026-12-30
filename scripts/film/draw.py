import json
import math
import os
import pickle
import sys

os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pace import OUT, ROOT

sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

W, H = 1280, 720
OW, OH = 1920, 1080
Y1 = 590
INK, GREY, MID, PALE, RULE, WHITE = "#14171c", "#565d68", "#8b929c", "#eef1f4", "#d5d9de", "#ffffff"
A, B, RARE = "#1d5fd1", "#c85400", "#a3277f"
LIV, LIVT, LIVC = "#b8456b", "#fbeaf0", "#dba9ba"
TW, TWT, TWC = "#0b7580", "#dff1f2", "#8fc4c9"
BRK, BRKC = "#5a45a8", "#b9b0dc"
GROUPS = ("#0b7580", "#4c8f4f", "#4a78b5")
YEL = "#f2b705"
FONT = str(OUT / "Inter.ttf")
CACHE = {}
_fonts = {}
_model = None
_fov = {}


def rgb(h):
    return tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))


def model():
    global _model
    if _model is None:
        import adaptation_slot as AS

        AS._E["envs"] = {}
        env = AS.env_for("nominal")
        m = env.robot.model
        for i in range(m.ntex):
            a = m.tex_adr[i]
            n = m.tex_height[i] * m.tex_width[i] * m.tex_nchannel[i]
            if m.tex_type[i] == 2:
                m.tex_data[a : a + n] = np.tile(np.array(rgb(PALE), np.uint8), n // 3)
            elif i == 1:
                t = m.tex_data[a : a + n].astype(float).reshape(-1, 3).mean(1)
                t = (t - t.min()) / (np.ptp(t) + 1e-9)
                t = np.clip(t, 0, 1)
                m.tex_data[a : a + n] = np.repeat((150 + 9 * (t > 0.5)).astype(np.uint8), 3) + np.tile(
                    np.array([0, 3, 7], np.uint8), n // 3
                )
        m.vis.rgba.haze[:] = [*[v / 255 for v in rgb(PALE)], 1]
        m.vis.rgba.fog[:] = [*[v / 255 for v in rgb(PALE)], 1]
        m.mat_rgba[m.mat("groundplane").id] = [0.80, 0.81, 0.83, 1]
        m.mat_reflectance[:] = 0
        m.mat_specular[:] = 0.15
        for i in range(m.ngeom):
            if m.geom_group[i] != 3 and i != 0:
                m.geom_matid[i] = -1
                m.geom_rgba[i] = [0.25, 0.28, 0.33, 1]
        m.vis.headlight.ambient[:] = 0.42
        m.vis.headlight.diffuse[:] = 0.42
        m.vis.headlight.specular[:] = 0.1
        m.vis.quality.shadowsize = 4096
        m.vis.global_.offwidth = max(1920, m.vis.global_.offwidth)
        m.vis.global_.offheight = max(1080, m.vis.global_.offheight)
        _model = m
    return _model


class Stage:
    def __init__(s, w, h, dist=2.7, az=135, el=-10, z=0.62):
        s.m = model()
        s.fov = _fov.setdefault("f", float(s.m.vis.global_.fovy))
        s.d = mujoco.MjData(s.m)
        s.w, s.h = w, h
        s.r = mujoco.Renderer(s.m, h, w, max_geom=4000)
        s.c = mujoco.MjvCamera()
        s.c.distance, s.c.azimuth, s.c.elevation = dist, az, el
        s.z = z
        s.look = None
        s.o = mujoco.MjvOption()
        s.pel = s.m.body("pelvis_link").id
        s.kn = [s.m.body(n).id for n in ("left_knee_link", "right_knee_link")]

    def _geom(s, t, size, pos, mat, c, o=1.0):
        g = s.r.scene.geoms[s.r.scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            t,
            np.array(size, float),
            np.array(pos, float),
            np.array(mat, float).ravel(),
            np.array([*[v / 255 for v in rgb(c)], o], np.float32),
        )
        g.specular = 0.1
        s.r.scene.ngeom += 1
        return g

    def extras(s, load, knees, push, off=(0, 0)):
        O = np.array([off[0], off[1], 0.0])
        X = s.d.xmat[s.pel].reshape(3, 3)
        p = s.d.xpos[s.pel] + O
        if load:
            s._geom(mujoco.mjtGeom.mjGEOM_BOX, [0.085, 0.13, 0.11], p + X @ np.array([-0.19, 0, 0.06]), X, B)
        if knees:
            for k in s.kn:
                s._geom(mujoco.mjtGeom.mjGEOM_SPHERE, [0.082, 0, 0], s.d.xpos[k] + O, np.eye(3), A, 0.95)
        if push is not None:
            f = np.array([*push, 0.0])
            n = f / np.linalg.norm(f)
            e = p + np.array([0, 0, 0.12]) - n * 0.18
            b = e - n * 0.62
            g = s._geom(mujoco.mjtGeom.mjGEOM_ARROW, [0.035, 0.035, 0.62], b, np.eye(3), RARE)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.045, b, e)

    def shot(s, q, load=False, knees=False, push=None, follow=True):
        s.m.vis.global_.fovy = s.fov
        s.d.qpos[:] = q
        mujoco.mj_forward(s.m, s.d)
        if s.look is None or not follow:
            s.look = np.array([q[0], q[1]], float) if s.look is None else s.look
        else:
            s.look += 0.12 * (np.array(q[:2]) - s.look)
        s.c.lookat[:] = [s.look[0], s.look[1], s.z]
        s.r.update_scene(s.d, camera=s.c, scene_option=s.o)
        s.extras(load, knees, push)
        return s.r.render()

    def px(s, p):
        a, b = s.r.scene.camera[0], s.r.scene.camera[1]
        o = (a.pos + b.pos) / 2
        f = a.forward
        u = a.up
        r = np.cross(f, u)
        d = np.array(p) - o
        k = a.frustum_near / np.dot(d, f)
        hh = (a.frustum_top - a.frustum_bottom) / 2
        cy = (a.frustum_top + a.frustum_bottom) / 2
        hw = hh * s.w / s.h
        return (np.dot(d, r) * k / hw + 1) / 2 * s.w, (1 - (np.dot(d, u) * k - cy) / hh) / 2 * s.h


def J(p):
    return json.load(open(ROOT / "outputs" / p))


def nums():
    n = {}
    r = {x["stdp_scale"]: x for x in J("cartpole_replication/drift.json")}
    n["run_on"] = r[1.0]["hz_per_electrode_10s"]
    n["run_off"] = r[0.0]["hz_per_electrode_10s"]
    n["gain_on"] = r[1.0]["gain_60s"][-1]
    n["gain_off"] = r[0.0]["gain_60s"][-1]
    n["run_x"] = float(np.mean(n["run_on"][-6:]) / np.mean(n["run_off"][-6:]))
    c = J("twin_card/card.json")
    n["feat"] = {f["feature"]: f["real"] for f in c["features"]}
    n["early"] = c["base_model"]["verdict"]
    n["early_score"] = c["base_model"]["score"]
    b = J("stage2ab_bracket_v2/stage2ab_bracket.json")["cards"]["b2_a6_mid"]
    n["tune"], n["tune2"] = b["seed0"], b["seed1"]
    n["pool"] = b["pooled"]
    n["new"] = J("stage2c_holdout_v2/stage2c_holdout.json")["holdout_cards"]["pooled_unseen"]
    d = J("app1_confirm_v2/app1_confirm.json")["result"]
    n["s2"] = {k: v["full_late"] for k, v in d["by_mode"].items()}
    n["direct"] = J("app4b_vestibular_v2/app4b_vestibular.json")
    v3 = lambda p: J(f"v3_suite/{p}.json")  # noqa: E731
    h = v3("exp3_endurance/60m/exp3_60m")["rev_mir_05"]
    n["hour"] = (h["runaways"], h["passing_50"], h["total_wells"])
    n["hour_org"] = list(h["hour_rel_50"]["organoids"].values())
    n["long"] = v3("exp3_endurance/180m/exp3_180m")["rev_mir_05"]
    n["swap"] = {k: v["by_cond"] for k, v in v3("exp1_transplant/exp1_transplant")["result"]["by_delay"].items()}
    n["which"] = {k: v["on_auc_a7"] for k, v in v3("exp2_ablation/exp2_ablation")["result"]["by_arm"].items()}
    first = [J(f"reservoir/stand_push_mea_{m}_s0/summary.json")["eval"] for m in ("mcs60", "grid256", "hd1024")]
    n["first"] = [e["survived_s"] for x in first for e in x if e["fell"]]
    n["dec"] = [sum(s >= 20 for s in J(f"dagger/stand_push_{m}_mlp_eff/eval_none.json")["survived_s"])
                for m in ("mea_gpu_20k_grid256_w6_s0", "none_gpu_20k_hd1024_w1_s0")]
    n["surprise"] = v3("exp4_deviance/exp4_deviance")["result"]["late_all_wells"]["raw_dec"]
    n["choice"] = v3("exp5_reversal/exp5_reversal")["result"]["by_mode"]
    return n


N = nums()


class Canvas:
    def __init__(s, bg=PALE):
        s.base = Image.new("RGB", (OW, OH), bg)
        s.new()

    def new(s):
        s.im = Image.new("RGBA", (OW * 2, OH * 2), (0, 0, 0, 0))
        s.d = ImageDraw.Draw(s.im)

    def flush(s):
        o = s.im.reduce(2)
        s.base.paste(o, (0, 0), o.getchannel("A"))
        s.new()

    def img(s, a, x, y):
        s.base.paste(Image.fromarray(a), (int(x * 1.5), int(y * 1.5)))

    def f(s, size, w):
        k = ("3", size, w)
        if k not in _fonts:
            f = ImageFont.truetype(FONT, int(round(size * 3)))
            f.set_variation_by_axes([min(32, max(14, size)), w])
            _fonts[k] = f
        return _fonts[k]

    def text(s, x, y, t, size=30, w=500, c=INK, a="la", o=255):
        s.d.text((x * 3, y * 3), t, font=s.f(size, w), fill=rgb(c) + (int(o),), anchor=a)

    def width(s, t, size, w):
        return s.f(size, w).getlength(t) / 3

    def lines(s, t, size, w, maxw):
        ws = t.split()
        if s.width(t, size, w) <= maxw:
            return [t]
        best = None
        for i in range(1, len(ws)):
            a, b = " ".join(ws[:i]), " ".join(ws[i:])
            m = max(s.width(a, size, w), s.width(b, size, w))
            if best is None or m < best[0]:
                best = (m, [a, b])
        return best[1]

    def rect(s, x, y, w, h, c, r=0, o=255, line=None, lw=3):
        s.d.rounded_rectangle(
            (x * 3, y * 3, (x + w) * 3, (y + h) * 3),
            r * 3,
            fill=None if c is None else rgb(c) + (int(o),),
            outline=None if line is None else rgb(line) + (int(o),),
            width=int(lw * 3),
        )

    def line(s, p, c, w, o=255, cap=True):
        q = [(x * 3, y * 3) for x, y in p]
        s.d.line(q, fill=rgb(c) + (int(o),), width=max(1, int(w * 3)), joint="curve")
        if cap and o == 255:
            r = w * 1.5
            for x, y in (q[0], q[-1]):
                s.d.ellipse((x - r, y - r, x + r, y + r), fill=rgb(c) + (int(o),))

    def dash(s, x0, y0, x1, y1, c, w, on=14, off=12):
        L = math.hypot(x1 - x0, y1 - y0)
        u = 0
        while u < L:
            v = min(L, u + on)
            s.line(
                [(x0 + (x1 - x0) * u / L, y0 + (y1 - y0) * u / L), (x0 + (x1 - x0) * v / L, y0 + (y1 - y0) * v / L)],
                c,
                w,
                cap=False,
            )
            u = v + off

    def dot(s, x, y, r, c, line=None, lw=3, o=255):
        s.d.ellipse(
            ((x - r) * 3, (y - r) * 3, (x + r) * 3, (y + r) * 3),
            fill=None if c is None else rgb(c) + (int(o),),
            outline=None if line is None else rgb(line) + (int(o),),
            width=int(lw * 3),
        )

    def arcs(s, x, y, n, c, r0=14, step=15, w=6):
        for i in range(int(math.ceil(max(0, n)))):
            o = 255 * min(1, n - i)
            r = r0 + i * step
            s.d.arc(
                ((x - r) * 3, (y - r) * 3, (x + r) * 3, (y + r) * 3), -45, 45, fill=rgb(c) + (int(o),), width=int(w * 3)
            )

    def arrow(s, x0, y0, x1, y1, c, w=8, hd=20):
        L = math.hypot(x1 - x0, y1 - y0) or 1
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        bx, by = x1 - ux * hd, y1 - uy * hd
        s.line([(x0, y0), (bx, by)], c, w)
        s.d.polygon(
            [
                (x1 * 3, y1 * 3),
                ((bx - uy * hd * 0.62) * 3, (by + ux * hd * 0.62) * 3),
                ((bx + uy * hd * 0.62) * 3, (by - ux * hd * 0.62) * 3),
            ],
            fill=rgb(c) + (255,),
        )

    def tick(s, x, y, r, c=TW, w=5):
        s.line([(x - r * 0.55, y), (x - r * 0.12, y + r * 0.45), (x + r * 0.6, y - r * 0.5)], c, w)

    def cross(s, x, y, r, c="#b3261e", w=5):
        s.line([(x - r * 0.45, y - r * 0.45), (x + r * 0.45, y + r * 0.45)], c, w)
        s.line([(x - r * 0.45, y + r * 0.45), (x + r * 0.45, y - r * 0.45)], c, w)

    def note(s, t, x=56, y=556, a="la", c=GREY):
        s.text(x, y, t, 21, 480, c, a)


def cells(n, seed=3):
    g = np.random.default_rng(seed)
    i = np.arange(n) + 0.5
    r = np.sqrt(i / n) * 0.9
    th = i * 2.399963
    p = np.c_[r * np.cos(th), r * np.sin(th)] + g.normal(0, 0.5 / np.sqrt(n), (n, 2))
    d = np.hypot(*p.T)
    return p * np.minimum(1, 0.945 / np.maximum(d, 1e-9))[:, None]


CE = {n: cells(n) for n in (110, 170, 260, 900)}
EL = np.array([(-0.5, -1), (0.5, -1), (-1.5, 0), (-0.5, 0), (0.5, 0), (1.5, 0), (-0.5, 1), (0.5, 1)]) * 0.48


def glow(t, n, seed=1, rate=0.16, dur=0.35):
    g = np.random.default_rng(seed)
    per = g.uniform(0.6, 1.6, n) / rate
    ph = g.uniform(0, 1, n) * per
    return np.clip(1 - ((t + ph) % per) / dur, 0, 1)


def mix(a, b, u):
    a, b = rgb(a), rgb(b)
    return "#%02x%02x%02x" % tuple(int(a[i] + (b[i] - a[i]) * max(0, min(1, u))) for i in range(3))


def org(C, cx, cy, r, kind="liv", fire=None, n=170, elec=0.0, show=1.0, hot=None, size=None):
    main, bg, cc = (
        (LIV, LIVT, LIVC) if kind == "liv" else (TW, TWT, TWC) if kind == "twin" else (GREY, WHITE, "#c3c9d1")
    )
    P = CE[n]
    k = int(n * show)
    rr = r * (0.25 + 0.75 * math.sqrt(max(show, 0.001)))
    C.dot(cx, cy, rr, bg, main, 3)
    d = size or r * 1.05 / math.sqrt(n) * 0.78
    for i in range(k):
        f = 0 if fire is None else fire[i]
        C.dot(cx + P[i, 0] * r, cy + P[i, 1] * r, d * (1 + 0.35 * f), mix(cc, main, f))
    if elec > 0:
        for i, (x, y) in enumerate(EL):
            h = hot is not None and hot[i] > 0
            C.dot(cx + x * r, cy + y * r, max(6, r * 0.062), YEL if h else WHITE, INK, max(2, r * 0.016), o=255 * elec)


def twin():
    if "twin" not in CACHE:
        CACHE["twin"] = dict(np.load(OUT / "twin.npz"))
    return CACHE["twin"]


def turn(P, cx, cy, s, yaw, tilt=0.5):
    x = P[:, 0] * math.cos(yaw) - P[:, 1] * math.sin(yaw)
    y = P[:, 0] * math.sin(yaw) + P[:, 1] * math.cos(yaw)
    return cx + s * x, cy + s * (y * math.sin(tilt) - P[:, 2] * math.cos(tilt)), y


def flash(now, fade=130.0):
    z = twin()
    a, b = np.searchsorted(z["t"], (now - fade, now))
    f = np.zeros(len(z["pos"]))
    np.maximum.at(f, z["cell"][a:b].astype(int), 1 - (now - z["t"][a:b]) / fade)
    return f


def specks(C, X, Y, col, r, order=None):
    e = C.d.ellipse
    X, Y, R = X * 3, Y * 3, np.broadcast_to(np.asarray(r, float) * 3, X.shape)
    for i in range(len(X)) if order is None else order:
        e((X[i] - R[i], Y[i] - R[i], X[i] + R[i], Y[i] + R[i]), fill=col[i])


def blend(a, b, u):
    a, b = np.array(a, float), np.array(b, float)
    return [(int(q[0]), int(q[1]), int(q[2]), 255) for q in a + (b - a) * np.clip(np.asarray(u), 0, 1)[:, None]]


WEB = cells(16, seed=5) * 0.84
_far = np.hypot(*(WEB[:, None] - WEB[None]).transpose(2, 0, 1))
WEB_LINKS = sorted({tuple(sorted((i, int(j)))) for i in range(16) for j in _far[i].argsort()[1:4]})


def web(C, cx, cy, r, c, w=5, width=None, o=255):
    for k, (i, j) in enumerate(WEB_LINKS):
        q = w if width is None else width[k]
        C.line([(cx + WEB[a][0] * r, cy + WEB[a][1] * r) for a in (i, j)], c, q, o=o, cap=False)


def nodes(C, cx, cy, r, c, line=INK, size=11):
    for x, y in WEB:
        C.dot(cx + x * r, cy + y * r, size, c, line, 3)


def wave(P, e, s, speed=1.6, w=0.28):
    d = np.hypot(P[:, 0] - EL[e][0], P[:, 1] - EL[e][1])
    return np.clip(1 - np.abs(d - s * speed) / w, 0, 1) * np.clip(1.25 - d, 0, 1) if s > 0 else np.zeros(len(P))


RUNS = pickle.load(open(OUT / "episodes.pkl", "rb"))
PC, PN = [A, B], ["A", "B"]


def pose(e, t):
    return e["q"][max(0, min(len(e["q"]) - 1, int(t * 50)))]


def push_at(e, t, hold=0.5):
    for p in e["push"]:
        if p[0] / 50 - 0.12 <= t < p[0] / 50 + hold:
            return p[1]
    return None


def kind(e):
    return dict(load=e["meta"].get("cond", "")[:3] == "pay", knees=e["meta"].get("cond", "")[:3] == "kne")


def last(e, t):
    r = [(i, p) for i, p in enumerate(e["push"]) if p[0] / 50 <= t]
    return r[-1] if r else (None, None)


def tube(C, x, y, w, k, width, name, hl=False):
    C.line([(x, y), (x + w, y)], PC[k], width)
    if name:
        C.text(x - 26, y, name, 26, 700 if hl else 600, PC[k], "rm")


def organ1(C, cx, cy, r, spot, tapu, level, col):
    C.dot(cx, cy, r, WHITE, INK, 4)
    P = [(-22, -26), (8, -34), (28, -12), (-34, 2), (-4, -6), (18, 14), (-20, 24), (6, 34)]
    Eg = [(0, 1), (1, 2), (0, 4), (3, 4), (4, 5), (2, 5), (3, 6), (6, 7), (5, 7), (4, 6)]
    k = r / 55
    for a, b in Eg:
        C.line([(cx + P[a][0] * k, cy + P[a][1] * k), (cx + P[b][0] * k, cy + P[b][1] * k)], RULE, 4)
    for x, y in P:
        C.dot(cx + x * k, cy + y * k, 8, MID)
    ys = [cy + r * 0.55, cy - r * 0.55]
    xs = cx - r * 0.83
    for j, (y, c, n) in enumerate(((ys[0], GREY, "common spot"), (ys[1], RARE, "rare spot"))):
        C.dot(xs, y, 13, c)
        C.text(xs - 120, y + (42 if j == 0 else -42), n, 22, 600, c, "mm")
    if tapu is not None:
        C.arrow(xs - 120 + tapu * 18, ys[spot], xs - 22 + tapu * 4, ys[spot], col, 9, 24)
    if level:
        C.arcs(cx + r + 10, cy, level, col, r0=24, step=22, w=9)


def organ2(C, cx, cy, r, wA=16, wB=16, lA=0, lB=0, pulse=None, names=True, flash=None):
    C.dot(cx, cy, r, WHITE, INK, 4)
    for k, (dy, w, l) in enumerate(((-0.42 * r, wA, lA), (0.42 * r, wB, lB))):
        x0, x1 = cx - r * 1.25, cx + r * 1.25
        y = cy + dy
        tube(C, x0, y, x1 - x0, k, w, ("Path A: knee fix", "Path B: load fix")[k] if names else PN[k])
        if pulse is not None and 0 <= pulse <= 1:
            C.dot(x0 + (x1 - x0) * pulse, y, 15, "#f7c600", INK, 3)
        if l:
            C.arcs(x1 + 8, y, l, PC[k], r0=20, step=17, w=7)
    if flash is not None:
        k, u = flash
        y = cy + (-0.42 if k == 0 else 0.42) * r
        n = int(u * 15) + 1
        for i in range(15):
            x = cx - r * 1.05 + i * r * 2.1 / 14
            if i < n:
                C.line([(x, y - 30), (x, y - 52)], INK, 5)
        C.text(cx + r * 1.25 + 30, y, f"{min(n, 15)} pulse pairs", 24, 700, INK, "lm")
