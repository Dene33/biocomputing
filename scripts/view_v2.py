from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptation_slot as AS  # noqa: E402
import app1_asimov_adapt_v2 as A1  # noqa: E402
import app1_confirm_v2 as A1C  # noqa: E402
import app2_confirm_v2 as A2C  # noqa: E402
import app2_ssa_push_v2 as A2  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import tier2_opt1_v2 as TO1  # noqa: E402

from biocompute.train.tasks import make_task  # noqa: E402


def find_map(seed: int):
    for d in (Path("outputs/app2_confirm_v2"), Path("outputs/app1_confirm_v2"), Path("outputs/app1_asimov_adapt_v2")):
        st = S2B.map_stem_p(A2.ARM_NAME, A2.ARM_PARAMS, seed, A2.PROTO_MAP, {})
        if (d / "jobs" / f"{st}.json").exists() and (d / "jobs" / f"{st}.rest_raw.npy").exists():
            return S2B.load_map_p(d, A2.ARM_NAME, A2.ARM_PARAMS, seed, A2.PROTO_MAP, {})
    out = Path("outputs/view_v2/maps")
    out.mkdir(parents=True, exist_ok=True)
    S2B._safe_map_p((A2.ARM_NAME, A2.ARM_PARAMS, seed, A2.PROTO_MAP, {}, str(out)))
    return S2B.load_map_p(out, A2.ARM_NAME, A2.ARM_PARAMS, seed, A2.PROTO_MAP, {})


def fs8_layout(xy: np.ndarray) -> np.ndarray:
    pts = xy.copy()
    per = 8
    xs = [0.0, 950.0, 0.0, 950.0]
    ys = [750.0, 750.0, 0.0, 0.0]
    for w in range(4):
        sl = slice(w * per, (w + 1) * per)
        c0 = pts[sl].mean(0)
        pts[sl, 0] = pts[sl, 0] - c0[0] + xs[w]
        pts[sl, 1] = pts[sl, 1] - c0[1] + ys[w]
    return pts


def draw_mea(ax, xy4: np.ndarray, counts32: np.ndarray, quads: list, stim_chs: list[int], title: str):
    vmax = max(3.0, float(np.max(counts32)))
    ax.scatter(xy4[:, 0], xy4[:, 1], c=counts32, s=150, cmap="magma", vmin=0.0, vmax=vmax, edgecolors="#444", linewidths=0.7)
    for w, q in enumerate(quads):
        if q is None:
            continue
        for k, col in ((0, "#00d4ff"), (1, "#ff6bd6")):
            e = 8 * w + q["enc"][k]
            d = 8 * w + q["dec"][k]
            ax.scatter([xy4[e, 0]], [xy4[e, 1]], s=230, facecolors="none", edgecolors=col, linewidths=1.8, marker="o")
            ax.scatter([xy4[d, 0]], [xy4[d, 1]], s=210, facecolors="none", edgecolors=col, linewidths=1.8, marker="s")
        c0 = xy4[8 * w:8 * w + 8].mean(0)
        ax.text(c0[0], c0[1] - 320.0, f"Org {w}", color="#ddd", ha="center", va="top", fontsize=8)
    if stim_chs:
        ax.scatter(xy4[stim_chs, 0], xy4[stim_chs, 1], s=140, c="#ffe600", marker="x", linewidths=2.2)
    ax.set_xlim(-450, 1400)
    ax.set_ylim(-450, 1180)
    ax.set_aspect("equal")
    ax.set_facecolor("#12141a")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, color="#f0f0f0", fontsize=9.5, pad=4)


def draw_raster(ax, spikes: list[tuple[float, np.ndarray]], markers: list[tuple[float, str]], t_now: float, win_s: float,
                title: str):
    t0 = max(0.0, t_now - win_s)
    ts, cs = [], []
    for t_spk, ch_spk in spikes:
        if t_spk >= t0 - 0.05 and len(ch_spk):
            ts.append(np.full(len(ch_spk), t_spk))
            cs.append(ch_spk)
    if ts:
        ax.scatter(np.concatenate(ts), np.concatenate(cs), s=3.0, c="#7ef9ff", alpha=0.85, linewidths=0)
    for tm, col in markers:
        if t0 <= tm <= t_now + 0.05:
            ax.axvline(tm, color=col, linewidth=1.2, alpha=0.8)
    for b in (7.5, 15.5, 23.5):
        ax.axhline(b, color="#333846", linewidth=0.8, linestyle="--")
    ax.set_xlim(t0, max(win_s, t_now))
    ax.set_ylim(-0.8, 31.8)
    ax.set_yticks([3.5, 11.5, 19.5, 27.5])
    ax.set_yticklabels(["O0", "O1", "O2", "O3"], color="#ccc", fontsize=8)
    ax.tick_params(axis="x", colors="#ccc", labelsize=8)
    ax.set_facecolor("#12141a")
    ax.set_title(title, color="#f0f0f0", fontsize=9.5, pad=4)


def prep_app2_arm(arm: str, seed: int, std_k: int, adapt_events: int, mp: dict, targets: torch.Tensor):
    pz = dict(A2C.PROTO_CONFIRM)
    quads = mp["quads"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    params = A2.DEAD_PARAMS if arm == "dead" else A2.ARM_PARAMS
    dev, wpack = S2B.build_dev_params(params, seed, pz["warm_s"], pz["chunk_ms"], {})
    c = dev.culture
    amp = pz["charge_pc"] / S1.F.MAX_PC
    prev_T, prev_CH = np.zeros(0, float), np.zeros(0, int)

    def run_ev(k: int, dur_ms: float):
        nonlocal prev_T, prev_CH
        chans = [8 * w + q["enc"][k] for w, q in enumerate(quads) if q is not None]
        t_ev = float(c.t_ms)
        if chans:
            n = len(chans)
            T2.deliver_pulses(dev, chans * 2, [0.0] * n + [pz["pulse_gap_ms"]] * n, [amp] * (2 * n))
        b = dev.step(dur_ms)
        T, CH = t_ev + b.times_ms, b.channels.astype(int)
        Tw = np.concatenate([prev_T, T]) if len(prev_T) else T
        CHw = np.concatenate([prev_CH, CH]) if len(prev_CH) else CH
        dv, av = A2.trial_evoked(Tw, CHw, t_ev, quads, k)
        keep = T >= (t_ev + dur_ms - 100.0)
        prev_T, prev_CH = T[keep], CH[keep]
        return dv, av

    cal_a7 = {0: [], 1: []}
    for i in range(pz["cal_n"]):
        k = i % 2
        _, av = run_ev(k, pz["cal_isi_ms"])
        cal_a7[k].append(av)
    mu7 = {k: np.mean(cal_a7[k], axis=0) for k in (0, 1)}
    sd7 = {k: np.maximum(np.std(cal_a7[k], axis=0), float(pz["sd_floor"])) for k in (0, 1)}
    pcfg = A2C.plast_of(arm)
    c.plasticity = TO1.make_opt1_rules(pcfg, c, targets.to(c.device)) if pcfg["rule"] != "off" else None
    seq = T2.oddball_seq(pz["n_oddball"], pz["ratio"], std_k, seed)
    std_late = []
    n_adapt = min(adapt_events, len(seq))
    cal_start = max(50, n_adapt - 100) if n_adapt > 100 else n_adapt // 2
    for i in range(n_adapt):
        k = int(seq[i])
        _, av = run_ev(k, pz["isi_ms"])
        if i >= cal_start and k == std_k:
            z7 = np.clip((av - mu7[k]) / sd7[k], -3.0, 3.0)
            std_late.append(float(np.mean([z7[w] for w in valid_w])))
    thr = float(np.quantile(std_late, 1.0 - float(pz["fa_budget"]))) if std_late else 0.0
    return dev, wpack, mu7, sd7, thr, prev_T, prev_CH, seq


def run_app2_view(args):
    import mujoco

    from biocompute.robot.asimov import AsimovEnv

    mp, targets = find_map(args.seed)
    quads = mp["quads"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    std_k = args.std_k
    dev_k = 1 - std_k
    ctrl_arm = args.control
    print(f"Preparing App 2 live twin: seed={args.seed}, std_k={std_k}, live_plastic vs {ctrl_arm}...", flush=True)
    dev_lp, wp_lp, mu_lp, sd_lp, thr_lp, pT_lp, pC_lp, seq = prep_app2_arm(
        "live_plastic", args.seed, std_k, args.adapt_events, mp, targets)
    dev_ct, wp_ct, mu_ct, sd_ct, thr_ct, pT_ct, pC_ct, _ = prep_app2_arm(
        ctrl_arm, args.seed, std_k, args.adapt_events, mp, targets)
    xy4 = fs8_layout(dev_lp.mea.xy)
    amp = A2.PROTO_APP2["charge_pc"] / S1.F.MAX_PC
    push_seed = A2C.PROTO_CONFIRM["reflex_seed_base"] + 100 * args.seed + 20 * std_k + args.ep
    push_rng = np.random.default_rng(push_seed)

    A2._ensure_robot()
    teacher = AS._E["teacher"]
    env_lp = AsimovEnv()
    env_ct = AsimovEnv()
    env_lp.reset()
    env_ct.reset()
    q_lp = deque([np.zeros(23, np.float32)])
    q_ct = deque([np.zeros(23, np.float32)])

    def make_state(dev, wpack, mu7, sd7, thr, pT, pC):
        return {
            "dev": dev, "wpack": wpack, "mu7": mu7, "sd7": sd7, "thr": thr,
            "prev_T": pT.copy(), "prev_CH": pC.copy(),
            "cur_t": np.zeros(0, float), "cur_ch": np.zeros(0, int), "sub_idx": 0,
            "pending_alarm": None, "active_ref": None, "fell": False, "fell_at": -1.0,
            "spikes": [], "markers": [], "counts_win": deque(maxlen=5),
            "ev_t": [], "ev_z": [], "ev_dev": [], "last_alarm": "", "stim_chs": [],
        }

    st_lp = make_state(dev_lp, wp_lp, mu_lp, sd_lp, thr_lp, pT_lp, pC_lp)
    st_ct = make_state(dev_ct, wp_ct, mu_ct, sd_ct, thr_ct, pT_ct, pC_ct)
    n_steps = int(round(args.seconds / env_lp.dt))

    def step_org(st, sim_t: float, pulse_k: int | None):
        dev = st["dev"]
        c = dev.culture
        if pulse_k is not None:
            chans = [8 * w + q["enc"][pulse_k] for w, q in enumerate(quads) if q is not None]
            t_ev = float(c.t_ms)
            if chans:
                n = len(chans)
                T2.deliver_pulses(dev, chans * 2, [0.0] * n + [10.0] * n, [amp] * (2 * n))
            b = dev.step(1000.0)
            T = t_ev + b.times_ms
            CH = b.channels.astype(int)
            Tw = np.concatenate([st["prev_T"], T]) if len(st["prev_T"]) else T
            CHw = np.concatenate([st["prev_CH"], CH]) if len(st["prev_CH"]) else CH
            _, av = A2.trial_evoked(Tw, CHw, t_ev, quads, pulse_k)
            keep = T >= (t_ev + 900.0)
            st["prev_T"], st["prev_CH"] = T[keep], CH[keep]
            z7 = np.clip((av - st["mu7"][pulse_k]) / st["sd7"][pulse_k], -3.0, 3.0)
            sc = float(np.mean([z7[w] for w in valid_w]))
            st["cur_t"] = b.times_ms
            st["cur_ch"] = CH
            st["sub_idx"] = 0
            st["stim_chs"] = chans
            st["pending_alarm"] = (2, sc, pulse_k, sim_t)
            st["markers"].append((sim_t, "#ff4d4d" if pulse_k == dev_k else "#4da6ff"))
        sub = st["sub_idx"]
        t_lo, t_hi = sub * 20.0, (sub + 1) * 20.0
        m = (st["cur_t"] >= t_lo) & (st["cur_t"] < t_hi)
        ch_s = st["cur_ch"][m]
        st["sub_idx"] = sub + 1
        if sub >= 3:
            st["stim_chs"] = []
        st["counts_win"].append(np.bincount(ch_s, minlength=32).astype(float))
        if len(ch_s):
            st["spikes"].append((sim_t, ch_s))
        alarm_now = False
        if st["pending_alarm"] is not None and sub >= st["pending_alarm"][0]:
            _, sc, pk, st_t = st["pending_alarm"]
            st["ev_t"].append(st_t)
            st["ev_z"].append(sc)
            st["ev_dev"].append(pk == dev_k)
            if sc > st["thr"]:
                alarm_now = True
                st["last_alarm"] = "ALARM -> REFLEX" if pk == dev_k else "FALSE ALARM"
            else:
                st["last_alarm"] = "MISSED PUSH" if pk == dev_k else "adapted (quiet)"
            st["pending_alarm"] = None
        return alarm_now

    def step_bot(env, q, st, push_f, alarm_now: bool):
        if push_f is not None:
            env.push(push_f)
        if alarm_now:
            st["active_ref"] = 0
        o = env.observe()
        if st["active_ref"] is not None:
            a = teacher(o)
            st["active_ref"] = None if st["active_ref"] + 1 >= 75 else st["active_ref"] + 1
        else:
            a = np.zeros(23, np.float32)
        q.append(np.asarray(a, np.float32))
        res = env.step(q.popleft())
        if res.fell and not st["fell"]:
            st["fell"] = True
            st["fell_at"] = float(env.fell_at)

    def next_ev(s: int) -> tuple[int | None, np.ndarray | None]:
        if s % 50 != 0:
            return None, None
        idx = args.adapt_events + (s // 50)
        pk = int(seq[idx % len(seq)])
        if pk == dev_k:
            ang = push_rng.uniform(0.0, 2.0 * np.pi)
            pf = push_rng.uniform(120.0, 200.0) * np.array([np.cos(ang), np.sin(ang)])
            return pk, pf
        return pk, None

    if args.video is None:
        import matplotlib.pyplot as plt
        import mujoco.viewer

        plt.ion()
        fig = plt.figure(figsize=(10.5, 7.5), facecolor="#0d0f14")
        gs = fig.add_gridspec(3, 2, hspace=0.38, wspace=0.22)
        ax_m1, ax_m2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        ax_r = fig.add_subplot(gs[1, :])
        ax_z = fig.add_subplot(gs[2, :])
        viewer = mujoco.viewer.launch_passive(env_lp.robot.model, env_lp.robot.data)
        for s in range(n_steps):
            t0_w = time.perf_counter()
            sim_t = s * env_lp.dt
            pk, pf = next_ev(s)
            al_lp = step_org(st_lp, sim_t, pk)
            al_ct = step_org(st_ct, sim_t, pk)
            step_bot(env_lp, q_lp, st_lp, pf, al_lp)
            step_bot(env_ct, q_ct, st_ct, pf, al_ct)
            viewer.cam.lookat[:] = env_lp.root_pos
            viewer.sync()
            if s % 4 == 0:
                for ax in (ax_m1, ax_m2, ax_r, ax_z):
                    ax.clear()
                c_lp = np.sum(st_lp["counts_win"], axis=0) if st_lp["counts_win"] else np.zeros(32)
                c_ct = np.sum(st_ct["counts_win"], axis=0) if st_ct["counts_win"] else np.zeros(32)
                draw_mea(ax_m1, xy4, c_lp, quads, st_lp["stim_chs"], f"live_plastic (100ms) | {st_lp['last_alarm']}")
                draw_mea(ax_m2, xy4, c_ct, quads, st_ct["stim_chs"], f"{ctrl_arm} (100ms) | {st_ct['last_alarm']}")
                draw_raster(ax_r, st_lp["spikes"], st_lp["markers"], sim_t, 4.0,
                            "live_plastic 32-ch spikes (blue=standard, red=DEVIANT PUSH)")
                ax_z.set_facecolor("#12141a")
                ax_z.axhline(0.0, color="#ff9f1c", linestyle="--", linewidth=1.3, label="15% FA alarm thr (0)")
                if st_lp["ev_t"]:
                    cols = ["#ff4d4d" if d else "#4da6ff" for d in st_lp["ev_dev"]]
                    m_lp = [z - st_lp["thr"] for z in st_lp["ev_z"]]
                    ax_z.plot(st_lp["ev_t"], m_lp, color="#7ef9ff", linewidth=1.5, label="live_plastic (S - thr)")
                    ax_z.scatter(st_lp["ev_t"], m_lp, c=cols, s=36, zorder=4)
                if st_ct["ev_t"]:
                    m_ct = [z - st_ct["thr"] for z in st_ct["ev_z"]]
                    ax_z.plot(st_ct["ev_t"], m_ct, color="#999999", linewidth=1.2, linestyle=":", label=f"{ctrl_arm} (S - thr)")
                ax_z.set_xlim(0, args.seconds)
                ax_z.set_ylim(-2.4, 2.4)
                ax_z.tick_params(colors="#ccc", labelsize=8)
                ax_z.legend(loc="upper left", fontsize=8, facecolor="#1b1f2a", labelcolor="#eee")
                ax_z.set_title(f"t={sim_t:4.1f}s | live_plastic: {'FELL '+str(round(st_lp['fell_at'],1))+'s' if st_lp['fell'] else 'STANDING'} | {ctrl_arm}: {'FELL '+str(round(st_ct['fell_at'],1))+'s' if st_ct['fell'] else 'STANDING'}", color="#fff", fontsize=9.5)
                plt.pause(0.001)
            dt_rem = env_lp.dt - (time.perf_counter() - t0_w)
            if dt_rem > 0:
                time.sleep(dt_rem)
        viewer.close()
        plt.ioff()
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    W, H = 616, 320
    r_lp = mujoco.Renderer(env_lp.robot.model, H, W)
    r_ct = mujoco.Renderer(env_ct.robot.model, H, W)
    cam_lp = mujoco.MjvCamera()
    cam_ct = mujoco.MjvCamera()
    for cam in (cam_lp, cam_ct):
        cam.distance, cam.azimuth, cam.elevation = 2.6, 135.0, -15.0

    out_p = Path(args.video)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    frames_every = max(1, int(round(1.0 / (args.fps * env_lp.dt))))
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0d0f14")
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", "1280x720", "-r", str(args.fps), "-i", "-", "-pix_fmt", "yuv420p", str(out_p)],
                            stdin=subprocess.PIPE)
    snap_saved = False
    for s in range(n_steps):
        sim_t = s * env_lp.dt
        pk, pf = next_ev(s)
        al_lp = step_org(st_lp, sim_t, pk)
        al_ct = step_org(st_ct, sim_t, pk)
        step_bot(env_lp, q_lp, st_lp, pf, al_lp)
        step_bot(env_ct, q_ct, st_ct, pf, al_ct)
        if s % frames_every != 0:
            continue
        cam_lp.lookat[:] = env_lp.root_pos
        cam_ct.lookat[:] = env_ct.root_pos
        r_lp.update_scene(env_lp.robot.data, camera=cam_lp)
        r_ct.update_scene(env_ct.robot.data, camera=cam_ct)
        img_lp, img_ct = r_lp.render(), r_ct.render()
        pushing = bool(env_lp.push_steps_left)
        fig.clf()
        ax0 = fig.add_axes([0.01, 0.51, 0.48, 0.44])
        ax0.imshow(img_lp)
        ax0.axis("off")
        st_txt = f"FELL {st_lp['fell_at']:.1f}s" if st_lp["fell"] else ("REFLEX ON" if st_lp["active_ref"] is not None else "STANDING")
        ax0.set_title(f"LIVE PLASTIC (rev_mir_05) | t={sim_t:4.1f}s | {st_txt}" + ("  [PUSH!]" if pushing else ""),
                      color="#ff5555" if pushing else ("#4dff88" if not st_lp["fell"] else "#ff8888"), fontsize=10, pad=3)

        ax1 = fig.add_axes([0.01, 0.03, 0.48, 0.44])
        ax1.imshow(img_ct)
        ax1.axis("off")
        ct_txt = f"FELL {st_ct['fell_at']:.1f}s" if st_ct["fell"] else ("REFLEX ON" if st_ct["active_ref"] is not None else "STANDING")
        ax1.set_title(f"CONTROL ({ctrl_arm}) | t={sim_t:4.1f}s | {ct_txt}" + ("  [PUSH!]" if pushing else ""),
                      color="#ff5555" if pushing else ("#cccccc" if not st_ct["fell"] else "#ff6666"), fontsize=10, pad=3)

        ax2 = fig.add_axes([0.52, 0.65, 0.22, 0.30])
        c_lp = np.sum(st_lp["counts_win"], axis=0) if st_lp["counts_win"] else np.zeros(32)
        draw_mea(ax2, xy4, c_lp, quads, st_lp["stim_chs"], f"live_plastic MEA | {st_lp['last_alarm']}")

        ax3 = fig.add_axes([0.76, 0.65, 0.22, 0.30])
        c_ct = np.sum(st_ct["counts_win"], axis=0) if st_ct["counts_win"] else np.zeros(32)
        draw_mea(ax3, xy4, c_ct, quads, st_ct["stim_chs"], f"{ctrl_arm} MEA | {st_ct['last_alarm']}")

        ax4 = fig.add_axes([0.54, 0.37, 0.44, 0.21])
        draw_raster(ax4, st_lp["spikes"], st_lp["markers"], sim_t, 4.0,
                    "live_plastic 32-ch spikes (blue=standard, red=DEVIANT PUSH)")

        ax5 = fig.add_axes([0.54, 0.06, 0.44, 0.21])
        ax5.set_facecolor("#12141a")
        ax5.axhline(0.0, color="#ff9f1c", linestyle="--", linewidth=1.3, label="15% FA thr (0)")
        if st_lp["ev_t"]:
            cols = ["#ff4d4d" if d else "#4da6ff" for d in st_lp["ev_dev"]]
            m_lp = [z - st_lp["thr"] for z in st_lp["ev_z"]]
            ax5.plot(st_lp["ev_t"], m_lp, color="#7ef9ff", linewidth=1.6, label="live_plastic")
            ax5.scatter(st_lp["ev_t"], m_lp, c=cols, s=34, zorder=4)
        if st_ct["ev_t"]:
            m_ct = [z - st_ct["thr"] for z in st_ct["ev_z"]]
            ax5.plot(st_ct["ev_t"], m_ct, color="#999999", linewidth=1.2, linestyle=":", label=ctrl_arm)
        ws = T1.weight_snapshot(dev_lp.culture, *wp_lp)
        ax5.set_xlim(0.0, args.seconds)
        ax5.set_ylim(-2.4, 2.4)
        ax5.set_xlabel("time (s)", color="#ccc", fontsize=8)
        ax5.set_ylabel("S_chip - thr (>0 ALARM)", color="#ccc", fontsize=8)
        ax5.tick_params(colors="#ccc", labelsize=8)
        ax5.legend(loc="upper left", fontsize=7.5, facecolor="#1b1f2a", labelcolor="#eee", ncol=3)
        ax5.set_title(
            f"Surprise margin (>0 triggers reflex) | thr: lp={st_lp['thr']:+.2f}, {ctrl_arm}={st_ct['thr']:+.2f} | ee>10%={ws['ee_gt10']:.1%}",
            color="#f0f0f0", fontsize=8.5, pad=3,
        )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        proc.stdin.write(np.ascontiguousarray(buf).tobytes())
        if not snap_saved and (sim_t >= 14.6 or s >= n_steps - frames_every):
            fig.savefig(out_p.with_suffix(".png"), dpi=100, facecolor=fig.get_facecolor())
            snap_saved = True
    r_lp.close()
    r_ct.close()
    proc.stdin.close()
    proc.wait()
    lp_s = "STOOD 20s" if not st_lp["fell"] else f"FELL {st_lp['fell_at']:.2f}s"
    ct_s = "STOOD 20s" if not st_ct["fell"] else f"FELL {st_ct['fell_at']:.2f}s"
    print(f"app2 video={out_p} | live_plastic={lp_s} | {ctrl_arm}={ct_s}", flush=True)


def run_app1_view(args):
    import mujoco

    A1._ensure_robot()
    mp, targets = find_map(args.seed)
    quads = mp["quads"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    pz = dict(A1C.PROTO_CONFIRM)
    print(f"Preparing App 1 live twin: seed={args.seed}, coached adaptation + reversal...", flush=True)
    dev, wpack = S2B.build_dev_params(A1.ARM_PARAMS, args.seed, pz["warm_s"], pz["chunk_ms"], {})
    c = dev.culture
    xy4 = fs8_layout(dev.mea.xy)
    amp = pz["charge_pc"] / S1.F.MAX_PC
    rng = np.random.default_rng(9000 + args.seed)
    probe_dur = pz["probe_reps"] * pz["probe_isi_ms"]
    cal_gap = max(100.0, pz["cal_isi_ms"] - probe_dur)
    cal_diffs = np.zeros((pz["cal_n"], 4), float)
    for i in range(pz["cal_n"]):
        a, b_ = T2.dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
        cal_diffs[i] = a - b_
        dev.step(cal_gap)
    bias = np.median(cal_diffs, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(cal_diffs - bias), axis=0), float(pz["scale_floor"]))
    clip_z = float(pz["clip_z"])

    def decide(a_arr: np.ndarray, b_arr: np.ndarray) -> tuple[int, float]:
        raw = (a_arr - b_arr) - bias
        z = np.clip(raw / scale, -clip_z, clip_z)
        _ = [0 if raw[w] > 0 else (1 if raw[w] < 0 else int(rng.integers(2))) for w in range(4)]
        if not valid_w:
            return int(rng.integers(2)), 0.0
        cz = float(np.mean([z[w] for w in valid_w]))
        ch = 0 if cz > 0 else (1 if cz < 0 else int(rng.integers(2)))
        return ch, cz

    c.plasticity = TO1.make_opt1_rules(A1.PLAST_CFG, c, targets.to(c.device))
    sched = A1.block_schedule(args.seed)
    show_trials = set(int(x) for x in args.show_trials.split(",")) if args.show_trials else {1, 2, 25, 29, 30, 31, 45, 51}

    out_p = Path(args.video) if args.video else None
    proc = None
    fig = None
    if out_p is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0d0f14")
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", "1280x720", "-r", str(args.fps), "-i", "-", "-pix_fmt", "yuv420p", str(out_p)],
                                stdin=subprocess.PIPE)
    else:
        import matplotlib.pyplot as plt
        import mujoco.viewer

        plt.ion()
        fig = plt.figure(figsize=(9.5, 7.0), facecolor="#0d0f14")

    hist_t, hist_z, hist_ok, hist_ee, ret_summary = [], [], [], [], []
    snap_saved = False
    last_fig_drawn = False

    def render_frame(img, phase_txt: str, phase_col: str, cond: str, bi: int, ti: int, choice: int,
                     counts32: np.ndarray, stim_chs: list[int], spk_buf: list, mrk_buf: list, t_org: float,
                     ee_gt10: float, ie_ratio: float, save_snap: bool = False):
        nonlocal snap_saved, last_fig_drawn
        fig.clf()
        if img is not None:
            ax0 = fig.add_axes([0.01, 0.04, 0.47, 0.88])
            ax0.imshow(img)
            ax0.axis("off")
            fix_name = A1.FIXES[choice]["name"]
            ax0.set_title(f"Block {bi} ({cond}) | Trial {ti + 1}/30 | Chip pick: {fix_name}\n{phase_txt}",
                          color=phase_col, fontsize=10.5, pad=6)
            x_r = 0.53
            w_r = 0.45
        else:
            x_r, w_r = 0.08, 0.88
        ax_m = fig.add_axes([x_r, 0.64, w_r * 0.56, 0.31])
        draw_mea(ax_m, xy4, counts32, quads, stim_chs, "4-Organoid fs8_v2 MEA (cyan=k0, pink=k1)")
        ax_i = fig.add_axes([x_r + w_r * 0.59, 0.64, w_r * 0.41, 0.31])
        ax_i.set_facecolor("#12141a")
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        for sp_ in ax_i.spines.values():
            sp_.set_color("#333846")
        n_b0 = sum(1 for x in hist_t if x < 30)
        ok_b0 = sum(1 for x, o in zip(hist_t, hist_ok) if x < 30 and o)
        n_b1 = sum(1 for x in hist_t if x >= 30)
        ok_b1 = sum(1 for x, o in zip(hist_t, hist_ok) if x >= 30 and o)
        info_lines = [
            f"Seed {args.seed} (coached)",
            f"Active: {cond}",
            f"Chip pick: {A1.FIXES[choice]['name']}",
            f"Block 0 stood: {ok_b0}/{n_b0}" if n_b0 else "Block 0 stood: -",
            f"Block 1 stood: {ok_b1}/{n_b1}" if n_b1 else "Block 1 stood: -",
            f"60s wash ret: {ret_summary}" if ret_summary else "60s wash ret: pending",
            "Green o = stood 20s",
            "Red x = fell -> coach",
        ]
        ax_i.text(0.06, 0.93, "\n".join(info_lines), color="#e6e6e6", fontsize=8.5, va="top", family="monospace")
        ax_i.set_title("Live Scorecard", color="#f0f0f0", fontsize=9.5, pad=4)
        ax_r = fig.add_axes([x_r, 0.37, w_r, 0.21])
        draw_raster(ax_r, spk_buf, mrk_buf, t_org, 4.0, "Live 32-ch spike raster (gold=probe, red=COACHING)")
        ax_z = fig.add_axes([x_r, 0.06, w_r, 0.21])
        ax_z.set_facecolor("#12141a")
        ax_z.axhline(0.0, color="#666", linestyle="--", linewidth=1.0)
        ax_z.axvline(29.5, color="#ff9f1c", linestyle="--", linewidth=1.3, label="Unannounced flip")
        if hist_t:
            ax_z.plot(hist_t, hist_z, color="#7ef9ff", linewidth=1.3)
            for xt, xz, ok in zip(hist_t, hist_z, hist_ok):
                ax_z.scatter([xt], [xz], c="#4dff88" if ok else "#ff5555", marker="o" if ok else "x", s=28, zorder=4)
        ax_z.set_xlim(-1, 60)
        ax_z.set_ylim(-2.5, 2.5)
        ax_z.set_xlabel("trial (0-29 Block 0 | 30-59 Block 1 reversal)", color="#ccc", fontsize=8)
        ax_z.set_ylabel("chip_z (>0 knee, <0 payload)", color="#ccc", fontsize=8)
        ax_z.tick_params(colors="#ccc", labelsize=8)
        ax_z.legend(loc="upper right", fontsize=7.5, facecolor="#1b1f2a", labelcolor="#eee")
        ax_z.set_title(f"Closed-loop adaptation curve | ee_gt10={ee_gt10:.1%} ie={ie_ratio:.3f}", color="#f0f0f0", fontsize=9, pad=3)
        fig.canvas.draw()
        last_fig_drawn = True
        if proc is not None:
            buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            proc.stdin.write(np.ascontiguousarray(buf).tobytes())
            if save_snap and not snap_saved:
                fig.savefig(out_p.with_suffix(".png"), dpi=100, facecolor=fig.get_facecolor())
                snap_saved = True
        else:
            plt.pause(0.001)

    for bi, (cond, target) in enumerate(sched):
        for ti in range(pz["block_trials"]):
            g_idx = bi * pz["block_trials"] + ti
            show = g_idx in show_trials
            spk_buf, mrk_buf = [], []
            chans_p = [8 * w + e for w in valid_w for e in quads[w]["enc"]]
            n_p = len(chans_p)
            a = np.zeros(4, float)
            b_ = np.zeros(4, float)
            cnt_probe = np.zeros(32, float)
            for _ in range(pz["probe_reps"]):
                T2.deliver_pulses(dev, chans_p * 2, [0.0] * n_p + [pz["pulse_gap_ms"]] * n_p, [amp] * (2 * n_p))
                sp = dev.step(pz["probe_isi_ms"])
                m = (sp.times_ms >= 14.0) & (sp.times_ms < 60.0)
                ch_m = sp.channels[m]
                for w in valid_w:
                    a[w] += float((ch_m == 8 * w + quads[w]["dec"][0]).sum())
                    b_[w] += float((ch_m == 8 * w + quads[w]["dec"][1]).sum())
                cnt_probe += np.bincount(sp.channels, minlength=32).astype(float)
                spk_buf.append((0.1, sp.channels.astype(int)))
            choice, cz = decide(a, b_)
            mrk_buf.append((0.0, "#ffe600"))
            t_org = 0.2

            push_seed = pz["push_seed_base"] + 100 * args.seed + 30 * bi + ti
            corr = A1.FIXES[choice]["corr"]
            if not show:
                surv_s = A1.run_mujoco_trial(cond, corr, push_seed)
                fell = surv_s < AS.SECONDS
                last_img = None
            else:
                env = AS.env_for(cond)
                env.reset()
                if (kg := AS.CONDITIONS[cond].get("payload")):
                    env.robot.model.body_mass[env.pelvis] += kg
                task = make_task("stand_push", AS.SECONDS, seed=push_seed)
                teacher = AS._E["teacher"]
                gain, bias_k, imu = corr
                q = deque([np.zeros(23, np.float32)])
                r_m = mujoco.Renderer(env.robot.model, 632, 600) if proc is not None else None
                cam = mujoco.MjvCamera()
                cam.distance, cam.azimuth, cam.elevation = 2.6, 135.0, -15.0
                viewer = mujoco.viewer.launch_passive(env.robot.model, env.robot.data) if proc is None else None
                frames_every = max(1, int(round(1.0 / (args.fps * env.dt))))
                ws = T1.weight_snapshot(c, *wpack)
                fell = False
                surv_s = float(AS.SECONDS)
                last_img = None
                for s in range(int(AS.SECONDS / env.dt)):
                    t0_w = time.perf_counter()
                    if (f := task.push_fn(s * env.dt)) is not None:
                        env.push(f)
                    o = env.observe()
                    if imu != 1.0:
                        o = o.copy()
                        o[0:5] *= imu
                    act = teacher(o)
                    act[AS.LEGS] *= gain
                    act[AS.KNEES] += bias_k * AS.KNEE_SIGN
                    q.append(act.astype(np.float32))
                    res = env.step(q.popleft())
                    if res.fell:
                        fell = True
                        surv_s = float(env.fell_at)
                    if (s * env.dt <= args.max_bout_s and s % frames_every == 0) or res.fell:
                        pushing = bool(env.push_steps_left)
                        if r_m is not None:
                            cam.lookat[:] = env.root_pos
                            r_m.update_scene(env.robot.data, camera=cam)
                            last_img = r_m.render().copy()
                        else:
                            viewer.cam.lookat[:] = env.root_pos
                            viewer.sync()
                        ptxt = (f"FELL at {surv_s:.1f}s -> COACHING WIRE {choice}" if fell
                                else (f"t={s * env.dt:4.1f}s | PUSH!" if pushing else f"t={s * env.dt:4.1f}s | STANDING"))
                        pcol = "#ff5555" if (fell or pushing) else "#4dff88"
                        render_frame(last_img, ptxt, pcol, cond, bi, ti, choice, cnt_probe, chans_p if s < 6 else [],
                                     spk_buf, mrk_buf, t_org, ws["ee_gt10"], ws["ie_ratio"], save_snap=False)
                        if viewer is not None:
                            dt_rem = env.dt - (time.perf_counter() - t0_w)
                            if dt_rem > 0:
                                time.sleep(dt_rem)
                    if res.fell:
                        break
                if r_m is not None:
                    r_m.close()
                if viewer is not None:
                    viewer.close()

            ws = T1.weight_snapshot(c, *wpack)
            hist_t.append(g_idx)
            hist_z.append(cz)
            hist_ok.append(not fell)
            hist_ee.append(ws["ee_gt10"])
            if not fell:
                rem_ms = pz["fb_s"] * 1000.0
                n_fb = max(1, int(round(rem_ms / pz["chunk_ms"])))
                for _ in range(n_fb):
                    dev.step(rem_ms / n_fb)
            else:
                rem_ms = pz["fb_s"] * 1000.0 - pz["fb_reps"] * pz["fb_isi_ms"]
                for ri in range(pz["fb_reps"]):
                    chs, tts, amps = [], [], []
                    for w in valid_w:
                        q = quads[w]
                        chs.extend([8 * w + q["enc"][choice], 8 * w + q["dec"][choice]])
                        tts.extend([0.0, 10.0])
                        amps.extend([amp, amp])
                    if chs:
                        T2.deliver_pulses(dev, chs, tts, amps)
                    b_c = dev.step(pz["fb_isi_ms"])
                    if show and ri < 8:
                        mrk_buf.append((t_org, "#ff4d4d"))
                        ws_c = T1.weight_snapshot(c, *wpack)
                        for sub in range(5):
                            m_sub = (b_c.times_ms >= sub * 100.0) & (b_c.times_ms < (sub + 1) * 100.0)
                            ch_sub = b_c.channels[m_sub].astype(int)
                            t_org += 0.1
                            if len(ch_sub):
                                spk_buf.append((t_org, ch_sub))
                            cnt_c = np.bincount(ch_sub, minlength=32).astype(float)
                            render_frame(last_img, f"COACHING wrong wire {choice}: pair {ri + 1}/{pz['fb_reps']} (+10ms @ 2Hz)",
                                         "#ff6666", cond, bi, ti, choice, cnt_c, chs if sub == 0 else [],
                                         spk_buf, mrk_buf, t_org, ws_c["ee_gt10"], ws_c["ie_ratio"],
                                         save_snap=(bi == 1 and ri == 2 and sub == 1))
                if rem_ms > 0:
                    dev.step(rem_ms)
            n_rec = max(1, int(round(pz["recover_s"] * 1000.0 / pz["chunk_ms"])))
            for _ in range(n_rec):
                dev.step(pz["recover_s"] * 1000.0 / n_rec)
        T2.step_quiet(dev, pz["wash_s"], pz["chunk_ms"],
                      type("_G", (), {"due": lambda self: False, "check": lambda self, *a: None, "beat": lambda self, *a, **k: None})(),
                      "view_app1", f"wash_b{bi}")
        saved_p = c.plasticity
        c.plasticity = None
        ret_gap = max(100.0, pz["ret_isi_ms"] - probe_dur)
        ret_ok = 0
        for ri in range(pz["ret_n"]):
            a_r, b_r = T2.dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
            rch, _ = decide(a_r, b_r)
            rseed = pz["ret_seed_base"] + 100 * args.seed + 20 * bi + ri
            if A1.run_mujoco_trial(cond, A1.FIXES[rch]["corr"], rseed) >= AS.SECONDS:
                ret_ok += 1
            dev.step(ret_gap)
        ret_summary.append(round(ret_ok / max(1, pz["ret_n"]), 2))
        c.plasticity = saved_p
    if proc is not None:
        if not snap_saved and last_fig_drawn:
            fig.savefig(out_p.with_suffix(".png"), dpi=100, facecolor=fig.get_facecolor())
        proc.stdin.close()
        proc.wait()
        b0_late = sum(hist_ok[15:30]) / 15.0
        b1_late = sum(hist_ok[45:60]) / 15.0
        print(f"app1 video={out_p} | stood={sum(hist_ok)}/{len(hist_ok)} | B0_late={b0_late:.2f} B1_late={b1_late:.2f} | ret={ret_summary}", flush=True)
    else:
        plt.ioff()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["app1", "app2"], required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--std-k", type=int, default=0)
    ap.add_argument("--ep", type=int, default=0)
    ap.add_argument("--control", choices=["stdp_off", "frozen", "dead"], default="stdp_off")
    ap.add_argument("--adapt-events", type=int, default=170)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--max-bout-s", type=float, default=8.0)
    ap.add_argument("--show-trials", default="1,2,25,29,30,31,45,51")
    ap.add_argument("--video", default=None)
    ap.add_argument("--fps", type=int, default=15)
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.video is not None and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    if a.seed is None:
        a.seed = 14 if a.mode == "app2" else 11
    if a.mode == "app2":
        run_app2_view(a)
    else:
        run_app1_view(a)


if __name__ == "__main__":
    main()
