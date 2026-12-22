"""Fcience – Sakarin: elini yıkamayan kimyager kil videosu (Salı 22 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
SA = load(f'{_HERE}/sA.png')                       # 941x1672 (ChatGPT) – laboratuvar
SA2 = cv2.resize(load(f'{_HERE}/s2.jpg'), (SA.shape[1], SA.shape[0]), interpolation=cv2.INTER_AREA)
SB = load(f'{_HERE}/s3.jpg'); SC = load(f'{_HERE}/s4.jpg'); SD = load(f'{_HERE}/s5.jpg')   # 1512x2688
EYE = blink_mask(SA, SA2, (215, 310, 380, 550), thr=0.1)

G = dict(
    hA=gauss(SA, 461, 300, 150, 190), lA=gauss(SA, 198, 884, 110, 110), rA=gauss(SA, 753, 884, 110, 110),
    hB=gauss(SB, 741, 950, 330, 330), hand=gauss(SB, 1225, 1330, 220, 280), bread=gauss(SB, 681, 1702, 170, 150),
    hC=gauss(SC, 741, 780, 260, 270), fin=gauss(SC, 575, 1058, 130, 150), rhC=gauss(SC, 1272, 1727, 120, 120),
    man=gauss(SD, 892, 1250, 110, 170), arm=gauss(SD, 800, 1420, 90, 80), wom=gauss(SD, 1225, 1346, 110, 150),
)

def sB(t):
    hx, hy = rot_disp(SB, 741, 1250, math.radians(3 * math.sin(t * 2.2)), G['hB'])
    sh = 1 - 0.5 * prog(t, 0, 3.5)
    gx, gy = rot_disp(SB, 1225, 1550, math.radians(6 * sh * math.sin(t * 13)), G['hand'])
    bx, by = rot_disp(SB, 681, 1850, math.radians(3 * math.sin(t * 1.8)), G['bread'])
    img = warp(SB, hx + gx + bx, hy + gy + by)
    return add_glow(img, 1361, 1784, 90, (1, 0.8, 0.4), 0.3 + 0.12 * math.sin(t * 9))

def sA(t):
    hx, hy = rot_disp(SA, 461, 430, math.radians(3 * math.sin(t * 1.4)), G['hA'])
    lx, ly = rot_disp(SA, 290, 700, math.radians(5 * math.sin(t * 1.9)), G['lA'])
    rx, ry = rot_disp(SA, 660, 700, math.radians(-5 * math.sin(t * 1.9 + 0.5)), G['rA'])
    img = warp(SA, hx + lx + rx, hy + ly + ry)
    if any(b <= t < b + 0.17 for b in (5.2, 8.6)):
        img = img * (1 - EYE) + warp(SA2, hx + lx + rx, hy + ly + ry) * EYE
    img = add_glow(img, 847, 263, 110, (1, 0.8, 0.4), 0.25 + 0.1 * math.sin(t * 7))
    return add_glow(img, 125, 700, 70, (0.4, 0.6, 1.0), 0.25 + 0.15 * math.sin(t * 11))

def sC(t):
    hx, hy = rot_disp(SC, 741, 1000, math.radians(3 * math.sin(t * 2.6)), G['hC'])
    fx, fy = rot_disp(SC, 640, 1250, math.radians(5 * math.sin(t * 5)), G['fin'])
    rx, ry = rot_disp(SC, 1250, 1500, math.radians(3 * math.sin(t * 1.7)), G['rhC'])
    img = warp(SC, hx + fx + rx, hy + fy + ry)
    return add_glow(img, 756, 1814, 160, (0.5, 1.0, 0.8), 0.15 + 0.7 * clamp(1 - abs(t - 12.2) / 0.9))

def sD(t):
    mx, my = rot_disp(SD, 892, 1450, math.radians(3 * math.sin(t * 1.6)), G['man'])
    ax, ay = rot_disp(SD, 850, 1400, math.radians(8 * math.sin(t * 4)), G['arm'])
    wx, wy = rot_disp(SD, 1225, 1550, math.radians(-3 * math.sin(t * 2.1)), G['wom'])
    img = warp(SD, mx + ax + wx, my + ay + wy)
    return add_glow(img, 1134, 1754, 200, (1, 0.6, 0.75), 0.1 + 0.4 * clamp(1 - abs(t - 18.8) / 0.8))

rng = np.random.default_rng(29)
STM = [(rng.uniform(-1, 1), rng.uniform(0, 1)) for _ in range(9)]

def steam(ctx, M, t):
    for (dx, ph) in STM:
        k = (ph + t * 0.35) % 1
        x, y = to_screen(M, 484 + dx * 60 + 30 * math.sin(k * 6 + dx * 3), 1110 - 380 * k)
        ctx.set_source_rgba(1, 1, 1, 0.22 * math.sin(math.pi * k)); ctx.arc(x, y, 14 + 22 * k, 0, 6.3); ctx.fill()

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD_ = (0.75, 0.12, 0.1); OR = (0.8, 0.45, 0.05); BL = (0.1, 0.3, 0.75)
PK = (0.8, 0.25, 0.45)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 900 - 30 * p, 1100 + 40 * p, 1.32 - 0.12 * p, jit)
    elif t < 10.0:
        img = sA(t); p = ease(prog(t, 3.5, 10.0))
        out, M = camera(img, 470 + 10 * p, 836 - 20 * p, 1.0 + 0.12 * p, jit)
    elif t < 18.0:
        img = sC(t); p = ease(prog(t, 10.0, 18.0))
        hit = max(0, 1 - (t - 12.0) * 3) if t >= 12.0 else 0
        out, M = camera(img, 756, 1230 + 20 * p, 1.1 + 0.06 * p + 0.04 * hit,
                        (jit[0] + 8 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 12.0 <= t < 12.1: out = out * 0.6 + np.array([0.15, 0.4, 0.3], np.float32)
    elif t < END:
        img = sD(t); p = ease(prog(t, 18.0, END))
        out, M = camera(img, 756 + 40 * p, 1344 - 60 * p, 1.0 + 0.1 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    L = label
    if 18.0 <= t < END:
        steam(ctx, M, t)
        if t >= 18.6:
            x, y = to_screen(M, 1134, 1680)
            L(ctx, ["sakarin"], x, y, t, 18.7, 74, size=38, t1=END, col=[PK])
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L(ctx, ["Elini yıkamadı,", "tatlandırıcıyı buldu."], 540, 260, t, -0.25, 61, size=60, t1=3.4, col=[BR, RD_])
    L(ctx, ["1878, Baltimore. Kimyager", "Constantin Fahlberg kömür", "katranıyla çalışıyordu."], 540, 1700, t, 3.7,
      62, size=46, t1=6.8)
    L(ctx, ["Akşam ellerini yıkamadan", "yemeğe oturdu."], 540, 1720, t, 6.9, 63, size=48, t1=10.0, col=[BR, RD_])
    L(ctx, ["Ekmek şeker gibi tatlıydı!"], 540, 210, t, 10.2, 64, size=52, t1=13.8, col=[PK])
    L(ctx, ["Laboratuvara koştu,", "masadaki her şeyi tattı."], 540, 210, t, 13.9, 65, size=48, t1=18.0,
      col=[BR, OR])
    bubble(ctx, ["Buldum,", "bu!"], 860, 560, (-180, 160), t, 14.6, 18.0, size=46)
    L(ctx, ["Sakarin: şekerden", "yaklaşık 300 kat tatlı."], 540, 280, t, 18.2, 66, size=50, t1=21.8, col=[BR, PK])
    L(ctx, ["Laboratuvarda hiçbir şeyi", "tatmayın ve ellerinizi", "yıkayın."], 540, 300, t, 21.9, 67,
      size=46, t1=END, col=[BR, BR, GR])
    L(ctx, ["Çayına şeker atar mısın?", "EVET / HAYIR, yoruma yaz!"], 540, 1770, t, 24.8, 68, size=42, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
