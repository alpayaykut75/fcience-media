"""Fcience – Arşimet 'Eureka' efsanesi kil videosu (Cumartesi 19 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
RA = load(f'{_HERE}/rA.png')                       # 941x1672 (ChatGPT) – küvet
RA2 = cv2.resize(load(f'{_HERE}/r2.jpg'), (RA.shape[1], RA.shape[0]), interpolation=cv2.INTER_AREA)
RB = load(f'{_HERE}/rB.jpg'); RC = load(f'{_HERE}/rC.jpg'); RD = load(f'{_HERE}/rD.jpg')   # 1449x2576
EYE = blink_mask(RA, RA2, (480, 630, 270, 480), thr=0.1)

G = dict(
    hA=gauss(RA, 370, 600, 170, 170), armA=gauss(RA, 700, 560, 130, 200), fallA=gauss(RA, 600, 1250, 320, 200),
    bB=gauss(RB, 670, 1250, 380, 650), aL=gauss(RB, 260, 850, 150, 170), aR=gauss(RB, 1100, 830, 150, 170),
    on=gauss(RB, 1159, 1417, 170, 220),
    hC=gauss(RC, 580, 1069, 200, 210), hand=gauss(RC, 489, 1674, 120, 110), sc=gauss(RC, 1108, 1650, 330, 250),
    hD=gauss(RD, 670, 773, 210, 210), fin=gauss(RD, 258, 820, 110, 170), rh=gauss(RD, 1236, 1597, 130, 120),
    lp=gauss(RD, 515, 1829, 150, 90), rp=gauss(RD, 992, 1816, 150, 90),
)

def sB(t):
    run = math.sin(t * 9)
    dy = -18 * abs(run) * G['bB']
    lx, ly = rot_disp(RB, 425, 1056, math.radians(10 * run), G['aL'])
    rx, ry = rot_disp(RB, 889, 1056, math.radians(-10 * run), G['aR'])
    bx, by = rot_disp(RB, 670, 1900, math.radians(2 * run), G['bB'])
    return warp(RB, lx + rx + bx + 3 * math.sin(t * 20) * G['on'], dy + ly + ry + by)

def sA(t):
    yy, xx = grid(RA)
    hx, hy = rot_disp(RA, 400, 760, math.radians(2.5 * math.sin(t * 1.4)), G['hA'])
    ax, ay = rot_disp(RA, 650, 820, math.radians(5 * math.sin(t * 2.0)), G['armA'])
    fy = 6 * np.sin(yy / 18 - t * 14) * G['fallA']
    img = warp(RA, hx + ax, hy + ay + fy)
    if any(b <= t < b + 0.17 for b in (5.2, 8.6)):
        img = img * (1 - EYE) + warp(RA2, hx + ax, hy + ay + fy) * EYE
    return add_glow(img, 680, 440, 120, (1, 0.85, 0.4), 0.2 + 0.15 * math.sin(t * 3))

def sC(t):
    hx, hy = rot_disp(RC, 580, 1300, math.radians(2 * math.sin(t * 1.3)), G['hC'])
    gx, gy = rot_disp(RC, 520, 1700, math.radians(8 * math.sin(t * 2.2)), G['hand'])
    wob = 4 * math.sin(t * 7) * clamp(1 - abs(t - 12.4) / 1.2) + 1.2 * math.sin(t * 1.5)
    sx, sy = rot_disp(RC, 1108, 1391, math.radians(wob), G['sc'])
    img = warp(RC, hx + gx + sx, hy + gy + sy)
    return add_glow(img, 927, 1800, 120, (1, 0.85, 0.4), 0.15 + 0.6 * clamp(1 - abs(t - 12.2) / 0.8))

def sD(t):
    hx, hy = rot_disp(RD, 670, 1000, math.radians(2.5 * math.sin(t * 1.5)), G['hD'])
    fx, fy = rot_disp(RD, 193, 1150, math.radians(7 * math.sin(t * 5)), G['fin'])
    rx, ry = rot_disp(RD, 1150, 1500, math.radians(6 * math.sin(t * 2.3)), G['rh'])
    tilt = 30 * ease(prog(t, 20.8, 21.6))
    img = warp(RD, hx + fx + rx, hy + fy + ry + tilt * G['lp'] - tilt * G['rp'])
    img = add_glow(img, 747, 1800, 260, (0.7, 0.85, 1.0), 0.1 + 0.05 * math.sin(t * 4))
    return add_glow(img, 515, 1800, 110, (1, 0.85, 0.4), 0.5 * clamp(1 - abs(t - 21.3) / 0.8))

rng = np.random.default_rng(23)
SPL = [(rng.uniform(-1, 1), rng.uniform(0, 1), rng.uniform(0, 6.3)) for _ in range(14)]

def splash(ctx, M, t):
    for (dx, ph, w) in SPL:
        k = (ph + t * 1.3) % 1
        x, y = to_screen(M, 670 + dx * 450 + 60 * k * dx, 1000 + 900 * k * k - 200 * k)
        water_drop(ctx, x, y, 11, 1 - k)

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD_ = (0.75, 0.12, 0.1); OR = (0.8, 0.45, 0.05); BL = (0.1, 0.3, 0.75)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 700 - 20 * p, 1100 + 60 * p, 1.35 - 0.15 * p, jit)
    elif t < 10.0:
        img = sA(t); p = ease(prog(t, 3.5, 10.0))
        out, M = camera(img, 470 + 10 * p, 836 - 30 * p, 1.0 + 0.12 * p, jit)
    elif t < 18.0:
        img = sC(t); p = ease(prog(t, 10.0, 18.0))
        hit = max(0, 1 - (t - 12.0) * 3) if t >= 12.0 else 0
        out, M = camera(img, 724 - 64 * p, 1288 + 12 * p, 1.0 + 0.12 * p + 0.04 * hit,
                        (jit[0] + 8 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 12.0 <= t < 12.1: out = out * 0.6 + np.array([0.15, 0.3, 0.4], np.float32)
    elif t < END:
        img = sD(t); p = ease(prog(t, 18.0, END))
        out, M = camera(img, 724, 1288 - 30 * p, 1.0 + 0.1 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    L = label
    if t < 3.5: splash(ctx, M, t)
    if 18.0 <= t < END and t >= 21.2:
        x, y = to_screen(M, 515, 1660)
        L(ctx, ["suda terazi"], x, y, t, 21.3, 74, size=36, t1=END, col=[OR])
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L(ctx, ["Arşimet'in Eureka'sı", "uydurma olabilir."], 540, 300, t, -0.25, 61, size=60, t1=3.4, col=[BR, RD_])
    L(ctx, ["Hikâye: Kral, kuyumcunun", "altına gümüş kattığından", "şüphelendi."], 540, 230, t, 3.7, 62, size=46,
      t1=6.8)
    L(ctx, ["Arşimet küvette taşan suyu", "görüp 'Eureka!' diye bağırdı."], 540, 200, t, 6.9, 63, size=46, t1=10.0,
      col=[BR, BL])
    L(ctx, ["Ama Arşimet bunu hiç yazmadı.", "Hikâye 200 yıl sonra anlatıldı."], 540, 280, t, 10.2, 64, size=44,
      t1=13.8, col=[BR, RD_])
    L(ctx, ["1586'da Galileo hesapladı:", "taşan su bu farkı ölçemez!"], 540, 280, t, 13.9, 65, size=46, t1=18.0,
      col=[BR, OR])
    bubble(ctx, ["Teraziye", "bakalım."], 230, 520, (200, 200), t, 14.6, 18.0, size=46)
    L(ctx, ["Muhtemelen suyun içinde terazi", "kullandı: kaldırma kuvveti."], 540, 280, t, 18.2, 66, size=44,
      t1=21.8, col=[BR, BL])
    L(ctx, ["Yani dâhi Arşimet'ti.", "Çıplak koşuyu hikâyeyi", "anlatan ekledi."], 540, 300, t, 21.9, 67, size=48,
      t1=END, col=[BR, BR, GR])
    L(ctx, ["En iyi fikirler duşta mı gelir?", "EVET / HAYIR, yoruma yaz!"], 540, 1770, t, 24.8, 68, size=42, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
