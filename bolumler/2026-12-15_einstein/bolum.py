"""Fcience – Einstein'ın beyni kil videosu (Salı 15 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
EA = load(f'{_HERE}/eA.png')                       # 941x1672 (ChatGPT) – 1955 laboratuvarı
EA2 = cv2.resize(load(f'{_HERE}/e2.jpg'), (EA.shape[1], EA.shape[0]), interpolation=cv2.INTER_AREA)
EB = load(f'{_HERE}/e3.jpg'); EC = load(f'{_HERE}/e4.jpg'); ED = load(f'{_HERE}/e5.jpg')   # 1449x2576
EYE = blink_mask(EA, EA2, (320, 440, 240, 510), thr=0.1)

G = dict(
    hA=gauss(EA, 376, 388, 150, 140), jar=gauss(EA, 682, 560, 150, 190), bA=gauss(EA, 494, 894, 300, 400),
    hB=gauss(EB, 941, 887, 160, 150), jarB=gauss(EB, 1122, 1267, 170, 170), bB=gauss(EB, 900, 1400, 360, 600),
    hC=gauss(EC, 869, 778, 170, 160), hand=gauss(EC, 688, 1593, 120, 100), jarsC=gauss(EC, 471, 1683, 160, 110),
    hD=gauss(ED, 543, 923, 170, 170), mag=gauss(ED, 597, 1412, 110, 130), arm=gauss(ED, 905, 1394, 120, 110),
)

def sB(t):
    step = math.sin(t * 5)
    dx, dy = rot_disp(EB, 869, 2050, math.radians(2.5 * step), G['bB'])
    hx, hy = rot_disp(EB, 941, 1020, math.radians(4 * math.sin(t * 2.3)), G['hB'])
    img = warp(EB, dx + hx, dy + hy - 10 * abs(step) * G['bB'] - 4 * step * G['jarB'])
    img = add_glow(img, 1014, 340, 160, (1, 0.9, 0.6), 0.2 + 0.15 * (math.sin(t * 17) > 0.6))
    return add_glow(img, 1122, 1267, 130, (1, 0.6, 0.65), 0.2 + 0.1 * math.sin(t * 3))

def sA(t):
    dx, dy = rot_disp(EA, 388, 506, math.radians(2.2 * math.sin(t * 1.4)), G['hA'])
    dy = dy - 8 * (0.5 + 0.5 * math.sin(t * 1.8)) * G['jar'] - 5 * math.sin(t * 1.6) * G['bA']
    img = warp(EA, dx, dy)
    if any(b <= t < b + 0.17 for b in (5.4, 8.6)):
        img = img * (1 - EYE) + warp(EA2, dx, dy) * EYE
    return add_glow(img, 682, 580, 140, (1, 0.75, 0.75), 0.2 + 0.12 * math.sin(t * 2.6))

def sC(t):
    dx, dy = rot_disp(EC, 869, 1000, math.radians(2.5 * math.sin(t * 1.5)), G['hC'])
    op = prog(t, 11.8, 12.2)
    hy = -14 * op * G['hand'] + 3 * math.sin(t * 9) * G['hand']
    img = warp(EC, dx, dy + hy - 4 * op * G['jarsC'])
    hit = clamp(1 - abs(t - 12.2) / 0.9)
    return add_glow(img, 471, 1683, 200, (1, 0.8, 0.8), 0.15 + 0.7 * hit + 0.1 * math.sin(t * 3) * op)

def sD(t):
    dx, dy = rot_disp(ED, 543, 1080, math.radians(2.5 * math.sin(t * 1.3)), G['hD'])
    mx, my = rot_disp(ED, 560, 1500, math.radians(6 * math.sin(t * 2.4)), G['mag'])
    ax, ay = rot_disp(ED, 820, 1420, math.radians(7 * math.sin(t * 3.1)), G['arm'])
    return warp(ED, dx + mx + ax, dy + my + ay)

def sweat(ctx, M, t):
    for ox, ph in ((-110, 0.0), (120, 0.5)):
        k = (t * 1.1 + ph) % 1
        x, y = to_screen(M, 941 + ox, 820 + 200 * k)
        water_drop(ctx, x, y, 16, 1 - k)

def sparkle(ctx, M, t, x0, y0, t0, n=8):
    k = t - t0
    if not (0 <= k < 1.0): return
    x, y = to_screen(M, x0, y0)
    for i in range(n):
        a = i * 2 * math.pi / n + 0.3; d = 60 + 220 * k
        glow_dot(ctx, x + d * math.cos(a), y + d * math.sin(a) * 0.8, 10, (1, 0.95, 0.7), 1 - k)

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD = (0.75, 0.12, 0.1); OR = (0.8, 0.45, 0.05); BL = (0.1, 0.3, 0.75); PK = (0.75, 0.25, 0.4)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 900 - 60 * p, 1150 + 40 * p, 1.35 - 0.15 * p, jit)
    elif t < 10.0:
        img = sA(t); p = ease(prog(t, 3.5, 10.0))
        out, M = camera(img, 470 + 20 * p, 836 + 24 * p, 1.0 + 0.12 * p, jit)
    elif t < 18.0:
        img = sC(t); p = ease(prog(t, 10.0, 18.0))
        hit = max(0, 1 - (t - 12.0) * 3) if t >= 12.0 else 0
        out, M = camera(img, 724 - 24 * p, 1288 + 60 * p, 1.0 + 0.1 * p + 0.04 * hit,
                        (jit[0] + 8 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 12.0 <= t < 12.1: out = out * 0.6 + np.array([0.3, 0.25, 0.35], np.float32)
    elif t < END:
        img = sD(t); p = ease(prog(t, 18.0, END))
        out, M = camera(img, 724 + 36 * p, 1288 + 40 * p, 1.0 + 0.1 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    L = label
    if t < 3.5: sweat(ctx, M, t)
    if 10.0 <= t < 18.0: sparkle(ctx, M, t, 471, 1683, 12.0)
    if 18.0 <= t < END:
        x1, y1 = to_screen(M, 815, 1470); x2, y2 = to_screen(M, 1158, 1360)
        L(ctx, ["Einstein", "1.230 g"], x1, y1, t, 18.6, 71, size=36, t1=END, col=[BR, PK])
        L(ctx, ["ortalama", "~1.400 g"], x2, y2, t, 19.1, 72, size=36, t1=END, col=[BR, BL])
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L(ctx, ["Einstein'ın beyni", "çalındı."], 540, 300, t, -0.25, 61, size=64, t1=3.4, col=[BR, RD])
    L(ctx, ["1955: Einstein öldü,", "otopsiyi Thomas Harvey yaptı."], 540, 190, t, 3.7, 62, size=48, t1=6.8, col=[BR, BL])
    L(ctx, ["Beyni aileden izin almadan", "çıkarıp sakladı."], 540, 190, t, 6.9, 63, size=50, t1=10.0, col=[BR, RD])
    L(ctx, ["240 parçaya böldü,", "kavanozlarda tuttu."], 540, 280, t, 10.2, 64, size=54, t1=13.8)
    L(ctx, ["Bir dönem şıra kutusunda,", "bira soğutucusunun", "altında durdu!"], 540, 300, t, 13.9, 65, size=48,
      t1=18.0, col=[BR, BR, OR])
    bubble(ctx, ["Burası en", "serin yer."], 400, 620, (250, 30), t, 14.8, 18.0, size=46)
    L(ctx, ["Sonuç: Einstein'ın beyni", "ortalamadan bile hafifti."], 540, 280, t, 18.2, 66, size=50, t1=21.8,
      col=[BR, PK])
    L(ctx, ["Dâhilik beyin boyunda değilmiş.", "Kavanozda hiç değil."], 540, 280, t, 21.9, 67, size=46, t1=END,
      col=[BR, GR])
    L(ctx, ["Beynini bilime bağışlar mıydın?", "EVET / HAYIR, yoruma yaz!"], 540, 1760, t, 24.8, 68, size=42, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
