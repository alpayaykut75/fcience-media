"""Fcience – Esneme neden bulaşıcı kil videosu (Cuma 1 Ocak 2027)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
EA = load(f'{_HERE}/e1.jpg'); EA2 = load(f'{_HERE}/e2.jpg')
EB = load(f'{_HERE}/e3.jpg'); EC = load(f'{_HERE}/e4.jpg'); ED = load(f'{_HERE}/e5.jpg')
KA, KA2, KB, KC, KD = EA, EA2, EB, EC, ED
EYE = blink_mask(EA, EA2, (760, 960, 400, 840), thr=0.1)
G = dict(
    hA=gauss(EA, 620, 900, 230, 260), cat=gauss(EA, 720, 1440, 180, 130), st=gauss(EA, 160, 1560, 70, 150),
    hB=gauss(EB, 760, 1150, 520, 520), jaw=gauss(EB, 860, 1430, 260, 200),
    tec=gauss(EC, 520, 1450, 200, 260), hnd=gauss(EC, 760, 1520, 160, 120), scr=gauss(EC, 1080, 1080, 260, 220),
    hD=gauss(ED, 640, 1000, 230, 260), catD=gauss(ED, 720, 1400, 160, 140), tree=gauss(ED, 1250, 1100, 150, 280),
)

def sB(t):
    s = 1 + 0.03 * math.sin(t * 1.6)
    hx, hy = rot_disp(EB, 760, 1500, math.radians(3 * math.sin(t * 1.4)), G['hB'])
    jy = (12 + 12 * math.sin(t * 2.2)) * G['jaw']
    return warp(EB, hx, hy - jy)

def sA(t):
    hx, hy = rot_disp(EA, 620, 1150, math.radians(2.5 * math.sin(t * 1.1)), G['hA'])
    cy = 6 * math.sin(t * 1.8) * G['cat']
    sx = 8 * math.sin(t * 2.5 + 1) * G['st']
    img = warp(EA, hx + sx, hy + cy)
    if any(b <= t < b + 0.17 for b in (5.25, 8.6)):
        img = img * (1 - EYE) + warp(EA2, hx + sx, hy + cy) * EYE
    return add_glow(img, 1420, 780, 120, (1, 0.85, 0.5), 0.25 + 0.05 * math.sin(t * 3))

def sC(t):
    sh = 6 * math.sin(t * 25) if t < 12.0 else 0
    tx, ty = rot_disp(EC, 520, 1700, math.radians(2 * math.sin(t * 1.7)), G['tec'])
    img = warp(EC, tx + sh * G['hnd'], ty)
    on = 0.9 if t >= 12.0 else 0.15 + 0.15 * math.sin(t * 6)
    img = add_glow(img, 925, 1700, 90, (1, 0.15, 0.1), on)
    return add_glow(img, 1080, 1080, 300, (0.7, 0.9, 1.0), 0.1 + 0.05 * math.sin(t * 9))

def sD(t):
    hx, hy = rot_disp(ED, 640, 1250, math.radians(3 * math.sin(t * 1.3)), G['hD'])
    cx, cy = rot_disp(ED, 720, 1500, math.radians(3 * math.sin(t * 1.7)), G['catD'])
    img = warp(ED, hx + cx, hy + cy)
    for i, (x, y) in enumerate(((1200, 900), (1300, 1150), (1180, 1250), (1280, 950), (800, 300), (1000, 400))):
        img = add_glow(img, x, y, 25, (1, 0.85, 0.4), 0.35 * (0.5 + 0.5 * math.sin(t * 5 + i * 1.7)))
    return img

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD_ = (0.75, 0.12, 0.1); OR = (0.8, 0.45, 0.05); BL = (0.1, 0.3, 0.75)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 756, 1300, 1.05 + 0.08 * p, jit)
    elif t < 10.0:
        img = sA(t); p = ease(prog(t, 3.5, 10.0))
        out, M = camera(img, 756, 1344 - 50 * p, 1.0 + 0.1 * p, jit)
    elif t < 18.0:
        img = sC(t); p = ease(prog(t, 10.0, 18.0))
        hit = max(0, 1 - (t - 12.0) * 3) if t >= 12.0 else 0
        out, M = camera(img, 756, 1344 - 30 * p, 1.0 + 0.08 * p + 0.04 * hit,
                        (jit[0] + 8 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 12.0 <= t < 12.1: out = out * 0.6 + np.array([0.15, 0.25, 0.4], np.float32)
    elif t < END:
        img = sD(t); p = ease(prog(t, 18.0, END))
        out, M = camera(img, 756, 1344 - 40 * p, 1.0 + 0.1 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    L = label
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L(ctx, ["Bu videoyu izlerken", "esneyeceksin."], 540, 1700, t, -0.25, 61, size=60, t1=3.4, col=[BR, RD_])
    L(ctx, ["Biri esneyince", "sen de esnersin."], 540, 1720, t, 3.7, 62, size=50, t1=6.8)
    L(ctx, ["Buna \u201cbulaşıcı esneme\u201d deniyor.", "Köpekler ve şempanzeler de yapıyor!"], 540, 1720, t, 6.9, 63,
      size=40, t1=10.0, col=[BR, BL])
    L(ctx, ["2017'de 36 kişiye", "esneme videoları izletildi."], 540, 1720, t, 10.2, 64, size=46, t1=13.8, col=[BR, BL])
    L(ctx, ["\u201cEsneme!\u201d denince", "esneme isteği daha da arttı!"], 540, 1720, t, 13.9, 65, size=48, t1=18.0,
      col=[BR, RD_])
    bubble(ctx, ["Basmayacağım...", "basmayacağım..."], 330, 600, (-20, 190), t, 14.6, 18.0, size=40)
    L(ctx, ["Sebep: beynin hareket bölgesi", "karşındakini taklit ediyor."], 540, 1720, t, 18.2, 66, size=44, t1=21.8,
      col=[BR, BL])
    L(ctx, ["Esnediysen beynin", "gayet iyi çalışıyor.", "Ya da yılbaşı gecesi hiç uyumadın!"], 540, 250, t, 21.9, 67, size=44,
      t1=END, col=[BR, BR, GR])
    L(ctx, ["Bu videoda esnedin mi?", "EVET / HAYIR, yoruma yaz!"], 540, 1770, t, 24.8, 68, size=40, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
