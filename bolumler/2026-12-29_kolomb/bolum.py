"""Fcience – Kolomb ve düz dünya efsanesi kil videosu (Salı 29 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
KA = load(f'{_HERE}/k1.jpg'); KA2 = load(f'{_HERE}/k2.jpg')      # hepsi 1512x2688 (Gemini)
KB = load(f'{_HERE}/k3.jpg'); KD = load(f'{_HERE}/k4.jpg'); KC = load(f'{_HERE}/k5.jpg')
EYE = blink_mask(KA, KA2, (800, 930, 730, 970), thr=0.1)

G = dict(
    hA=gauss(KA, 850, 880, 190, 230), gA=gauss(KA, 435, 1436, 150, 150), rA=gauss(KA, 1077, 1590, 110, 220),
    hB=gauss(KB, 794, 832, 190, 220), arm=gauss(KB, 600, 700, 330, 420), sL=gauss(KB, 170, 1550, 120, 170),
    sR=gauss(KB, 1323, 1588, 120, 170), sail=gauss(KB, 756, 500, 500, 400),
    hC=gauss(KC, 302, 860, 160, 200), gC=gauss(KC, 548, 1342, 130, 130), bg=gauss(KC, 983, 1210, 230, 230),
    s1=gauss(KC, 870, 945, 110, 140), s2=gauss(KC, 1228, 945, 110, 140),
    hD=gauss(KD, 775, 813, 180, 210), par=gauss(KD, 567, 1077, 90, 120), mp=gauss(KD, 832, 1360, 260, 180),
)

def sB(t):
    hx, hy = rot_disp(KB, 794, 1050, math.radians(3 * math.sin(t * 2.0)), G['hB'])
    ax, ay = rot_disp(KB, 870, 1058, math.radians(6 * math.sin(t * 2.6)), G['arm'])
    lx, ly = rot_disp(KB, 170, 1750, math.radians(3 * math.sin(t * 1.3)), G['sL'])
    rx, ry = rot_disp(KB, 1323, 1780, math.radians(-3 * math.sin(t * 1.1)), G['sR'])
    sw = 10 * math.sin(t * 1.7) * G['sail']
    return warp(KB, hx + ax + lx + rx + sw, hy + ay + ly + ry)

def sA(t):
    hx, hy = rot_disp(KA, 850, 1100, math.radians(2.5 * math.sin(t * 1.4)), G['hA'])
    gx, gy = rot_disp(KA, 435, 1436, math.radians(10 * math.sin(t * 1.2)), G['gA'])
    rx, ry = rot_disp(KA, 1077, 1400, math.radians(3 * math.sin(t * 1.9)), G['rA'])
    img = warp(KA, hx + gx + rx, hy + gy + ry)
    if any(b <= t < b + 0.17 for b in (5.25, 8.6)):
        img = img * (1 - EYE) + warp(KA2, hx + gx + rx, hy + gy + ry) * EYE
    img = add_glow(img, 238, 1160, 70, (1, 0.8, 0.4), 0.25 + 0.1 * math.sin(t * 8))
    return add_glow(img, 1452, 1310, 70, (1, 0.8, 0.4), 0.25 + 0.1 * math.sin(t * 7))

def sC(t):
    hx, hy = rot_disp(KC, 302, 1050, math.radians(2.5 * math.sin(t * 1.5)), G['hC'])
    gx, gy = rot_disp(KC, 548, 1342, math.radians(4 * math.sin(t * 2.2)), G['gC'])
    k = clamp((t - 12.0) / 0.4)
    thud = -30 * math.sin(math.pi * k) * (1 - k) if 12.0 <= t < 12.4 else 0
    bx, by = rot_disp(KC, 983, 1210, math.radians(3 * math.sin(t * 1.2)), G['bg'])
    ax, ay = rot_disp(KC, 870, 1100, math.radians(2 * math.sin(t * 1.6)), G['s1'])
    cx, cy = rot_disp(KC, 1228, 1100, math.radians(-2 * math.sin(t * 1.4)), G['s2'])
    img = warp(KC, hx + gx + bx + ax + cx, hy + gy + by + ay + cy + thud * G['bg'])
    return add_glow(img, 983, 1210, 260, (0.6, 0.85, 1.0), 0.1 + 0.5 * clamp(1 - abs(t - 12.2) / 0.8))

def sD(t):
    hx, hy = rot_disp(KD, 775, 1000, math.radians(3 * math.sin(t * 2.4)), G['hD'])
    px, py = rot_disp(KD, 567, 1150, math.radians(8 * math.sin(t * 3.3)), G['par'])
    mx, my = rot_disp(KD, 832, 1500, math.radians(2 * math.sin(t * 1.8)), G['mp'])
    return warp(KD, hx + px + mx, hy + py + my)

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD_ = (0.75, 0.12, 0.1); OR = (0.8, 0.45, 0.05); BL = (0.1, 0.3, 0.75)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 756, 1150 + 60 * p, 1.15 - 0.1 * p, jit)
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
    L(ctx, ["Kolomb dünyanın yuvarlak", "olduğunu kanıtlamadı."], 540, 1700, t, -0.25, 61, size=56, t1=3.4,
      col=[BR, RD_])
    L(ctx, ["1492'de okumuş herkes dünyanın", "yuvarlak olduğunu biliyordu."], 540, 1720, t, 3.7, 62, size=44,
      t1=6.8)
    L(ctx, ["Eski Yunanlılar bunu", "2.000 yıl önce hesaplamıştı."], 540, 1720, t, 6.9, 63, size=46, t1=10.0,
      col=[BR, BL])
    L(ctx, ["Asıl kavga", "dünyanın BOYUYDU."], 540, 1720, t, 10.2, 64, size=52, t1=13.8, col=[BR, RD_])
    L(ctx, ["Kolomb dünyayı çok küçük", "hesaplamıştı. Bilginler haklıydı!"], 540, 1720, t, 13.9, 65, size=44,
      t1=18.0, col=[BR, OR])
    bubble(ctx, ["Asya o kadar", "yakın değil!"], 780, 330, (90, 200), t, 14.6, 18.0, size=42)
    L(ctx, ["Düz dünya efsanesini 1828'de", "bir yazar uydurdu."], 540, 1720, t, 18.2, 66, size=44, t1=21.8,
      col=[BR, BL])
    L(ctx, ["Yani Kolomb haklı çıktı, çünkü", "yanlış hesapladı.", "Yolda Amerika vardı."], 540, 250, t, 21.9,
      67, size=44, t1=END, col=[BR, BR, GR])
    L(ctx, ["Sen de okulda böyle mi öğrendin?", "EVET / HAYIR, yoruma yaz!"], 540, 1770, t, 24.8, 68, size=40,
      t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
