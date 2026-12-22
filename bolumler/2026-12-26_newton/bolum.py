"""Fcience – Newton'un elması efsanesi kil videosu (Cumartesi 26 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
NA = load(f'{_HERE}/n1.jpg'); NA2 = load(f'{_HERE}/n2.jpg')      # hepsi 1512x2688 (Gemini)
NB = load(f'{_HERE}/n3.jpg'); NC = load(f'{_HERE}/n4.jpg'); ND = load(f'{_HERE}/n5.jpg')
EYE = blink_mask(NA, NA2, (1120, 1270, 820, 1110), thr=0.1)

G = dict(
    hA=gauss(NA, 964, 1210, 190, 230), qA=gauss(NA, 624, 1650, 110, 190), apA=gauss(NA, 559, 718, 110, 150),
    hB=gauss(NB, 794, 1417, 300, 330), apB=gauss(NB, 756, 926, 140, 150), qB=gauss(NB, 284, 2150, 150, 260),
    nC=gauss(NC, 397, 1342, 120, 150), pC=gauss(NC, 529, 1644, 110, 80), fC=gauss(NC, 1040, 1285, 120, 150),
    apC=gauss(NC, 983, 2287, 90, 90),
    hD=gauss(ND, 699, 1096, 260, 280), mg=gauss(ND, 964, 1663, 140, 140),
)

def sB(t):
    hx, hy = rot_disp(NB, 794, 1700, math.radians(2 * math.sin(t * 1.7)), G['hB'])
    qx, qy = rot_disp(NB, 300, 2350, math.radians(6 * math.sin(t * 3)), G['qB'])
    ay = 12 * math.sin(t * 2.5) * G['apB']
    ax, _ = rot_disp(NB, 756, 830, math.radians(5 * math.sin(t * 1.9)), G['apB'])
    return warp(NB, hx + qx + ax, hy + qy + ay)

def sA(t):
    hx, hy = rot_disp(NA, 964, 1450, math.radians(2.5 * math.sin(t * 1.3)), G['hA'])
    qx, qy = rot_disp(NA, 650, 1800, math.radians(6 * math.sin(t * 2.4)), G['qA'])
    ax, ay = rot_disp(NA, 565, 600, math.radians(6 * math.sin(t * 1.6)), G['apA'])
    img = warp(NA, hx + qx + ax, hy + qy + ay)
    if any(b <= t < b + 0.17 for b in (5.25, 8.6)):
        img = img * (1 - EYE) + warp(NA2, hx + qx + ax, hy + qy + ay) * EYE
    return img

def sC(t):
    nx, ny = rot_disp(NC, 397, 1500, math.radians(2.5 * math.sin(t * 1.5)), G['nC'])
    px, py = rot_disp(NC, 470, 1640, math.radians(6 * math.sin(t * 3)), G['pC'])
    fx, fy = rot_disp(NC, 1040, 1450, math.radians(-2 * math.sin(t * 1.2)), G['fC'])
    k = clamp((t - 12.0) / 0.5)
    bounce = -60 * abs(math.sin(math.pi * 2 * k)) * (1 - k) if 12.0 <= t < 12.5 else 0
    img = warp(NC, nx + px + fx, ny + py + fy + bounce * G['apC'])
    return add_glow(img, 983, 2287, 120, (1, 0.6, 0.4), 0.6 * clamp(1 - abs(t - 12.2) / 0.8))

def sD(t):
    hx, hy = rot_disp(ND, 699, 1350, math.radians(2.5 * math.sin(t * 1.4)), G['hD'])
    mx, my = rot_disp(ND, 1050, 1750, math.radians(5 * math.sin(t * 2.2)), G['mg'])
    img = warp(ND, hx + mx, hy + my)
    return add_glow(img, 1399, 1588, 150, (0.7, 0.85, 1.0), 0.15 + 0.05 * math.sin(t * 4))

def red_x(ctx, M, t):
    k = ease(prog(t, 1.4, 1.8))
    if k <= 0: return
    x, y = to_screen(M, 756, 926); r = 120 * k
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for c, w in (((1, 1, 1, 0.9), 30), ((0.85, 0.1, 0.1, 1), 20)):
        ctx.set_source_rgba(*c); ctx.set_line_width(w)
        ctx.move_to(x - r, y - r); ctx.line_to(x + r, y + r); ctx.move_to(x + r, y - r); ctx.line_to(x - r, y + r)
        ctx.stroke()

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD_ = (0.75, 0.12, 0.1); OR = (0.8, 0.45, 0.05); BL = (0.1, 0.3, 0.75)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 770, 1220 + 60 * p, 1.2 - 0.1 * p, jit)
    elif t < 10.0:
        img = sA(t); p = ease(prog(t, 3.5, 10.0))
        out, M = camera(img, 756, 1344 - 40 * p, 1.0 + 0.1 * p, jit)
    elif t < 18.0:
        img = sC(t); p = ease(prog(t, 10.0, 18.0))
        hit = max(0, 1 - (t - 12.0) * 3) if t >= 12.0 else 0
        out, M = camera(img, 756 - 40 * p, 1344 + 20 * p, 1.0 + 0.08 * p + 0.04 * hit,
                        (jit[0] + 8 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 12.0 <= t < 12.1: out = out * 0.6 + np.array([0.4, 0.25, 0.15], np.float32)
    elif t < END:
        img = sD(t); p = ease(prog(t, 18.0, END))
        out, M = camera(img, 756, 1344 - 40 * p, 1.0 + 0.1 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    L = label
    if t < 3.5: red_x(ctx, M, t)
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L(ctx, ["Newton'un kafasına", "elma düşmedi."], 540, 250, t, -0.25, 61, size=62, t1=3.4, col=[BR, RD_])
    L(ctx, ["1666: veba yüzünden üniversite", "kapandı, Newton köyüne döndü."], 540, 250, t, 3.7, 62, size=44,
      t1=6.8)
    L(ctx, ["Herkes elmanın kafasına", "düştüğünü anlatır."], 540, 250, t, 6.9, 63, size=48, t1=10.0, col=[BR, RD_])
    L(ctx, ["Hikâyeyi Newton yaşlılığında", "arkadaşına kendisi anlattı."], 540, 270, t, 10.2, 64, size=44,
      t1=13.8, col=[BR, BL])
    L(ctx, ["Elma yere düştü.", "Kafasına değil!"], 540, 270, t, 13.9, 65, size=52, t1=18.0, col=[BR, RD_])
    bubble(ctx, ["Neden hep", "dümdüz aşağı?"], 330, 640, (-20, 210), t, 14.6, 18.0, size=42)
    L(ctx, ["Bu el yazması bugün internette,", "herkes okuyabiliyor."], 540, 280, t, 18.2, 66, size=44, t1=21.8,
      col=[BR, BL])
    L(ctx, ["Kafaya düşen elma çizgi", "filmlerin icadı. Newton", "sadece çayını içiyordu."], 540, 300, t, 21.9, 67,
      size=46, t1=END, col=[BR, BR, GR])
    L(ctx, ["Sen bu efsaneye inanıyor muydun?", "EVET / HAYIR, yoruma yaz!"], 540, 1770, t, 24.8, 68, size=40,
      t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
