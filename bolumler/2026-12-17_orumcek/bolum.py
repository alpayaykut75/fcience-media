"""Fcience – Kafeinli örümcekler (NASA 1995) kil videosu (Perşembe 17 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
OA = load(f'{_HERE}/oA.png')                       # 941x1672 (ChatGPT) – kusursuz ağ
OA2 = cv2.resize(load(f'{_HERE}/o2.jpg'), (OA.shape[1], OA.shape[0]), interpolation=cv2.INTER_AREA)
OB = load(f'{_HERE}/oB.jpg'); OC = load(f'{_HERE}/oC.jpg'); OD = load(f'{_HERE}/oD.jpg')   # 1449x2576
EYE = blink_mask(OA, OA2, (680, 790, 370, 570), thr=0.1)

G = dict(
    sA=gauss(OA, 470, 730, 200, 170), webA=gauss(OA, 470, 700, 420, 500),
    sB=gauss(OB, 760, 1150, 280, 240), e1=gauss(OB, 670, 1195, 38, 38), e2=gauss(OB, 833, 1195, 38, 38),
    cup=gauss(OB, 344, 860, 90, 80),
    mag=gauss(OC, 507, 1502, 120, 150), sp=gauss(OC, 1195, 1303, 110, 110),
    hD=gauss(OD, 833, 1285, 200, 190), hands=gauss(OD, 615, 1520, 160, 90),
)

def sB(t):
    sh = math.sin(t * 31)
    img_dx = 7 * sh * G['sB']; img_dy = 5 * math.sin(t * 23) * G['sB']
    a1 = rot_disp(OB, 670, 1195, 1.2 * math.sin(t * 6), G['e1'])
    a2 = rot_disp(OB, 833, 1195, 1.2 * math.sin(t * 6 + 1), G['e2'])
    cx, cy = rot_disp(OB, 420, 930, math.radians(6 * math.sin(t * 9)), G['cup'])
    return warp(OB, img_dx + a1[0] + a2[0] + cx, img_dy + a1[1] + a2[1] + cy)

def sA(t):
    dx, dy = rot_disp(OA, 470, 900, math.radians(3 * math.sin(t * 1.4)), G['sA'])
    dy = dy - 6 * math.sin(t * 1.7) * G['sA'] + 3 * math.sin(t * 1.1) * G['webA']
    img = warp(OA, dx, dy)
    if any(b <= t < b + 0.17 for b in (5.2, 8.5)):
        img = img * (1 - EYE) + warp(OA2, dx, dy) * EYE
    return img

def sC(t):
    mx, my = rot_disp(OC, 471, 1629, math.radians(7 * math.sin(t * 1.8)), G['mag'])
    shake = 1 + 2 * clamp(1 - abs(t - 12.2))
    img = warp(OC, mx + 4 * shake * math.sin(t * 25) * G['sp'], my)
    return add_glow(img, 1231, 1303, 220, (1, 0.85, 0.55), 0.1 + 0.35 * clamp(1 - abs(t - 12.2) / 0.8))

def sD(t):
    dx, dy = rot_disp(OD, 900, 1500, math.radians(-2 + 3 * math.sin(t * 0.9)), G['hD'])
    hx = 5 * math.sin(t * 14) * G['hands']
    img = warp(OD, dx + hx, dy + 4 * abs(math.sin(t * 11)) * G['hands'])
    return add_glow(img, 362, 1086, 150, (1, 0.85, 0.5), 0.2 + 0.2 * (math.sin(t * 13) > 0.7))

rng = np.random.default_rng(8)
DEW = [(rng.uniform(80, 860), rng.uniform(150, 1250), rng.uniform(0, 6.3)) for _ in range(16)]

def dew(ctx, M, t):
    for (x, y, w) in DEW:
        a = clamp(math.sin(t * 2.0 + w * 3)) ** 3
        sx, sy = to_screen(M, x, y); glow_dot(ctx, sx, sy, 8, (1, 1, 0.9), 0.9 * a)

def steam(ctx, M, t):
    for j in range(3):
        k = (t * 0.6 + j / 3) % 1
        x, y = to_screen(M, 344 + 30 * math.sin(k * 8 + j), 800 - 300 * k)
        glow_dot(ctx, x, y, 22 + 25 * k, (1, 1, 1), 0.45 * (1 - k) * clamp(k * 5))

def jitter_lines(ctx, M, t):
    x, y = to_screen(M, 760, 1150)
    for i, a in enumerate((-2.6, -2.2, -0.9, -0.5)):
        r = 230 + 15 * math.sin(t * 30 + i)
        ctx.new_path(); ctx.move_to(x + r * math.cos(a), y + r * math.sin(a))
        ctx.line_to(x + (r + 50) * math.cos(a), y + (r + 50) * math.sin(a))
        ctx.set_source_rgba(0.25, 0.15, 0.08, 0.8); ctx.set_line_width(7); ctx.stroke()

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD = (0.75, 0.12, 0.1); OR = (0.8, 0.45, 0.05); BL = (0.1, 0.3, 0.75)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 740, 1158 + 20 * p, 1.4 - 0.2 * p, jit)
    elif t < 10.0:
        img = sA(t); p = ease(prog(t, 3.5, 10.0))
        out, M = camera(img, 470, 836 - 30 * p, 1.0 + 0.15 * p, jit)
    elif t < 18.0:
        img = sC(t); p = ease(prog(t, 10.0, 18.0))
        hit = max(0, 1 - (t - 12.0) * 3) if t >= 12.0 else 0
        out, M = camera(img, 724 + 70 * p, 1288 + 10 * p, 1.0 + 0.12 * p + 0.04 * hit,
                        (jit[0] + 8 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 12.0 <= t < 12.1: out = out * 0.6 + np.array([0.15, 0.25, 0.35], np.float32)
    elif t < END:
        img = sD(t); p = ease(prog(t, 18.0, END))
        out, M = camera(img, 724 + 36 * p, 1288, 1.0 + 0.1 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    L = label
    if t < 3.5: steam(ctx, M, t); jitter_lines(ctx, M, t)
    if 3.5 <= t < 10.0: dew(ctx, M, t)
    if 10.0 <= t < 18.0 and t >= 12.0:
        x, y = to_screen(M, 1231, 990)
        L(ctx, ["KAFEİN"], x, y, t, 12.1, 73, size=40, t1=18.0, col=[OR])
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L(ctx, ["Bu örümcek", "kahve içti."], 540, 300, t, -0.25, 61, size=66, t1=3.4, col=[BR, OR])
    L(ctx, ["Normalde örümcek ağı", "kusursuz bir geometri."], 540, 280, t, 3.7, 62, size=52, t1=6.8, col=[BR, GR])
    L(ctx, ["1995'te NASA'daki bilim insanları", "örümceklere farklı maddeler verdi."], 540, 280, t, 6.9, 63,
      size=44, t1=10.0, col=[BR, BL])
    L(ctx, ["Uyarıcı, esrar,", "uyku ilacı ve kafein."], 540, 280, t, 10.2, 64, size=54, t1=13.8)
    L(ctx, ["En dağınık ağ", "KAFEİNLİ örümceğinkiydi!"], 540, 280, t, 13.9, 65, size=52, t1=18.0, col=[BR, OR])
    bubble(ctx, ["Sadece bir", "yudum aldım!"], 640, 620, (190, 150), t, 14.6, 18.0, size=46)
    L(ctx, ["Amaç: kimyasalların zehirliliğini", "ağın şeklinden ölçmek."], 540, 280, t, 18.2, 66, size=44,
      t1=21.6, col=[BR, BL])
    L(ctx, ["Pazartesi ilk kahveden sonra", "yazdığın e-postalar da", "bu ağa benziyor."], 540, 300, t, 21.7, 67,
      size=46, t1=END, col=[BR, BR, GR])
    L(ctx, ["Günde kaç kahve?", "Yoruma sayıyla yaz!"], 540, 1760, t, 24.8, 68, size=46, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
