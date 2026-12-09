"""Fcience – Venüs: günü yılından uzun gezegen kil videosu (Çarşamba 9 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
VA = load(f'{_HERE}/vA.png')                       # 941x1672 (ChatGPT) – sandalye + saat
VA2 = cv2.resize(load(f'{_HERE}/vA2.jpg'), (VA.shape[1], VA.shape[0]), interpolation=cv2.INTER_AREA)
VB = load(f'{_HERE}/vB.jpg'); VC = load(f'{_HERE}/vC.jpg'); VD = load(f'{_HERE}/vD.jpg')   # 1449x2576
EYE = blink_mask(VA, VA2, (540, 690, 360, 620), thr=0.1)

G = dict(
    hA=gauss(VA, 480, 620, 170, 170), clk=gauss(VA, 725, 781, 120, 120), bA=gauss(VA, 470, 900, 300, 350),
    hB=gauss(VB, 640, 1230, 200, 200), arm=gauss(VB, 1080, 1150, 150, 190),
    ven=gauss(VC, 406, 1130, 330, 330), ear=gauss(VC, 1072, 1333, 300, 300),
    hD=gauss(VD, 869, 1014, 230, 230), fan=gauss(VD, 470, 1060, 170, 200), bD=gauss(VD, 900, 1400, 400, 500),
    cake=gauss(VD, 1261, 1760, 110, 110), sky=gauss(VD, 724, 500, 900, 600),
)

def sA(t):
    dx, dy = rot_disp(VA, 470, 790, math.radians(1.8 * math.sin(t * 1.5)), G['hA'])
    ring = prog(t, 11.8, 11.85) * (1 - prog(t, 12.6, 12.9))
    cx, cy = rot_disp(VA, 725, 781, math.radians(9 * ring * math.sin(t * 70) + 2 * math.sin(t * 2)), G['clk'])
    dy = dy + cy - 5 * math.sin(t * 1.6) * G['bA']; dx = dx + cx
    img = warp(VA, dx, dy)
    if any(b <= t < b + 0.17 for b in (10.9, 14.6, 16.9)):
        img = img * (1 - EYE) + warp(VA2, dx, dy) * EYE
    sun = 0.15 + 0.15 * math.sin(t * 3) + 0.6 * prog(t, 11.9, 12.3) * (1 - 0.6 * prog(t, 13.5, 15))
    return add_glow(img, 122, 555, 230, (1.0, 0.85, 0.4), 1.6 * sun)

def sB(t):
    dx, dy = rot_disp(VB, 640, 1400, math.radians(2.2 * math.sin(t * 2.2)), G['hB'])
    ax, ay = rot_disp(VB, 960, 1390, math.radians(12 * math.sin(t * 7)), G['arm'])
    return warp(VB, dx + ax, dy + ay)

def sC(t):
    vx, vy = rot_disp(VC, 420, 2029, math.radians(1.2 * math.sin(t * 0.9)), G['ven'])
    ex, ey = rot_disp(VC, 1058, 2058, math.radians(3.5 * math.sin(t * 6.5)), G['ear'])
    ey = ey + 14 * abs(math.sin(t * 6.5)) * G['ear']
    return warp(VC, vx + ex, vy + ey)

def sD(t):
    yy, xx = grid(VD)
    shim = 3.0 * np.sin(yy / 38 + t * 9) * G['sky']
    hx, hy = rot_disp(VD, 860, 1250, math.radians(-2 + 2.5 * math.sin(t * 0.9)), G['hD'])
    fx, fy = rot_disp(VD, 420, 1188, math.radians(14 * math.sin(t * 9)), G['fan'])
    melt = 10 * prog(t, 18, END) * G['cake']
    return warp(VD, shim + hx + fx, hy + fy - melt - 3 * math.sin(t * 1.2) * G['bD'])

# uçuşan takvim yaprakları (ekran koordinatı)
rng = np.random.default_rng(91)
PAGES = [(rng.uniform(0, 1), rng.choice([-1, 1]) * rng.uniform(0.5, 1), rng.uniform(0.6, 1.3), rng.uniform(0, 6.3)) for _ in range(18)]

def pages(ctx, t):
    for i, (ph, dirx, sp, w) in enumerate(PAGES):
        k = (ph + t * 0.45 * sp) % 1
        x = 540 + dirx * (300 + 450 * k) + 30 * math.sin(t * 3 + w); y = 1350 - 1250 * k + 300 * k * k
        a = clamp(k * 6) * clamp((1 - k) * 4)
        ctx.save(); ctx.translate(x, y); ctx.rotate(w + t * 2.5 * dirx)
        ctx.scale(0.3 + 0.7 * abs(math.cos(t * 4 * sp + w)), 1)
        ctx.rectangle(-45, -32, 90, 64); ctx.set_source_rgba(0.97, 0.95, 0.9, 0.95 * a); ctx.fill_preserve()
        ctx.set_source_rgba(0.55, 0.45, 0.35, 0.6 * a); ctx.set_line_width(2); ctx.stroke()
        ctx.rectangle(-45, -32, 90, 14); ctx.set_source_rgba(0.85, 0.2, 0.15, 0.85 * a); ctx.fill()
        ctx.restore()

def spin_arrow(ctx, M, cx, cy, r, ang, a):
    x, y = to_screen(M, cx, cy); r = r * M[0, 0]
    ctx.save(); ctx.translate(x, y); ctx.scale(1, 0.32); ctx.rotate(ang)
    ctx.new_path(); ctx.arc(0, 0, r, 0.3, 4.6); ctx.restore()
    ctx.set_source_rgba(1, 0.9, 0.5, 0.9 * a); ctx.set_line_width(9); ctx.stroke()
    hx = x + r * math.cos(4.6 + ang); hy = y + 0.32 * r * math.sin(4.6 + ang)
    glow_dot(ctx, hx, hy, 14, (1, 0.9, 0.5), a)

def steam(ctx, M, t):
    for i, (ix, iy) in enumerate(((1261, 1690), (869, 760), (1300, 1700))):
        for j in range(3):
            k = (t * 0.5 + j / 3 + i * 0.2) % 1
            x, y = to_screen(M, ix + 25 * math.sin(k * 9 + i), iy - 260 * k)
            glow_dot(ctx, x, y, 22 + 30 * k, (1, 1, 1), 0.35 * (1 - k) * clamp(k * 5))

def sweat(ctx, M, t):
    for ox, ph in ((-130, 0.0), (140, 0.45)):
        k = (t * 0.8 + ph) % 1
        x, y = to_screen(M, 869 + ox, 960 + 220 * k)
        water_drop(ctx, x, y, 17, 1 - k)

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD = (0.75, 0.12, 0.1); OR = (0.85, 0.4, 0.05); BL = (0.1, 0.3, 0.75)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 700 - 20 * p, 1280 + 60 * p, 1.4 - 0.25 * p, jit)
    elif t < 10.0:
        img = sC(t); p = ease(prog(t, 3.5, 10.0))
        out, M = camera(img, 724 + 30 * p, 1288 - 40 * p, 1.0 + 0.1 * p, jit)
    elif t < 18.0:
        img = sA(t); p = ease(prog(t, 10.0, 18.0))
        hit = max(0, 1 - (t - 11.9) * 3) if t >= 11.9 else 0
        out, M = camera(img, 480 + 30 * p, 840 + 40 * p, 1.0 + 0.14 * p + 0.04 * hit,
                        (jit[0] + 8 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 11.9 <= t < 12.0: out = out * 0.6 + np.array([0.35, 0.3, 0.15], np.float32)
    elif t < END:
        img = sD(t); p = ease(prog(t, 18.0, END))
        out, M = camera(img, 724 + 60 * p, 1288 + 40 * p, 1.0 + 0.09 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    L = label
    if t < 3.5: pages(ctx, t)
    if 3.5 <= t < 10.0:
        a = clamp((t - 3.8) * 3)
        spin_arrow(ctx, M, 406, 1130, 380, t * 0.25, a); spin_arrow(ctx, M, 1072, 1333, 350, t * 6, a)
        vx, vy = to_screen(M, 406, 1560); ex, ey = to_screen(M, 1072, 1720)
        L(ctx, ["1 tur: 243 gün"], vx, vy, t, 4.4, 71, size=40, t1=10.0, col=[OR])
        L(ctx, ["1 tur: 1 gün"], ex, ey, t, 4.8, 72, size=40, t1=10.0, col=[BL])
    if 10.0 <= t < 18.0 and t >= 12.0:
        sx, sy = to_screen(M, 122, 555)
        r = clamp((t - 11.9) * 2)
        glow_dot(ctx, sx, sy + 50 * (1 - ease(r)), 90, (1, 0.9, 0.5), 0.8 * r)
        L(ctx, ["BATI"], max(sx, 0) + 120, sy - 120, t, 12.1, 73, size=42, t1=18.0, col=[RD])
    if 18.0 <= t < END: steam(ctx, M, t); sweat(ctx, M, t)
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L(ctx, ["Burada bir gün,", "bir yıldan uzun."], 540, 300, t, -0.25, 61, size=62, t1=3.4, col=[BR, OR])
    L(ctx, ["Venüs kendi etrafında", "243 günde dönüyor."], 540, 280, t, 3.7, 62, size=54, t1=6.8, col=[BR, OR])
    L(ctx, ["Güneş'in etrafında ise", "225 günde!"], 540, 280, t, 6.9, 63, size=54, t1=10.0, col=[BR, RD])
    L(ctx, ["Üstelik ters dönüyor:", "Güneş BATIDAN doğuyor!"], 540, 280, t, 10.2, 64, size=52, t1=15.3, col=[BR, RD])
    bubble(ctx, ["Doğu neredeydi ya?"], 600, 400, (-90, 140), t, 13.0, 15.3, size=48)
    L(ctx, ["Bir gün doğumundan ötekine:", "117 Dünya günü."], 540, 280, t, 15.4, 65, size=50, t1=18.0, col=[BR, OR])
    L(ctx, ["Bir de kurşunu", "eritecek kadar sıcak."], 540, 280, t, 18.2, 66, size=54, t1=21.4, col=[BR, RD])
    L(ctx, ["Yani orada bir gün bitmeden", "yeni yaşına girersin.", "Pastaya yetiş de gör!"], 540, 300, t, 21.5, 67, size=50,
      t1=END, col=[BR, BR, GR])
    L(ctx, ["Günün yılından uzun olsa", "ne yapardın? Yoruma yaz!"], 540, 1440, t, 24.6, 68, size=48, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
