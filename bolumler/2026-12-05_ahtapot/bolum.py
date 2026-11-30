"""Fcience – Ahtapot: üç kalp, mavi kan kil videosu (Cumartesi 5 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
A1 = load(f'{_HERE}/a1.png')                       # 941x1672 (ChatGPT)
A2 = cv2.resize(load(f'{_HERE}/a2.jpg'), (A1.shape[1], A1.shape[0]), interpolation=cv2.INTER_AREA)
A3 = load(f'{_HERE}/a3.jpg'); A4 = load(f'{_HERE}/a4.jpg'); A5 = load(f'{_HERE}/a5.jpg')   # 1438x2576
EYE = blink_mask(A1, A2, (520, 700, 330, 620), thr=0.1)

G = dict(
    h1=gauss(A1, 457, 600, 190, 200), t1=gauss(A1, 784, 600, 110, 150), b1=gauss(A1, 470, 900, 330, 300),
    f1=gauss(A1, 144, 484, 80, 55), f2=gauss(A1, 784, 457, 80, 55),
    h3=gauss(A3, 640, 840, 260, 280), t3=gauss(A3, 1200, 1180, 130, 160),
    hb=gauss(A3, 767, 1318, 80, 75), hl=gauss(A3, 559, 1258, 45, 45), hr=gauss(A3, 939, 1198, 45, 45),
    h4=gauss(A4, 640, 840, 260, 280), tube=gauss(A4, 1150, 1000, 140, 200),
    b5=gauss(A5, 740, 1300, 330, 650), legs5=gauss(A5, 740, 1750, 520, 250),
)

def pulse_disp(img, cx, cy, k, g):
    yy, xx = grid(img)
    return (xx - cx) * k * g, (yy - cy) * k * g

def beat(t, ph):
    x = ((t + ph) * 1.4) % 1
    return math.exp(-((x - 0.1) / 0.06) ** 2) + 0.6 * math.exp(-((x - 0.3) / 0.06) ** 2)

def s1(t):
    dx, dy = rot_disp(A1, 470, 1050, math.radians(1.8 * math.sin(t * 1.8)), G['h1'])
    tx, ty = rot_disp(A1, 680, 860, math.radians(7 * math.sin(t * 5)), G['t1'])
    dy = dy + ty - 6 * math.sin(t * 1.6) * G['b1'] - 8 * math.sin(t * 2.5) * G['f1'] - 8 * math.sin(t * 2.2 + 1) * G['f2']
    dx = dx + tx + 6 * math.sin(t * 1.3) * G['f1'] - 6 * math.sin(t * 1.1) * G['f2']
    img = warp(A1, dx, dy)
    if any(b <= t < b + 0.17 for b in (2.0, 4.2)):
        img = img * (1 - EYE) + warp(A2, dx, dy) * EYE
    return img

def s3(t):
    dx, dy = rot_disp(A3, 640, 1200, math.radians(1.5 * math.sin(t * 1.7)), G['h3'])
    tx, ty = rot_disp(A3, 1100, 1300, math.radians(6 * math.sin(t * 4.5)), G['t3'])
    bx, by = pulse_disp(A3, 767, 1318, -0.14 * beat(t, 0.0), G['hb'])
    lx, ly = pulse_disp(A3, 559, 1258, -0.16 * beat(t, 0.35), G['hl'])
    rx, ry = pulse_disp(A3, 939, 1198, -0.16 * beat(t, 0.35), G['hr'])
    img = warp(A3, dx + tx + bx + lx + rx, dy + ty + by + ly + ry)
    for (x, y, r, ph) in ((767, 1318, 150, 0.0), (559, 1258, 90, 0.35), (939, 1198, 90, 0.35)):
        img = add_glow(img, x, y, r, (1.0, 0.25, 0.25), 0.25 * beat(t, ph))
    return img

def s4(t):
    dx, dy = rot_disp(A4, 640, 1200, math.radians(1.4 * math.sin(t * 1.6)), G['h4'])
    tx, ty = rot_disp(A4, 1060, 1250, math.radians(4 * math.sin(t * 3)), G['tube'])
    img = warp(A4, dx + tx, dy + ty)
    img = add_glow(img, 1150, 1000, 160, (0.3, 0.55, 1.0), 0.15 + 0.1 * math.sin(t * 5) + 0.4 * prog(t, 12.0, 12.3) * (1 - prog(t, 13.0, 14.0)))
    return img

def s5(t):
    step = math.sin(t * 5)
    dx = 10 * step * G['legs5']; dy = -12 * abs(step) * G['b5']
    rx, ry = rot_disp(A5, 740, 1500, math.radians(2.0 * step), G['b5'])
    return warp(A5, dx + rx, dy + ry)

rng = np.random.default_rng(33)
BUBS = [(rng.uniform(0, W), rng.uniform(0, 1), rng.uniform(5, 14), rng.uniform(0, 6.3)) for _ in range(22)]
DROPS = [12.0, 14.6, 17.2]

def bubbles(ctx, t, a=1.0):
    for (x, ph, r, w) in BUBS:
        k = (ph + t * 0.18) % 1
        xx = x + 14 * math.sin(t * 2 + w); yy = H * (1.05 - k * 1.1)
        ctx.new_path(); ctx.arc(xx, yy, r, 0, 6.283); ctx.set_source_rgba(1, 1, 1, 0.35 * a); ctx.set_line_width(2.5); ctx.stroke()
        ctx.new_path(); ctx.arc(xx - r * 0.35, yy - r * 0.35, r * 0.25, 0, 6.283); ctx.set_source_rgba(1, 1, 1, 0.6 * a); ctx.fill()

def blue_drop(ctx, M, t):
    s = M[0, 0]
    for d0 in DROPS:
        k = t - d0
        if not (0 <= k < 1.4): continue
        x, y = to_screen(M, 1225, 1110 + 600 * k * k)
        r = 24 * s
        g = cairo.RadialGradient(x - r * 0.3, y - r * 0.3, r * 0.1, x, y, r)
        g.add_color_stop_rgba(0, 0.7, 0.85, 1, 1); g.add_color_stop_rgba(1, 0.1, 0.35, 0.95, 1)
        ctx.new_path(); ctx.save(); ctx.translate(x, y); ctx.scale(1, 1.25); ctx.arc(0, 0, r, 0, 6.283); ctx.restore()
        ctx.set_source(g); ctx.fill()

def coin_glint(ctx, M, t):
    x, y = to_screen(M, 990, 1680)
    a = clamp(1 - abs(((t - 11.5) % 1.8) - 0.3) * 4)
    if a <= 0: return
    ctx.save(); ctx.translate(x, y); ctx.rotate(t)
    for ang in (0, math.pi / 2):
        ctx.save(); ctx.rotate(ang); ctx.scale(1, 0.12); ctx.arc(0, 0, 60 * a, 0, 6.283); ctx.restore()
        ctx.set_source_rgba(1, 0.95, 0.8, 0.9 * a); ctx.fill()
    ctx.restore(); glow_dot(ctx, x, y, 10, (1, 0.85, 0.6), 0.8 * a)

def sweat(ctx, M, t):
    for i, (ox, ph) in enumerate(((-150, 0.0), (160, 0.5))):
        k = (t * 0.9 + ph) % 1
        x, y = to_screen(M, 740 + ox + ox * 0.3 * k, 1000 + 200 * k)
        water_drop(ctx, x, y, 18, 1 - k)

CUTS = [5.0, 11.5, 19.5, END]

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 5.0:
        img = s1(t)
        z = 1.7 - 0.45 * ease(prog(t, 0, 0.6)) - 0.2 * ease(prog(t, 0.6, 5.0))
        out, M = camera(img, 470, 830, z, jit)
    elif t < 11.5:
        img = s3(t); p = ease(prog(t, 5.0, 11.5))
        out, M = camera(img, 719, 1288 - 20 * p, 1.0 + 0.18 * p, jit)
    elif t < 19.5:
        img = s4(t); p = ease(prog(t, 11.5, 19.5))
        hit = max(0, 1 - (t - 12.0) * 3) if t >= 12.0 else 0
        out, M = camera(img, 760 + 60 * p, 1288 - 30 * p, 1.02 + 0.15 * p + 0.05 * hit, (jit[0] + 8 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 12.0 <= t < 12.12: out = out * 0.65 + np.array([0.1, 0.2, 0.35], np.float32)
    elif t < END:
        img = s5(t); p = ease(prog(t, 19.5, END))
        out, M = camera(img, 719, 1288 - 40 * p, 1.0 + 0.12 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    if t < 19.5: bubbles(ctx, t)
    if 11.5 <= t < 19.5: blue_drop(ctx, M, t); coin_glint(ctx, M, t)
    if 19.5 <= t < END: sweat(ctx, M, t)
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L = label; GR = (0.2, 0.5, 0.1); RD = (0.75, 0.12, 0.1); BR = (0.16, 0.11, 0.08); BL = (0.1, 0.3, 0.75)
    L(ctx, ["Bu hayvanın 3 kalbi var.", "Ve kanı MAVİ!"], 540, 290, t, -0.25, 61, size=58, t1=3.0, col=[BR, BL])
    bubble(ctx, ["Kalp kırmak?", "Bende zor iş."], 760, 330, (-140, 150), t, 3.1, 5.0, size=50)
    L(ctx, ["2 kalp kanı solungaçlara,", "1 kalp tüm vücuda", "pompalıyor."], 540, 280, t, 5.2, 62, size=50, t1=11.5,
      col=[BR, BR, RD])
    L(ctx, ["Kanı mavi: oksijeni", "demir değil BAKIR taşıyor."], 540, 270, t, 12.0, 63, size=50, t1=19.5, col=[BR, BL])
    bubble(ctx, ["Asil kan, kuzum."], 430, 1420, (90, -150), t, 15.2, 19.5, size=52)
    L(ctx, ["Yüzerken ana kalbi", "bir anlığına duruyor."], 540, 270, t, 19.7, 64, size=54, t1=22.6)
    L(ctx, ["O yüzden yüzmek yerine", "yürüyor. Kardiyo günü ben."], 540, 270, t, 22.7, 65, size=50, t1=END, col=[BR, GR])
    L(ctx, ["3 kalp mi, mavi kan mı?", "Yoruma yaz!"], 540, 1460, t, 24.8, 66, size=50, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
