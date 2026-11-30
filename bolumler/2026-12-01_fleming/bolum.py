"""Fcience – Fleming ve penisilin kil videosu (Salı 1 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
F1 = load(f'{_HERE}/f1.png')                       # 941x1672 (ChatGPT)
F2 = cv2.resize(load(f'{_HERE}/f2.jpg'), (F1.shape[1], F1.shape[0]), interpolation=cv2.INTER_AREA)
F3 = load(f'{_HERE}/f3.jpg'); F4 = load(f'{_HERE}/f4.jpg'); F5 = load(f'{_HERE}/f5.jpg')   # 1438x2576
EYE = blink_mask(F1, F2, (350, 430, 395, 590), thr=0.09)

G = dict(
    h1=gauss(F1, 475, 400, 120, 140), b1=gauss(F1, 470, 820, 300, 420),
    h3=gauss(F3, 720, 600, 150, 170), arm3=gauss(F3, 330, 400, 150, 190), bag3=gauss(F3, 700, 1580, 110, 110),
    b3=gauss(F3, 720, 1200, 330, 600),
    lens4=gauss(F4, 900, 1080, 300, 300), h4=gauss(F4, 1080, 700, 260, 300),
    arm5=gauss(F5, 260, 330, 170, 260), h5=gauss(F5, 640, 600, 150, 170), b5=gauss(F5, 680, 1200, 330, 600),
    crowd5=gauss(F5, 1300, 1080, 170, 200),
)

def s1(t):
    dx, dy = rot_disp(F1, 480, 540, math.radians(1.4 * math.sin(t * 1.9)), G['h1'])
    dy = dy - 4 * math.sin(t * 2.4) * G['b1']
    img = warp(F1, dx, dy)
    if any(b <= t < b + 0.17 for b in (1.9, 4.7)):
        img = img * (1 - EYE) + warp(F2, dx, dy) * EYE
    img = add_glow(img, 175, 135, 110, (1.0, 0.8, 0.45), 0.13 + 0.03 * math.sin(t * 17))
    return img

def s3(t):
    ax, ay = rot_disp(F3, 470, 620, math.radians(9 * math.sin(t * 7)), G['arm3'])
    hx, hy = rot_disp(F3, 720, 760, math.radians(1.6 * math.sin(t * 2.2)), G['h3'])
    dy = hy + ay - 5 * abs(math.sin(t * 3.5)) * G['b3'] - 7 * math.sin(t * 5) * G['bag3']
    img = warp(F3, ax + hx, dy)
    return add_glow(img, 320, 140, 140, (1.0, 0.8, 0.45), 0.12 + 0.03 * math.sin(t * 17))

def s4(t):
    dx = 10 * math.sin(t * 1.3) * G['lens4']; dy = 8 * math.sin(t * 1.7) * G['lens4']
    hx, hy = rot_disp(F4, 1150, 950, math.radians(1.2 * math.sin(t * 1.5)), G['h4'])
    img = warp(F4, dx + hx, dy + hy)
    pulse = 0.5 + 0.5 * math.sin(t * 4) + 0.6 * prog(t, 15.0, 15.6)
    img = add_glow(img, 720, 1640, 120, (0.3, 1.0, 0.45), 0.18 * pulse)
    return img

def s5(t):
    ax, ay = rot_disp(F5, 420, 620, math.radians(4 * math.sin(t * 6)), G['arm5'])
    hx, hy = rot_disp(F5, 650, 760, math.radians(1.5 * math.sin(t * 2.1)), G['h5'])
    dy = ay + hy - 4 * math.sin(t * 2.4) * G['b5'] - 9 * abs(math.sin(t * 5)) * G['crowd5']
    img = warp(F5, ax + hx, dy)
    img = add_glow(img, 245, 160, 160, (1.0, 0.8, 0.45), 0.10 + 0.03 * math.sin(t * 17))
    return img

rng = np.random.default_rng(14)
CONF = [(rng.uniform(0, W), rng.uniform(-1, 0), rng.uniform(6, 13), rng.uniform(0, 6.3),
         [(0.85, 0.2, 0.2), (0.95, 0.75, 0.2), (0.25, 0.6, 0.3), (0.3, 0.45, 0.85)][i % 4]) for i in range(60)]
SPORE = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(2, 5), rng.uniform(0, 6.3)) for _ in range(40)]

def confetti(ctx, t):
    k = t - 19.6
    for (x, y0, r, ph, col) in CONF:
        y = (y0 + k * 0.35) % 1.05 * H if k > 0 else -50
        xx = x + 25 * math.sin(k * 3 + ph)
        ctx.save(); ctx.translate(xx, y); ctx.rotate(k * 4 + ph); ctx.rectangle(-r, -r * 0.45, 2 * r, r * 0.9)
        ctx.set_source_rgba(*col, 0.9); ctx.fill(); ctx.restore()

def medal_glint(ctx, M, t):
    x, y = to_screen(M, 740, 1160)
    a = clamp(1 - abs(((t - 19.5) % 1.6) - 0.3) * 4)
    if a <= 0: return
    ctx.save(); ctx.translate(x, y); ctx.rotate(t)
    for ang in (0, math.pi / 2):
        ctx.save(); ctx.rotate(ang); ctx.scale(1, 0.12); ctx.arc(0, 0, 55 * a, 0, 6.283); ctx.restore()
        ctx.set_source_rgba(1, 1, 0.85, 0.9 * a); ctx.fill()
    ctx.restore(); glow_dot(ctx, x, y, 10, (1, 0.95, 0.6), 0.8 * a)

def ring(ctx, M, t):
    """Küfün etrafındaki bakterisiz halka: 'ding' anında parlayan halka."""
    a = prog(t, 15.0, 15.4) * (1 - prog(t, 18.6, 19.0))
    if a <= 0: return
    x, y = to_screen(M, 720, 1640); s = M[0, 0]
    r = (230 + 12 * math.sin(t * 6)) * s
    ctx.new_path(); ctx.save(); ctx.translate(x, y); ctx.scale(1, 0.62); ctx.arc(0, 0, r, 0, 6.283); ctx.restore()
    ctx.set_source_rgba(1, 0.95, 0.4, 0.85 * a); ctx.set_line_width(9); ctx.set_dash([26, 16], t * 40); ctx.stroke(); ctx.set_dash([])

def spores(ctx, M, t):
    x0, y0 = to_screen(M, 720, 1640); s = M[0, 0]
    for (ox, oy, r, ph) in SPORE:
        k = (ph + t * 0.25) % 1
        x = x0 + ox * 150 * s + 30 * math.sin(t * 2 + ph * 5) * s
        y = y0 + oy * 60 * s - k * 260 * s
        glow_dot(ctx, x, y, r * s * 1.5, (0.55, 1, 0.6), 0.5 * math.sin(math.pi * k))

CUTS = [6.0, 12.0, 19.5, END]

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 6.0:
        img = s1(t)
        if t < 3.0:
            z = 1.85 - 0.45 * ease(prog(t, 0, 0.6)) + 0.08 * prog(t, 0.6, 3.0)
            out, M = camera(img, 470, 640, z, jit)
        else:
            p = ease(prog(t, 3.0, 6.0)); out, M = camera(img, 470, 836 - 10 * p, 1.0 + 0.1 * p, jit)
    elif t < 12.0:
        img = s3(t); p = ease(prog(t, 6.0, 12.0))
        out, M = camera(img, 719, 1288 - 80 * p, 1.0 + 0.12 * p, jit)
    elif t < 19.5:
        img = s4(t); p = ease(prog(t, 12.0, 15.0)); q = ease(prog(t, 15.0, 15.5))
        hit = max(0, 1 - (t - 15.0) * 3) if t >= 15.0 else 0
        out, M = camera(img, 760 + 40 * p, 1288 + 150 * p * (1 - q) + 100 * q, 1.0 + 0.15 * p + 0.25 * q,
                        (jit[0] + 10 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 15.0 <= t < 15.12: out = out * 0.65 + 0.35
    elif t < END:
        img = s5(t); p = ease(prog(t, 19.5, END))
        out, M = camera(img, 719, 1288 - 60 * p, 1.0 + 0.12 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    if 12.0 <= t < 19.5: spores(ctx, M, t); ring(ctx, M, t)
    if 19.5 <= t < END: confetti(ctx, t); medal_glint(ctx, M, t)
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L = label; GR = (0.2, 0.5, 0.1); RD = (0.75, 0.12, 0.1); BR = (0.16, 0.11, 0.08)
    # kanca: 0. karede ekranda
    L(ctx, ["Tatile çıktı...", "milyonlarca hayat kurtardı!"], 540, 1380, t, -0.25, 21, size=56, t1=3.0, col=[BR, RD])
    L(ctx, ["Londra, 1928."], 300, 250, t, 3.1, 22, size=60, t1=6.0)
    L(ctx, ["Dünyanın en dağınık", "laboratuvarı."], 540, 1440, t, 3.6, 23, size=54, t1=6.0)
    L(ctx, ["Bakteri kaplarını tezgâhta", "bırakıp 2 hafta tatile gitti."], 540, 260, t, 6.2, 24, size=48, t1=12.0)
    bubble(ctx, ["Dönünce yıkarım!"], 700, 560, (-60, 120), t, 8.0, 12.0, size=50)
    L(ctx, ["Döndüğünde bir kapta küf..."], 540, 260, t, 12.2, 25, size=52, t1=15.0)
    L(ctx, ["Etrafında bakteri", "KALMAMIŞ!"], 540, 260, t, 15.0, 26, size=60, t1=19.5, col=[BR, RD])
    bubble(ctx, ["Hmm... bu tuhaf."], 690, 520, (60, 130), t, 16.6, 19.5, size=50)
    L(ctx, ["Adını penisilin koydu."], 630, 250, t, 19.7, 27, size=54, t1=22.4)
    L(ctx, ["1945'te Nobel geldi."], 540, 1440, t, 20.6, 28, size=54, t1=22.4, col=GR)
    L(ctx, ["Ahlak dersi:", "bulaşıkları yıkamayanı", "küçümseme."], 640, 280, t, 22.5, 29, size=52, t1=END, col=[GR, BR, BR])
    L(ctx, ["Sen hiç bir şeyi kazara", "buldun mu? Yoruma yaz!"], 540, 1440, t, 24.8, 30, size=48, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
