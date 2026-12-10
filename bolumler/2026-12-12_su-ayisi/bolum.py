"""Fcience – Su ayısı: skafandrsız uzaya çıkan hayvan kil videosu (Cumartesi 12 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
SA = load(f'{_HERE}/sA.png')                       # 941x1672 (ChatGPT) – yosun yaprağı
SA2 = cv2.resize(load(f'{_HERE}/s2.jpg'), (SA.shape[1], SA.shape[0]), interpolation=cv2.INTER_AREA)
SB = load(f'{_HERE}/s3.jpg'); SD = load(f'{_HERE}/s4.jpg'); SC = load(f'{_HERE}/s5.jpg')   # 1449x2576
EYE = blink_mask(SA, SA2, (600, 760, 380, 700), thr=0.1)

G = dict(
    hA=gauss(SA, 529, 682, 170, 150), bA=gauss(SA, 423, 847, 330, 230), drop=gauss(SA, 788, 1141, 90, 70),
    bB=gauss(SB, 560, 1200, 330, 330), armB=gauss(SB, 272, 996, 120, 140),
    tun=gauss(SC, 760, 1593, 200, 140),
    hD=gauss(SD, 543, 1158, 190, 170), armD=gauss(SD, 796, 1195, 110, 120), bD=gauss(SD, 362, 1339, 330, 300),
    astro=gauss(SD, 1050, 1000, 230, 330),
)

def sB(t):
    dx, dy = rot_disp(SB, 560, 1300, math.radians(4 * math.sin(t * 1.1)), G['bB'])
    ax, ay = rot_disp(SB, 362, 1158, math.radians(14 * math.sin(t * 6)), G['armB'])
    return warp(SB, dx + ax, dy + ay - 18 * math.sin(t * 1.4) * G['bB'])

def sA(t):
    dx, dy = rot_disp(SA, 529, 900, math.radians(2.5 * math.sin(t * 1.6)), G['hA'])
    dy = dy - 6 * abs(math.sin(t * 2.4)) * G['bA'] + 3 * math.sin(t * 3) * G['drop']
    img = warp(SA, dx, dy)
    if any(b <= t < b + 0.17 for b in (5.2, 8.6)):
        img = img * (1 - EYE) + warp(SA2, dx, dy) * EYE
    return add_glow(img, 770, 1110, 60, (1, 1, 0.9), 0.2 + 0.15 * math.sin(t * 3))

def sC(t):
    br = 1 + 0.03 * math.sin(t * 1.2)
    yy, xx = grid(SC)
    img = warp(SC, (xx - 760) * (1 - 1 / br) * G['tun'], (yy - 1593) * (1 - 1 / br) * G['tun'])
    fire = clamp(1 - abs(t - 12.3) / 0.8)
    return add_glow(img, 1195, 525, 260, (1, 0.6, 0.25), 0.15 + 0.9 * fire)

def sD(t):
    wake = ease(prog(t, 18.6, 19.4))
    dx, dy = rot_disp(SD, 543, 1400, math.radians(2.5 * math.sin(t * 2)), G['hD'])
    ax, ay = rot_disp(SD, 700, 1300, math.radians(10 * math.sin(t * 4) * wake), G['armD'])
    sx, sy = rot_disp(SD, 1086, 1500, math.radians(1.5 * math.sin(t * 1.3)), G['astro'])
    return warp(SD, dx + ax + sx, dy + ay + sy - 10 * abs(math.sin(t * 2)) * wake * G['bD'])

rng = np.random.default_rng(12)
STARS = [(rng.uniform(0, W), rng.uniform(0, H * 0.6), rng.uniform(0, 6.3)) for _ in range(24)]

def stars(ctx, t):
    for (x, y, w) in STARS:
        a = clamp(math.sin(t * 2.5 + w * 3)) ** 2
        glow_dot(ctx, x, y, 7, (1, 1, 0.9), 0.8 * a)

def zzz(ctx, M, t):
    for i in range(3):
        k = (t * 0.5 + i / 3) % 1
        x, y = to_screen(M, 900 + 120 * k, 1450 - 260 * k)
        ctx.select_font_face('Poppins', 0, 1); ctx.set_font_size(40 + 30 * k)
        ctx.move_to(x, y); ctx.set_source_rgba(1, 1, 1, 0.9 * (1 - k) * clamp(k * 5)); ctx.show_text('z')

def rocket_shake(t):
    k = clamp(1 - abs(t - 12.3) / 0.9)
    return (14 * k * math.sin(t * 70), 10 * k * math.cos(t * 55), 0.4 * k * math.sin(t * 40))

def revive_drop(ctx, M, t):
    k = t - 18.0
    if 0 <= k < 0.55:
        x, y = to_screen(M, 520, 500 + 2000 * k * k)
        r = 30
        g = cairo.RadialGradient(x - r * 0.3, y - r * 0.3, r * 0.1, x, y, r)
        g.add_color_stop_rgba(0, 0.9, 0.97, 1, 0.95); g.add_color_stop_rgba(1, 0.45, 0.7, 0.95, 0.9)
        ctx.new_path(); ctx.move_to(x, y - r * 2); ctx.curve_to(x + r * 0.2, y - r, x + r, y - r * 0.3, x + r, y + r * 0.1)
        ctx.arc(x, y + r * 0.1, r, 0, math.pi); ctx.curve_to(x - r, y - r * 0.3, x - r * 0.2, y - r, x, y - r * 2)
        ctx.set_source(g); ctx.fill_preserve(); ctx.set_source_rgba(1, 1, 1, 0.8); ctx.set_line_width(3); ctx.stroke()
    elif 0.55 <= k < 1.3:
        x, y = to_screen(M, 520, 1100)
        a = 1 - (k - 0.55) / 0.75
        for i in range(8):
            ang = -math.pi * (i + 0.5) / 8; d = 60 + 260 * (k - 0.55)
            water_drop(ctx, x + d * math.cos(ang), y + d * math.sin(ang) + 300 * (k - 0.55) ** 2, 12, a)

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD = (0.75, 0.12, 0.1); OR = (0.8, 0.45, 0.05); BL = (0.1, 0.3, 0.75)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 600 - 20 * p, 1150 + 50 * p, 1.3 - 0.15 * p, jit)
    elif t < 10.0:
        img = sA(t); p = ease(prog(t, 3.5, 10.0))
        out, M = camera(img, 470 + 30 * p, 836 + 24 * p, 1.0 + 0.12 * p, jit)
    elif t < 18.0:
        img = sC(t); p = ease(prog(t, 10.0, 18.0)); rs = rocket_shake(t)
        out, M = camera(img, 760, 1450 + 50 * p, 1.15 + 0.1 * p, (jit[0] + rs[0], jit[1] + rs[1], jit[2] + rs[2]))
        if 12.0 <= t < 12.1: out = out * 0.55 + np.array([0.15, 0.3, 0.45], np.float32)
    elif t < END:
        img = sD(t); p = ease(prog(t, 18.0, END))
        out, M = camera(img, 724 + 16 * p, 1288 + 12 * p, 1.0 + 0.08 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    L = label
    if t < 3.5: stars(ctx, t)
    if 10.0 <= t < 18.0: zzz(ctx, M, t)
    if 18.0 <= t < END: revive_drop(ctx, M, t)
    if 3.5 <= t < 10.0:
        x, y = to_screen(M, 423, 1060)
        L(ctx, ["~1 mm"], x, y, t, 4.2, 71, size=40, t1=6.8, col=[OR])
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L(ctx, ["Skafandrsız uzaya çıktı.", "Hâlâ yaşıyor."], 540, 300, t, -0.25, 61, size=60, t1=3.4, col=[BR, GR])
    L(ctx, ["Su ayısı (tardigrad):", "en büyüğü 1 milimetre kadar."], 540, 280, t, 3.7, 62, size=48, t1=6.8, col=[BR, OR])
    L(ctx, ["Yosunda, su damlalarında", "yaşıyor."], 540, 280, t, 6.9, 63, size=52, t1=10.0)
    L(ctx, ["2007: Avrupa Uzay Ajansı", "binlercesini yörüngeye", "gönderdi."], 540, 300, t, 10.2, 64, size=48, t1=13.8,
      col=[BR, BR, BL])
    L(ctx, ["Kurudular, top oldular…", "ve uzay boşluğunda", "10 gün dayandılar!"], 540, 300, t, 13.9, 65, size=48,
      t1=18.0, col=[BR, BR, RD])
    bubble(ctx, ["Biraz kurudum", "ama iyiyim."], 330, 1060, (120, 170), t, 15.0, 18.0, size=46)
    L(ctx, ["Dünyaya dönünce bir damla", "suyla dirildiler."], 540, 280, t, 18.2, 66, size=50, t1=21.4, col=[BR, BL])
    L(ctx, ["Uzay boşluğuna dayanıyor.", "Biz pazartesiye", "dayanamıyoruz."], 540, 300, t, 21.5, 67, size=50,
      t1=END, col=[BR, GR, GR])
    L(ctx, ["Su ayısı mı, hamamböceği mi?", "Kim daha dayanıklı? Yoruma yaz!"], 540, 1720, t, 24.8, 68, size=42, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
