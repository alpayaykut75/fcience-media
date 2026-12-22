"""Fcience – Banyoda buruşan parmaklar kil videosu (Perşembe 24 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
PA = load(f'{_HERE}/p1.jpg'); PA2 = load(f'{_HERE}/p2.jpg')      # hepsi 1512x2688 (Gemini)
PB = load(f'{_HERE}/p3.jpg'); PC = load(f'{_HERE}/p4.jpg'); PD = load(f'{_HERE}/p5.jpg')
EYE = blink_mask(PA, PA2, (960, 1180, 540, 980), thr=0.1)

G = dict(
    hA=gauss(PA, 718, 945, 230, 260), rA=gauss(PA, 1040, 1418, 150, 190), lA=gauss(PA, 624, 1455, 140, 150),
    duck=gauss(PA, 1342, 1663, 110, 110),
    lB=gauss(PB, 321, 1247, 260, 380), rB=gauss(PB, 1058, 1210, 260, 380), dB=gauss(PB, 1323, 643, 170, 160),
    valve=gauss(PC, 794, 1512, 90, 90), wk=gauss(PC, 907, 1455, 70, 130), pipe=gauss(PC, 510, 1350, 120, 600),
    hD=gauss(PD, 491, 1000, 220, 250), rhD=gauss(PD, 1266, 1777, 110, 130), lhD=gauss(PD, 624, 2060, 120, 110),
)

def sB(t):
    lx, ly = rot_disp(PB, 330, 1750, math.radians(4 * math.sin(t * 3.1)), G['lB'])
    rx, ry = rot_disp(PB, 1060, 1720, math.radians(-4 * math.sin(t * 3.1 + 0.8)), G['rB'])
    dx, dy = rot_disp(PB, 1323, 760, math.radians(6 * math.sin(t * 2.4)), G['dB'])
    return warp(PB, lx + rx + dx, ly + ry + dy)

def sA(t):
    hx, hy = rot_disp(PA, 718, 1200, math.radians(3 * math.sin(t * 1.5)), G['hA'])
    rx, ry = rot_disp(PA, 1000, 1650, math.radians(6 * math.sin(t * 2.3)), G['rA'])
    lx, ly = rot_disp(PA, 560, 1600, math.radians(3 * math.sin(t * 1.9)), G['lA'])
    ux, uy = rot_disp(PA, 1342, 1720, math.radians(8 * math.sin(t * 2.8)), G['duck'])
    img = warp(PA, hx + rx + lx + ux, hy + ry + ly + uy)
    if any(b <= t < b + 0.17 for b in (5.25, 8.6)):
        img = img * (1 - EYE) + warp(PA2, hx + rx + lx + ux, hy + ry + ly + uy) * EYE
    return img

def sC(t):
    yy, xx = grid(PC)
    vx, vy = rot_disp(PC, 794, 1512, math.radians(25 * math.sin(t * 2.0)), G['valve'])
    wx, wy = rot_disp(PC, 907, 1600, math.radians(4 * math.sin(t * 2.0)), G['wk'])
    sq = 0.22 * ease(prog(t, 11.6, 12.2))
    px = (xx - 510) * sq * G['pipe']
    img = warp(PC, vx + wx + px, vy + wy)
    img = add_glow(img, 1020, 1625, 70, (0.4, 1.0, 0.5), 0.3 + 0.2 * math.sin(t * 9))
    return add_glow(img, 510, 1350, 200, (1, 0.5, 0.4), 0.5 * clamp(1 - abs(t - 12.2) / 0.8))

def sD(t):
    hx, hy = rot_disp(PD, 491, 1250, math.radians(3 * math.sin(t * 1.8)), G['hD'])
    k = (t * 0.9) % 1
    rx, ry = rot_disp(PD, 1150, 1700, math.radians(12 * math.sin(2 * math.pi * k)), G['rhD'])
    lx, ly = rot_disp(PD, 560, 1950, math.radians(5 * math.sin(t * 2.6)), G['lhD'])
    return warp(PD, hx + rx + lx, hy + ry + ly)

rng = np.random.default_rng(31)
DRP = [(rng.choice([0, 1]), rng.uniform(-1, 1), rng.uniform(0, 1)) for _ in range(12)]
TIPS = [(321, 880), (1058, 850)]

def drops(ctx, M, t):
    for (h, dx, ph) in DRP:
        k = (ph + t * 0.8) % 1
        x0, y0 = TIPS[h]
        x, y = to_screen(M, x0 + dx * 170, y0 + 900 * k * k)
        water_drop(ctx, x, y, 10, 1 - k)

def tire(ctx, x, y, t, t0, t1):
    if not (t0 <= t < t1): return
    k = min(1, (t - t0) / 0.25); sc = k * (1 + 0.25 * math.sin(math.pi * k)); r = 60 * sc
    if r <= 1: return
    ctx.save(); ctx.translate(x, y); ctx.rotate(0.3 * math.sin(t * 4))
    ctx.set_source_rgba(0, 0, 0, 0.25); ctx.arc(4, 6, r, 0, 6.3); ctx.fill()
    ctx.set_source_rgb(1, 0.98, 0.94); ctx.arc(0, 0, r + 7, 0, 6.3); ctx.fill()
    ctx.set_source_rgb(0.12, 0.12, 0.13); ctx.arc(0, 0, r, 0, 6.3); ctx.fill()
    ctx.set_source_rgb(0.28, 0.28, 0.3); ctx.set_line_width(r * 0.12)
    for i in range(12):
        a = i * math.pi / 6; ctx.move_to(r * 0.78 * math.cos(a), r * 0.78 * math.sin(a))
        ctx.line_to(r * 0.98 * math.cos(a + 0.18), r * 0.98 * math.sin(a + 0.18)); ctx.stroke()
    ctx.set_source_rgb(0.75, 0.77, 0.8); ctx.arc(0, 0, r * 0.5, 0, 6.3); ctx.fill()
    ctx.set_source_rgb(0.5, 0.52, 0.55); ctx.arc(0, 0, r * 0.18, 0, 6.3); ctx.fill()
    for i in range(5):
        a = i * 2 * math.pi / 5; ctx.arc(r * 0.33 * math.cos(a), r * 0.33 * math.sin(a), r * 0.06, 0, 6.3); ctx.fill()
    ctx.restore()

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD_ = (0.75, 0.12, 0.1); OR = (0.8, 0.45, 0.05); BL = (0.1, 0.3, 0.75)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 730 + 26 * p, 1250 + 94 * p, 1.08 - 0.08 * p, jit)
    elif t < 10.0:
        img = sA(t); p = ease(prog(t, 3.5, 10.0))
        out, M = camera(img, 756, 1344 - 60 * p, 1.0 + 0.1 * p, jit)
    elif t < 18.0:
        img = sC(t); p = ease(prog(t, 10.0, 18.0))
        hit = max(0, 1 - (t - 12.0) * 3) if t >= 12.0 else 0
        out, M = camera(img, 756 + 30 * p, 1344 + 40 * p, 1.0 + 0.08 * p + 0.04 * hit,
                        (jit[0] + 8 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 12.0 <= t < 12.1: out = out * 0.6 + np.array([0.4, 0.2, 0.15], np.float32)
    elif t < END:
        img = sD(t); p = ease(prog(t, 18.0, END))
        out, M = camera(img, 756, 1344 + 30 * p, 1.0 + 0.1 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    L = label
    if t < 3.5: drops(ctx, M, t)
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L(ctx, ["Parmakların suda", "kendiliğinden buruşmuyor."], 540, 260, t, -0.25, 61, size=58, t1=3.4, col=[BR, RD_])
    L(ctx, ["Çoğumuz cildin su emip", "şiştiğini sanırız."], 540, 250, t, 3.7, 62, size=48, t1=6.8)
    L(ctx, ["Ama sinirleri hasarlı", "parmaklar hiç buruşmuyor!"], 540, 250, t, 6.9, 63, size=48, t1=10.0,
      col=[BR, RD_])
    L(ctx, ["Buruşmayı sinir sistemin yapıyor:", "damarlar daralıyor,", "deri içe çekiliyor."], 540, 1700, t,
      10.2, 64, size=44, t1=13.8, col=[BR, RD_, RD_])
    L(ctx, ["Yaklaşık 5 dakika suda", "kalınca başlıyor."], 540, 1720, t, 13.9, 65, size=48, t1=18.0, col=[BR, BL])
    bubble(ctx, ["Yağmur lastiklerini", "takıyoruz!"], 820, 700, (-140, 240), t, 14.6, 18.0, size=42)
    tire(ctx, 985, 560, t, 14.9, 18.0)
    L(ctx, ["Bir teori: buruşuk parmak", "ıslak eşyayı daha iyi tutar."], 540, 270, t, 18.2, 66, size=46, t1=21.8,
      col=[BR, BL])
    L(ctx, ["Yani banyoda uzun kalınca", "beynin parmaklarına", "yağmur lastiği takıyor."], 540, 290, t, 21.9, 67,
      size=46, t1=END, col=[BR, BR, GR])
    L(ctx, ["Sen de banyodan buruşuk mu çıkarsın?", "EVET / HAYIR, yoruma yaz!"], 540, 1770, t, 24.8, 68,
      size=40, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
