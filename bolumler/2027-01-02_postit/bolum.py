"""Fcience – Post-it: tutmayan yapıştırıcı kil videosu (Cumartesi 2 Ocak 2027)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
PA = load(f'{_HERE}/p1.jpg'); PA2 = load(f'{_HERE}/p2.jpg')
PB = load(f'{_HERE}/p3.jpg'); PC = load(f'{_HERE}/p4.jpg'); PD = load(f'{_HERE}/p5.jpg')
EYE = blink_mask(PA, PA2, (700, 860, 580, 980), thr=0.1)
G = dict(
    hA=gauss(PA, 800, 800, 200, 230), arm=gauss(PA, 440, 900, 170, 260), lamp=gauss(PA, 560, 190, 300, 80),
    hB=gauss(PB, 900, 900, 330, 380), fin=gauss(PB, 330, 1100, 120, 200), bot=gauss(PB, 900, 2000, 160, 200),
    hC=gauss(PC, 760, 900, 200, 230), book=gauss(PC, 900, 1420, 220, 160),
    wk=gauss(PD, 400, 1600, 120, 280), nt=gauss(PD, 960, 1150, 450, 400),
)

def sB(t):
    hx, hy = rot_disp(PB, 900, 1300, math.radians(2.5 * math.sin(t * 1.5)), G['hB'])
    fx, fy = rot_disp(PB, 300, 1500, math.radians(5 * math.sin(t * 3.2)), G['fin'])
    bx, by = rot_disp(PB, 900, 2100, math.radians(3 * math.sin(t * 2.0)), G['bot'])
    return warp(PB, hx + fx + bx, hy + fy + by)

def sA(t):
    hx, hy = rot_disp(PA, 800, 1000, math.radians(2.5 * math.sin(t * 1.3)), G['hA'])
    ax, ay = rot_disp(PA, 560, 1150, math.radians(5 * math.sin(t * 1.9)), G['arm'])
    img = warp(PA, hx + ax, hy + ay)
    if any(b <= t < b + 0.17 for b in (5.25, 8.6)):
        img = img * (1 - EYE) + warp(PA2, hx + ax, hy + ay) * EYE
    return add_glow(img, 560, 190, 200, (0.9, 0.95, 1.0), 0.12 + 0.04 * math.sin(t * 13))

def sC(t):
    hx, hy = rot_disp(PC, 760, 1150, math.radians(2.5 * math.sin(t * 1.6)), G['hC'])
    bx, by = rot_disp(PC, 900, 1420, math.radians(4 * math.sin(t * 2.1)), G['book'])
    img = warp(PC, hx + bx, hy + by)
    return add_glow(img, 1000, 1360, 140, (1, 0.95, 0.3), 0.6 * clamp(1 - abs(t - 12.15) / 0.6))

def sD(t):
    wx, wy = rot_disp(PD, 400, 1950, math.radians(3 * math.sin(t * 2.3)), G['wk'])
    nx, ny = rot_disp(PD, 960, 1500, math.radians(0.8 * math.sin(t * 1.5)), G['nt'])
    return warp(PD, wx + nx, wy + ny)

def note(ctx, x, y, s, ang, col=(1.0, 0.88, 0.3)):
    ctx.save(); ctx.translate(x, y); ctx.rotate(ang); ctx.scale(s, s)
    ctx.rectangle(-48, -48, 96, 96); ctx.set_source_rgba(0.12, 0.09, 0.07, 1); ctx.set_line_width(7); ctx.stroke_preserve()
    ctx.set_source_rgb(*col); ctx.fill(); ctx.rectangle(-45, -45, 90, 22); ctx.set_source_rgba(1, 0.75, 0.15, 0.6); ctx.fill()
    ctx.restore()

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD_ = (0.75, 0.12, 0.1); OR = (0.8, 0.45, 0.05); BL = (0.1, 0.3, 0.75)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 756, 1250 + 60 * p, 1.1 - 0.06 * p, jit)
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
    L(ctx, ["Bu yapıştırıcı tutmadığı", "için ünlü oldu."], 540, 1700, t, -0.25, 61, size=58, t1=3.4, col=[BR, RD_])
    L(ctx, ["1968'de kimyager Spencer Silver", "uçaklar için süper güçlü", "bir yapıştırıcı arıyordu."], 540, 1700, t, 3.7, 62,
      size=42, t1=6.8, col=[BR, BL, BL])
    L(ctx, ["Ama bulduğu yapıştırıcı zar zor", "yapışıyor, hemen kalkıyordu."], 540, 1720, t, 6.9, 63,
      size=42, t1=10.0, col=[BR, OR])
    L(ctx, ["Yıllarca kimse bununla", "ne yapacağını bilemedi."], 540, 1720, t, 10.2, 64, size=48, t1=13.8)
    L(ctx, ["İş arkadaşı Art Fry ise koroda", "ilahi kitabındaki ayraçları", "durmadan düşürüyordu!"], 540, 1700, t, 13.9, 65, size=44, t1=18.0,
      col=[BR, BR, RD_])
    bubble(ctx, ["Şu yapıştırıcı", "vardı ya..."], 330, 330, (60, 210), t, 14.6, 18.0, size=42)
    L(ctx, ["1980'de Post-it olarak", "satışa çıktı."], 540, 1720, t, 18.2, 66, size=50, t1=21.8, col=[BR, GR])
    L(ctx, ["Başarısız icadını hemen çöpe atma.", "Belki de doğru işi bekliyordur!"], 540, 250, t, 21.9, 67,
      size=44, t1=END, col=[BR, GR])
    L(ctx, ["Masanda yapışkan not var mı?", "EVET / HAYIR, yoruma yaz!"], 540, 1770, t, 24.8, 68, size=40, t1=END)
    if 12.0 <= t < 18.0:
        k = clamp((t - 12.0) / 0.25); sx, sy = to_screen(M, 1010, 1330)
        note(ctx, sx, sy - 120 * (1 - k), 0.8 * (1 + 0.3 * math.sin(math.pi * k)), math.radians(-8))
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
