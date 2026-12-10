"""Fcience – Tycho Brahe'nin metal burnu kil videosu (Perşembe 10 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, grid, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, water_drop, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
TA = load(f'{_HERE}/tA.png')                       # 941x1672 (ChatGPT) – rasathane
TA2 = cv2.resize(load(f'{_HERE}/t2.jpg'), (TA.shape[1], TA.shape[0]), interpolation=cv2.INTER_AREA)
TB = load(f'{_HERE}/t3.jpg'); TC = load(f'{_HERE}/t4.jpg'); TD = load(f'{_HERE}/t5.jpg')   # 1449x2576
EYE = blink_mask(TA, TA2, (400, 530, 340, 560), thr=0.1)

G = dict(
    hA=gauss(TA, 447, 480, 190, 170), bA=gauss(TA, 447, 1000, 300, 400),
    fin=gauss(TB, 930, 1250, 130, 170), hB=gauss(TB, 760, 1000, 420, 380),
    ty=gauss(TC, 434, 1400, 230, 420), ku=gauss(TC, 1086, 1400, 250, 420), arm=gauss(TC, 1375, 1231, 110, 110),
    sci=gauss(TD, 579, 905, 220, 230), lp=gauss(TD, 489, 1900, 200, 150), rp=gauss(TD, 1050, 1830, 190, 150),
    hn=gauss(TD, 145, 1394, 140, 140), hr=gauss(TD, 1050, 1394, 130, 130),
)

def tap(t):  # parmak vuruşu: 0..1, ~2.6 Hz
    x = (t * 2.6) % 1
    return math.exp(-((x - 0.15) / 0.08) ** 2)

def sB(t):
    dx, dy = rot_disp(TB, 760, 1500, math.radians(1.2 * math.sin(t * 1.4)), G['hB'])
    k = tap(t)
    return add_glow(warp(TB, dx - 10 * k * G['fin'], dy + 22 * k * G['fin']), 778, 1050, 120, (1, 0.9, 0.55), 0.15 + 0.5 * k)

def sA(t):
    dx, dy = rot_disp(TA, 447, 660, math.radians(2.0 * math.sin(t * 1.3)), G['hA'])
    dy = dy - 5 * math.sin(t * 1.6) * G['bA']
    img = warp(TA, dx, dy)
    if any(b <= t < b + 0.17 for b in (5.6, 8.4)):
        img = img * (1 - EYE) + warp(TA2, dx, dy) * EYE
    img = add_glow(img, 482, 494, 45, (1, 0.9, 0.55), 0.25 + 0.2 * math.sin(t * 4))
    return add_glow(img, 899, 588, 70, (1, 0.85, 0.5), 0.2 + 0.15 * math.sin(t * 2.5 + 1))

def sC(t):
    s = math.sin(t * 6)
    ty = 14 * s * G['ty']; ku = -14 * s * G['ku']
    ax, ay = rot_disp(TC, 1300, 1300, math.radians(8 * math.sin(t * 5)), G['arm'])
    img = warp(TC, ty + ku + ax, ay - 6 * abs(s) * (G['ty'] + G['ku']))
    return add_glow(img, 724, 1340, 120, (1, 1, 0.9), 0.15 + 0.15 * abs(s) + 0.9 * clamp(1 - abs(t - 12.0) * 4))

def sD(t):
    w = math.sin(t * 2.2) * (1 - 0.6 * prog(t, 21.0, 23.0))
    dx, dy = rot_disp(TD, 579, 1150, math.radians(1.5 * math.sin(t * 1.3)), G['sci'])
    dy = dy + 14 * w * G['lp'] - 14 * w * G['rp'] - 8 * math.sin(t * 3) * (G['hn'] + G['hr'])
    img = warp(TD, dx, dy)
    return add_glow(img, 1050, 1810, 110, (1, 0.85, 0.5), 0.15 + 0.6 * prog(t, 21.0, 21.3) * (1 - 0.5 * prog(t, 22, 24)))

rng = np.random.default_rng(57)
SNOW = [(rng.uniform(0, W), rng.uniform(0, 1), rng.uniform(3, 8), rng.uniform(0, 6.3)) for _ in range(60)]
STARS = [(rng.uniform(60, 520), rng.uniform(80, 760), rng.uniform(0, 6.3)) for _ in range(14)]

def snow(ctx, t):
    for (x, ph, r, w) in SNOW:
        k = (ph + t * 0.12 * (r / 5)) % 1
        ctx.new_path(); ctx.arc(x + 20 * math.sin(t * 1.5 + w), H * (k * 1.1 - 0.05), r, 0, 6.283)
        ctx.set_source_rgba(1, 1, 1, 0.75); ctx.fill()

def sparks(ctx, M, t, t0):
    k = t - t0
    if not (0 <= k < 0.7): return
    x, y = to_screen(M, 724, 1340)
    for i in range(14):
        a = i * 2.4; d = 40 + 380 * k
        ctx.new_path(); ctx.move_to(x + d * 0.6 * math.cos(a), y + d * 0.6 * math.sin(a) + 150 * k * k)
        ctx.line_to(x + d * math.cos(a), y + d * math.sin(a) + 150 * k * k)
        ctx.set_source_rgba(1, 0.85, 0.4, 1 - k / 0.7); ctx.set_line_width(5); ctx.stroke()

def nose_bit(ctx, M, t):
    k = t - 12.0
    if not (0 <= k < 1.6): return
    x, y = to_screen(M, 470 - 220 * k, 1175 - 700 * k + 900 * k * k)
    ctx.save(); ctx.translate(x, y); ctx.rotate(k * 9); ctx.scale(1, 0.75)
    ctx.new_path(); ctx.arc(0, 0, 16, 0, 6.283); ctx.restore()
    ctx.set_source_rgb(0.93, 0.62, 0.5); ctx.fill_preserve(); ctx.set_source_rgb(0.6, 0.35, 0.28); ctx.set_line_width(2); ctx.stroke()

def stars(ctx, M, t):
    for (x, y, w) in STARS:
        a = clamp(math.sin(t * 2.2 + w * 3)) ** 2
        sx, sy = to_screen(M, x, y); glow_dot(ctx, sx, sy, 9, (1, 1, 0.85), 0.8 * a)

def clink(ctx, M, t):
    k = tap(t)
    if k < 0.3: return
    x, y = to_screen(M, 860, 960)
    for a in (-0.6, -0.1, 0.4):
        ctx.new_path(); ctx.move_to(x + 30 * math.cos(a), y + 30 * math.sin(a)); ctx.line_to(x + 70 * math.cos(a), y + 70 * math.sin(a))
        ctx.set_source_rgba(1, 0.95, 0.7, k); ctx.set_line_width(6); ctx.stroke()

CUTS = [3.5, 10.0, 18.0, END]
BR = (0.16, 0.11, 0.08); GR = (0.2, 0.5, 0.1); RD = (0.75, 0.12, 0.1); OR = (0.8, 0.5, 0.05); BL = (0.1, 0.3, 0.75)

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 3.5:
        img = sB(t); p = ease(prog(t, 0, 3.5))
        out, M = camera(img, 760, 1200 + 40 * p, 1.25 - 0.12 * p, jit)
    elif t < 10.0:
        img = sA(t); p = ease(prog(t, 3.5, 10.0))
        out, M = camera(img, 470 - 10 * p, 836 + 20 * p, 1.0 + 0.1 * p, jit)
    elif t < 18.0:
        img = sC(t); p = ease(prog(t, 10.0, 18.0))
        hit = max(0, 1 - (t - 12.0) * 3) if t >= 12.0 else 0
        out, M = camera(img, 724, 1288 - 20 * p, 1.0 + 0.12 * p + 0.05 * hit,
                        (jit[0] + 10 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 12.0 <= t < 12.1: out = out * 0.5 + 0.5
    elif t < END:
        img = sD(t); p = ease(prog(t, 18.0, END))
        out, M = camera(img, 724 + 20 * p, 1288 + 40 * p, 1.0 + 0.1 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    L = label
    if t < 3.5: clink(ctx, M, t)
    if 3.5 <= t < 10.0: stars(ctx, M, t)
    if 10.0 <= t < 18.0: snow(ctx, t); sparks(ctx, M, t, 12.0); nose_bit(ctx, M, t)
    if 18.0 <= t < END and t >= 21.2:
        x, y = to_screen(M, 1050, 1640)
        L(ctx, ["PİRİNÇ"], x, y, t, 21.3, 74, size=40, t1=END, col=[OR])
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L(ctx, ["Bu adamın burnu", "metaldi."], 540, 300, t, -0.25, 61, size=64, t1=3.4, col=[BR, OR])
    L(ctx, ["Tycho Brahe: 1500'lerin", "en ünlü gökbilimcisi."], 540, 280, t, 3.7, 62, size=52, t1=6.8, col=[BR, BL])
    L(ctx, ["Teleskop yokken yıldızları", "en hassas ölçen adam."], 540, 280, t, 6.9, 63, size=50, t1=10.0, col=[BR, BL])
    L(ctx, ["1566'da, 20 yaşındayken", "kuzeniyle düello…"], 540, 280, t, 10.2, 64, size=52, t1=13.8)
    bubble(ctx, ["Formülün yanlış!"], 770, 640, (60, 150), t, 10.8, 13.6, size=48)
    L(ctx, ["…ve burnunun bir parçası", "gitti!"], 540, 280, t, 13.9, 65, size=52, t1=18.0, col=[BR, RD])
    L(ctx, ["Rivayete göre sebep:", "bir matematik tartışması."], 540, 1560, t, 14.6, 69, size=38, t1=18.0)
    L(ctx, ["Hep altın burun", "taktığı söylendi…"], 540, 280, t, 18.2, 66, size=54, t1=21.0)
    L(ctx, ["2010'da mezarı açıldı:", "burun PİRİNÇmiş!"], 540, 280, t, 21.1, 67, size=52, t1=23.7, col=[BR, OR])
    L(ctx, ["Bugün olsa bu kavga", "yorumlarda biterdi."], 540, 280, t, 23.8, 68, size=52, t1=END, col=[BR, GR])
    L(ctx, ["Hiç matematik yüzünden", "tartıştın mı? Yoruma yaz!"], 540, 1700, t, 24.8, 70, size=46, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
