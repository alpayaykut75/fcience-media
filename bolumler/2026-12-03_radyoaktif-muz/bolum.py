"""Fcience – Radyoaktif muz kil videosu (Perşembe 3 Aralık 2026)."""
import sys, math, random, numpy as np, cv2, cairo
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, _ROOT + "/lib"); _sys.path.insert(0, _ROOT + "/kapanis")
import endcard
from fcience import (load, gauss, rot_disp, warp, add_glow, blink_mask, jitter, camera, surf_from, label, bubble,
                     glow_dot, to_screen, finish, cut_flash, render, prog, ease, clamp, W, H, STOP)

END = 27.2
M1 = load(f'{_HERE}/m1.png')                       # 941x1672 (ChatGPT)
M2 = cv2.resize(load(f'{_HERE}/m2.jpg'), (M1.shape[1], M1.shape[0]), interpolation=cv2.INTER_AREA)
M3 = load(f'{_HERE}/m3.jpg'); M4 = load(f'{_HERE}/m4.jpg'); M5 = load(f'{_HERE}/m5.jpg')   # 1438x2576
EYE = blink_mask(M1, M2, (540, 680, 300, 510), thr=0.1)

# Geiger ibresi: orijinal ibreyi sil, sonra çiz
PIV = (770, 1097); TIP0 = (807, 1046)
u8 = (M1 * 255).astype(np.uint8); nm = np.zeros(M1.shape[:2], np.uint8)
cv2.line(nm, (776, 1088), TIP0, 255, 10)
M1C = cv2.inpaint(u8, nm, 6, cv2.INPAINT_TELEA).astype(np.float32) / 255
M2C = M2.copy(); M2C[1030:1110, 740:830] = M1C[1030:1110, 740:830]
NLEN = math.hypot(TIP0[0] - PIV[0], TIP0[1] - PIV[1]) + 4
A0 = math.atan2(TIP0[1] - PIV[1], TIP0[0] - PIV[0])

G = dict(
    b1=gauss(M1, 400, 900, 170, 420), h1=gauss(M1, 410, 560, 150, 170), ar1=gauss(M1, 640, 800, 90, 70), al1=gauss(M1, 180, 820, 90, 70),
    b3=gauss(M3, 690, 1150, 330, 700), arms3=gauss(M3, 720, 1260, 560, 160),
    w4=gauss(M4, 1200, 1250, 150, 230), ban4=gauss(M4, 660, 1150, 140, 260),
    arm5=gauss(M5, 250, 1010, 140, 130), b5=gauss(M5, 820, 1300, 400, 450),
)

def s1(t):
    dx, dy = rot_disp(M1, 400, 1250, math.radians(1.8 * math.sin(t * 2.0)), G['b1'])
    dy = dy - 5 * math.sin(t * 6) * G['ar1'] - 5 * math.sin(t * 6 + 1) * G['al1']
    img = warp(M1C, dx, dy)
    if any(b <= t < b + 0.17 for b in (2.2, 4.4)):
        img = img * (1 - EYE) + warp(M2C, dx, dy) * EYE
    return img

def needle(t):
    lvl = 0.55 + 0.3 * ease(prog(t, 0, 0.6)) + 0.1 * math.sin(t * 31) + 0.06 * math.sin(t * 53)
    return A0 + math.radians(-60 + 75 * clamp(lvl))

def s3(t):
    dx, dy = rot_disp(M3, 700, 2100, math.radians(1.2 * math.sin(t * 1.6)), G['b3'])
    dy = dy - 6 * math.sin(t * 5) * G['arms3']
    img = warp(M3, dx, dy)
    return add_glow(img, 719, 1338, 300, (0.3, 1.0, 0.4), 0.10 + 0.06 * math.sin(t * 6))

def s4(t):
    wx, wy = rot_disp(M4, 1200, 1600, math.radians(3.5 * math.sin(t * 9)), G['w4'])
    dy = wy - 6 * abs(math.sin(t * 7)) * G['ban4']
    img = warp(M4, wx, dy)
    on = (t * 4) % 1 < 0.5
    img = add_glow(img, 479, 860, 260 if on else 160, (1.0, 0.15, 0.1), 0.55 if on else 0.15)
    return img

def s5(t):
    ax, ay = rot_disp(M5, 330, 1150, math.radians(7 * math.sin(t * 5)), G['arm5'])
    dy = ay - 3 * math.sin(t * 1.5) * G['b5']
    img = warp(M5, ax, dy)
    return add_glow(img, 1200, 300, 500, (1.0, 0.9, 0.6), 0.08 + 0.02 * math.sin(t * 2))

rng = np.random.default_rng(21)
DOTS = [(rng.uniform(0, 6.3), rng.uniform(0, 1), rng.uniform(3, 7), rng.uniform(0, 6.3)) for _ in range(45)]
WAVES = [0.0, 0.33, 0.66]

def draw_needle(ctx, M, t):
    a = needle(t); s = M[0, 0]
    px, py = to_screen(M, *PIV); L = NLEN * s
    ctx.new_path(); ctx.move_to(px, py); ctx.line_to(px + L * math.cos(a), py + L * math.sin(a))
    ctx.set_source_rgba(0.1, 0.08, 0.06, 0.95); ctx.set_line_width(3.2 * s); ctx.set_line_cap(1); ctx.stroke()

def rad_waves(ctx, M, t, x, y, col):
    s = M[0, 0]; sx, sy = to_screen(M, x, y)
    for ph in WAVES:
        k = (ph + t * 0.9) % 1
        ctx.new_path(); ctx.arc(sx, sy, (40 + 260 * k) * s, 0, 6.283)
        ctx.set_source_rgba(*col, 0.45 * (1 - k)); ctx.set_line_width(6 * s); ctx.stroke()

def k40(ctx, M, t):
    s = M[0, 0]; cx, cy = to_screen(M, 719, 1338)
    for (ang, r, rr, ph) in DOTS:
        x = cx + math.cos(ang + t * 0.4) * r * 230 * s; y = cy + math.sin(ang + t * 0.4) * r * 230 * s
        glow_dot(ctx, x, y, rr * s * 1.4, (0.5, 1, 0.5), 0.35 + 0.35 * math.sin(t * 7 + ph))

CUTS = [5.0, 11.5, 19.5, END]

def frame(tr):
    t = math.floor(tr * STOP) / STOP
    jit = jitter(int(t * STOP))
    if t < 5.0:
        img = s1(t)
        z = 1.85 - 0.5 * ease(prog(t, 0, 0.6)) - 0.3 * ease(prog(t, 0.6, 5.0))
        q = ease(prog(t, 0.6, 5.0)); out, M = camera(img, 560 - 90 * q, 820 + 40 * q, z, jit)
    elif t < 11.5:
        img = s3(t); p = ease(prog(t, 5.0, 11.5))
        out, M = camera(img, 719, 1288 + 30 * p, 1.0 + 0.15 * p, jit)
    elif t < 19.5:
        img = s4(t); p = ease(prog(t, 11.5, 19.5))
        hit = max(0, 1 - (t - 12.0) * 3) if t >= 12.0 else 0
        out, M = camera(img, 760, 1350 - 60 * p, 1.05 + 0.12 * p, (jit[0] + 10 * hit * math.sin(t * 60), jit[1], jit[2]))
        if 12.0 <= t < 12.12: out = out * 0.6 + np.array([0.4, 0.05, 0.03], np.float32)
    elif t < END:
        img = s5(t); p = ease(prog(t, 19.5, END))
        out, M = camera(img, 760, 1288 - 50 * p, 1.0 + 0.12 * p, jit)
    else:
        out, M = endcard.background(t - END)
    out = finish(out, int(t * STOP))
    s = surf_from(out); ctx = cairo.Context(s)
    if t < 5.0: draw_needle(ctx, M, t); rad_waves(ctx, M, t, 785, 1080, (0.45, 1, 0.35))
    if 5.0 <= t < 11.5: k40(ctx, M, t)
    if 11.5 <= t < 19.5: rad_waves(ctx, M, t * 1.6, 479, 860, (1, 0.25, 0.15))
    if t >= END:
        endcard.overlay(ctx, t - END, M, lambda lines, t0: label(ctx, lines, 540, 1585, t, END + t0, 14, size=60,
                        col=[(0.16, 0.11, 0.08), (0.2, 0.5, 0.1)]))
    L = label; GR = (0.2, 0.5, 0.1); RD = (0.75, 0.12, 0.1); BR = (0.16, 0.11, 0.08)
    L(ctx, ["Bu muz radyoaktif.", "Şaka değil!"], 540, 300, t, -0.25, 41, size=64, t1=3.0, col=[BR, RD])
    bubble(ctx, ["Ne baktınız?"], 600, 330, (-120, 130), t, 3.1, 5.0, size=54)
    L(ctx, ["Suçlu: potasyum."], 540, 250, t, 5.2, 42, size=60, t1=11.5, col=GR)
    L(ctx, ["Doğal potasyumun minicik", "bir kısmı radyoaktif:", "potasyum-40."], 540, 1440, t, 6.6, 43, size=48, t1=11.5,
      col=[BR, BR, GR])
    L(ctx, ["Bir kamyon dolusu muz,", "limandaki radyasyon", "alarmını öttürebiliyor!"], 540, 290, t, 11.7, 44, size=50, t1=19.5,
      col=[BR, BR, RD])
    bubble(ctx, ["Nükleer mi?!"], 820, 1430, (60, -150), t, 14.2, 19.5, size=56)
    L(ctx, ["1 muz ≈ 0,1 mikrosievert."], 540, 250, t, 19.7, 45, size=50, t1=22.6)
    L(ctx, ["Göğüs tomografisi", "= 70.000 muz."], 540, 1440, t, 20.6, 46, size=52, t1=22.6, col=[BR, GR])
    L(ctx, ["Yani muzunu ye.", "Sadece limana götürme."], 540, 260, t, 22.7, 47, size=54, t1=END, col=[BR, GR])
    L(ctx, ["Günde kaç muz yiyorsun?", "Yoruma yaz!"], 540, 1440, t, 24.8, 48, size=50, t1=END)
    cut_flash(ctx, tr, CUTS)
    s.flush(); return s

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        for ts in sys.argv[2:]: frame(float(ts)).write_to_png(f'{_HERE}/st_{ts}.png')
    else:
        sys.exit(render(frame, CUTS, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]))
