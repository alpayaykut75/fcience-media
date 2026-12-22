import numpy as np, wave
SR=44100; D=30.0; N=int(SR*D); mix=np.zeros(N); rng=np.random.default_rng(17)
def tt(d): return np.arange(int(SR*d))/SR
def add(s,at,g=1.):
    i=int(at*SR)
    if i>=N: return
    j=min(N,i+len(s)); mix[i:j]+=s[:j-i]*g
def nf(m): return 440*2**((m-69)/12)
def box(f,d=0.9):
    t=tt(d); return (np.sin(2*np.pi*f*t)+0.4*np.sin(2*np.pi*f*3.01*t)*np.exp(-t*12))*np.exp(-t*4)
def bass(f,d=0.5): t=tt(d); return np.sin(2*np.pi*f*t)*np.exp(-t*4)
CUTS=(3.5,10.0,18.0)
beat=60/108; prog=[(62,66,69),(67,71,74),(64,67,71),(69,73,76)]
b=0
while b*beat<27.0:
    at=b*beat; ch=prog[(b//4)%4]; g=1.0
    if any(c-0.2<at<c+0.1 for c in CUTS): g=0.4
    if 18.0<=at: g=0.7
    if b%2==0: add(bass(nf(ch[0]-24)),at,0.16*g)
    add(box(nf(ch[b%3]+12)),at,0.06*g)
    if b%4==3: add(box(nf(ch[2]+24),0.5),at+beat/2,0.03*g)
    b+=1
d=0.5; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(30)/30,'same')*np.sin(np.pi*tt(d)/d)**2; add(s,0.0,0.6)
for at in (0.05,3.7,6.9,10.2,13.9,18.2,21.9,24.8):
    s=rng.normal(size=int(SR*0.06)); s=np.convolve(s,np.ones(8)/8,'same')*np.exp(-tt(0.06)*60); add(s,at,0.3)
for at in (14.6,):
    t=tt(0.15); add(np.sin(2*np.pi*np.cumsum(500+900*t/0.15)/SR)*np.exp(-t*18),at,0.18)
for at in (4.9,11.4,19.4,27.1):
    d=0.4; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(40)/40,'same')*np.sin(np.pi*tt(d)/d); add(s,at,0.7)
# donan elma: inen ıslık + 'yanlış' buzzer (1.4)
t=tt(0.8); add(np.sin(2*np.pi*np.cumsum(1400-900*t/0.8)/SR)*np.sin(np.pi*t/0.8),0.2,0.08)
t=tt(0.45); add(np.sign(np.sin(2*np.pi*140*t))*np.exp(-t*3)*0.5,1.4,0.12)
# bahçe: kuş cıvıltıları (3.5-10)
for at in np.sort(rng.uniform(3.7,9.8,9)):
    for k in range(3):
        t=tt(0.07); add(np.sin(2*np.pi*np.cumsum(3000+2500*np.sin(np.pi*t/0.07))/SR)*np.sin(np.pi*t/0.07),at+k*0.09,0.03)
# çay fincanı + elma 'tok' + ding (12)
for at in (10.5,16.2):
    t=tt(0.25); add(np.sin(2*np.pi*2900*t)*np.exp(-t*25),at,0.05)
t=tt(0.25); add(np.sin(2*np.pi*np.cumsum(180-100*t)/SR)*np.exp(-t*18),11.95,0.3)
t=tt(0.15); add(np.sin(2*np.pi*np.cumsum(170-80*t)/SR)*np.exp(-t*25),12.25,0.15)
for f,g in ((1568,1),(2093,0.6),(3136,0.3)): add(np.sin(2*np.pi*f*tt(1.6))*np.exp(-tt(1.6)*2.5),12.0,0.13*g)
# kütüphane: sayfa hışırtıları (18-27)
for at in (19.0,22.6,25.6):
    d=0.35; s=rng.normal(size=int(SR*d)); s=s-np.convolve(s,np.ones(6)/6,'same'); add(s*np.sin(np.pi*tt(d)/d),at,0.08)
for f,g in ((1318,1),(1760,0.6),(2637,0.3)): add(np.sin(2*np.pi*f*tt(1.6))*np.exp(-tt(1.6)*2.5),27.2,0.08*g)
mix/=np.abs(mix).max()/0.85; mix[-int(SR*0.6):]*=np.linspace(1,0,int(SR*0.6))
w=wave.open('aud.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype(np.int16).tobytes()); w.close()
