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
CUTS=(5.0,11.5,19.5)
beat=60/108; prog=[(62,66,69),(67,71,74),(64,67,71),(69,73,76)]
b=0
while b*beat<27.0:
    at=b*beat; ch=prog[(b//4)%4]; g=1.0
    if any(c-0.2<at<c+0.1 for c in CUTS): g=0.4
    if 19.5<=at: g=0.7
    if b%2==0: add(bass(nf(ch[0]-24)),at,0.16*g)
    add(box(nf(ch[b%3]+12)),at,0.06*g)
    if b%4==3: add(box(nf(ch[2]+24),0.5),at+beat/2,0.03*g)
    b+=1
# su altı: baloncuk blop'ları
for at in np.sort(rng.uniform(0,19.3,26)):
    t=tt(0.09); f=300+1500*t/0.09; add(np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*30),at,0.07)
d=0.5; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(30)/30,'same')*np.sin(np.pi*tt(d)/d)**2; add(s,0.0,0.6)
for at in (0.05,5.2,12.0,19.7,22.7,24.8):
    s=rng.normal(size=int(SR*0.06)); s=np.convolve(s,np.ones(8)/8,'same')*np.exp(-tt(0.06)*60); add(s,at,0.3)
for at in (3.1,15.2):
    t=tt(0.15); add(np.sin(2*np.pi*np.cumsum(500+900*t/0.15)/SR)*np.exp(-t*18),at,0.18)
for at in (4.9,11.4,19.4,27.1):
    d=0.4; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(40)/40,'same')*np.sin(np.pi*tt(d)/d); add(s,at,0.7)
# kalp atışları (5-11.5): lub-dub, 1.4 Hz
def thump(at,g):
    t=tt(0.18); add(np.sin(2*np.pi*np.cumsum(70*np.exp(-t*8)+40)/SR)*np.exp(-t*25),at,g)
for n in range(int(5.0*1.4)+1,int(11.4*1.4)+1):
    c=n/1.4
    thump(c+0.1/1.4,0.55); thump(c+0.3/1.4,0.35)
# mavi damla 'plip' (12.0, 14.6, 17.2 + düşüş)
for d0 in (12.0,14.6,17.2):
    t=tt(0.2); add(np.sin(2*np.pi*np.cumsum(1200*np.exp(-t*15)+500)/SR)*np.exp(-t*20),d0,0.3)
# ding (12 sn)
for f,g in ((1568,1),(2093,0.6),(3136,0.3)): add(np.sin(2*np.pi*f*tt(1.6))*np.exp(-tt(1.6)*2.5),12.0,0.13*g)
# yorgun yürüyüş: ıslak adımlar + iç çekiş
for at in np.arange(19.7,27.0,0.63):
    t=tt(0.1); add(rng.normal(size=len(t))*np.exp(-t*50)*0.5+np.sin(2*np.pi*180*t)*np.exp(-t*40),at,0.15)
t=tt(1.0); add(np.sin(2*np.pi*np.cumsum(330-150*t)/SR)*np.sin(np.pi*t)*0.5,22.7,0.12)
for f,g in ((1318,1),(1760,0.6),(2637,0.3)): add(np.sin(2*np.pi*f*tt(1.6))*np.exp(-tt(1.6)*2.5),27.2,0.08*g)
mix/=np.abs(mix).max()/0.85; mix[-int(SR*0.6):]*=np.linspace(1,0,int(SR*0.6))
w=wave.open('aud.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype(np.int16).tobytes()); w.close()
