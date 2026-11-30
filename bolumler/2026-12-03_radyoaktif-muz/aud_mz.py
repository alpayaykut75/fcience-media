import numpy as np, wave
SR=44100; D=30.0; N=int(SR*D); mix=np.zeros(N); rng=np.random.default_rng(12)
def tt(d): return np.arange(int(SR*d))/SR
def add(s,at,g=1.):
    i=int(at*SR)
    if i>=N: return
    j=min(N,i+len(s)); mix[i:j]+=s[:j-i]*g
def nf(m): return 440*2**((m-69)/12)
def marimba(f,d=0.8):
    t=tt(d); return (np.sin(2*np.pi*f*t)+0.35*np.sin(2*np.pi*f*4*t)*np.exp(-t*20))*np.exp(-t*5)
def bass(f,d=0.5): t=tt(d); return np.sin(2*np.pi*f*t)*np.exp(-t*4)
CUTS=(5.0,11.5,19.5)
beat=60/120; prog=[(65,69,72),(62,65,69),(67,71,74),(60,64,67)]
b=0
while b*beat<27.0:
    at=b*beat; ch=prog[(b//4)%4]; g=1.0
    if any(c-0.2<at<c+0.1 for c in CUTS): g=0.4
    if 12.0<=at<14.0: g=0.3
    if b%2==0: add(bass(nf(ch[0]-24)),at,0.17*g)
    add(marimba(nf(ch[b%3]+12)),at,0.065*g)
    if b%4==3: add(marimba(nf(ch[2]+24),0.5),at+beat/2,0.035*g)
    if at>=19.5 and b%2==1: add(marimba(nf(ch[1]+24),0.4),at+beat/2,0.03)
    b+=1
def click(at,g):
    t=tt(0.012); add(rng.normal(size=len(t))*np.exp(-t*900),at,g)
# Geiger tıkırtısı (0-11.5 sn; kancada yoğun)
tc=0.0
while tc<11.4:
    tc+=rng.exponential(0.03 if tc<1.5 else (0.08 if tc<5 else 0.15)); click(tc,rng.uniform(0.3,0.6) if tc<5 else rng.uniform(0.15,0.3))
# hızlı zoom whoosh
d=0.5; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(30)/30,'same')*np.sin(np.pi*tt(d)/d)**2; add(s,0.0,0.6)
# etiket pop'ları
for at in (0.05,5.2,6.6,11.7,19.7,20.6,22.7,24.8):
    s=rng.normal(size=int(SR*0.06)); s=np.convolve(s,np.ones(8)/8,'same')*np.exp(-tt(0.06)*60); add(s,at,0.3)
for at in (3.1,14.2):
    t=tt(0.15); add(np.sin(2*np.pi*np.cumsum(500+900*t/0.15)/SR)*np.exp(-t*18),at,0.18)
for at in (4.9,11.4,19.4,27.1):
    d=0.4; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(40)/40,'same')*np.sin(np.pi*tt(d)/d); add(s,at,0.7)
# potasyum parıltısı
for at in np.arange(5.3,11.3,0.9):
    for k,f in enumerate((2637,3136)): add(np.sin(2*np.pi*f*tt(0.3))*np.exp(-tt(0.3)*10),at+k*0.06,0.03)
# liman alarmı (12 sn'den itibaren, iki tonlu siren)
t=tt(4.0); f=np.where((t*4)%1<0.5,880,660); add(np.sign(np.sin(2*np.pi*np.cumsum(f)/SR))*0.5*np.exp(-np.maximum(t-2.5,0)*1.5),12.0,0.09)
# kamyon motoru
t=tt(7.5); add((np.sin(2*np.pi*55*t)+0.5*np.sin(2*np.pi*110*t))*(0.6+0.4*np.sin(2*np.pi*8*t)),11.6,0.04)
# plaj: dalga
for at in (19.6,23.4):
    d=3.5; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(200)/200,'same')*np.sin(np.pi*tt(d)/d)**2; add(s,at,0.9)
for f,g in ((1318,1),(1760,0.6),(2637,0.3)): add(np.sin(2*np.pi*f*tt(1.6))*np.exp(-tt(1.6)*2.5),27.2,0.08*g)
mix/=np.abs(mix).max()/0.85; mix[-int(SR*0.6):]*=np.linspace(1,0,int(SR*0.6))
w=wave.open('aud.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype(np.int16).tobytes()); w.close()
