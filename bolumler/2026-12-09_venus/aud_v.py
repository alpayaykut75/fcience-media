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
for at in (0.05,3.7,6.9,10.2,15.4,18.2,21.5,24.6):
    s=rng.normal(size=int(SR*0.06)); s=np.convolve(s,np.ones(8)/8,'same')*np.exp(-tt(0.06)*60); add(s,at,0.3)
for at in (13.0,):
    t=tt(0.15); add(np.sin(2*np.pi*np.cumsum(500+900*t/0.15)/SR)*np.exp(-t*18),at,0.18)
for at in (4.9,11.4,19.4,27.1):
    d=0.4; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(40)/40,'same')*np.sin(np.pi*tt(d)/d); add(s,at,0.7)
# yaprak hışırtıları (0-3.5)
for at in np.sort(rng.uniform(0,3.3,14)):
    d=0.12; x=rng.normal(size=int(SR*d)); x=x-np.convolve(x,np.ones(6)/6,'same'); add(x*np.sin(np.pi*tt(d)/d),at,0.12)
# gezegenler: Venüs yavaş vınn, Dünya hızlı vızz (3.5-10)
t=tt(6.3); add(np.sin(2*np.pi*np.cumsum(90+8*np.sin(t*0.9))/SR)*0.5*np.sin(np.pi*t/6.3),3.7,0.12)
add(np.sin(2*np.pi*np.cumsum(420+60*np.sin(t*6.5*2))/SR)*0.3*np.sin(np.pi*t/6.3)*(0.6+0.4*np.abs(np.sin(t*6.5))),3.7,0.06)
# saat tik-tak (10-11.9) + çalar saat (11.8-12.8)
for at in np.arange(10.1,11.9,0.5):
    t=tt(0.03); add(rng.normal(size=len(t))*np.exp(-t*200),at,0.25)
t=tt(1.0); add(np.sign(np.sin(2*np.pi*2400*t))*(np.sin(2*np.pi*14*t)>0)*np.exp(-t*1.5)*0.3,11.85,0.18)
# ding (12 sn, Güneş batıdan)
for f,g in ((1568,1),(2093,0.6),(3136,0.3)): add(np.sin(2*np.pi*f*tt(1.6))*np.exp(-tt(1.6)*2.5),12.0,0.13*g)
# sıcak: yelpaze fıs fıs + cızırtı (18-27)
for at in np.arange(18.1,27.0,0.7):
    d=0.12; x=rng.normal(size=int(SR*d)); x=np.convolve(x,np.ones(4)/4,'same'); add(x*np.sin(np.pi*tt(d)/d),at,0.08)
t=tt(1.0); add(np.sin(2*np.pi*np.cumsum(330-150*t)/SR)*np.sin(np.pi*t)*0.5,21.5,0.12)
for f,g in ((1318,1),(1760,0.6),(2637,0.3)): add(np.sin(2*np.pi*f*tt(1.6))*np.exp(-tt(1.6)*2.5),27.2,0.08*g)
mix/=np.abs(mix).max()/0.85; mix[-int(SR*0.6):]*=np.linspace(1,0,int(SR*0.6))
w=wave.open('aud.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype(np.int16).tobytes()); w.close()
