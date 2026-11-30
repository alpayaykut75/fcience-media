import numpy as np, wave
SR=44100; D=30.0; N=int(SR*D); mix=np.zeros(N); rng=np.random.default_rng(9)
def tt(d): return np.arange(int(SR*d))/SR
def add(s,at,g=1.):
    i=int(at*SR)
    if i>=N: return
    j=min(N,i+len(s)); mix[i:j]+=s[:j-i]*g
def nf(m): return 440*2**((m-69)/12)
def box(f,d=0.9):  # müzik kutusu
    t=tt(d); return (np.sin(2*np.pi*f*t)+0.4*np.sin(2*np.pi*f*3.01*t)*np.exp(-t*12))*np.exp(-t*4)
def bass(f,d=0.5): t=tt(d); return np.sin(2*np.pi*f*t)*np.exp(-t*4)
CUTS=(6.0,12.0,19.5)
beat=60/112; prog=[(57,60,64),(62,65,69),(64,68,71),(57,60,64)]
b=0
while b*beat<27.0:
    at=b*beat; ch=prog[(b//4)%4]; g=1.0
    if any(c-0.2<at<c+0.1 for c in CUTS): g=0.4
    if 15.0<=at<16.4: g=0.25          # ding anı için müzik geri çekilir
    if b%2==0: add(bass(nf(ch[0]-24)),at,0.16*g)
    add(box(nf(ch[b%3]+12)),at,0.06*g)
    if b%4==3: add(box(nf(ch[2]+24),0.5),at+beat/2,0.03*g)
    if at>=19.5 and b%2==1: add(box(nf(ch[1]+24),0.4),at+beat/2,0.03)
    b+=1
# kanca: hızlı zoom whoosh + pop
d=0.5; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(30)/30,'same')*np.sin(np.pi*tt(d)/d)**2; add(s,0.0,0.6)
# etiket pop'ları
for at in (0.05,3.1,3.6,6.2,12.2,15.0,19.7,20.6,22.5,24.8):
    s=rng.normal(size=int(SR*0.06)); s=np.convolve(s,np.ones(8)/8,'same')*np.exp(-tt(0.06)*60); add(s,at,0.3)
# balon blip
for at in (8.0,16.6):
    t=tt(0.15); add(np.sin(2*np.pi*np.cumsum(500+900*t/0.15)/SR)*np.exp(-t*18),at,0.18)
# kesme whoosh
for at in (5.9,11.9,19.4,27.1):
    d=0.4; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(40)/40,'same')*np.sin(np.pi*tt(d)/d); add(s,at,0.7)
# tatil: kapı kapanma + ayak sesi
for k in range(4):
    t=tt(0.08); add(rng.normal(size=len(t))*np.exp(-t*60)*0.6+np.sin(2*np.pi*120*t)*np.exp(-t*40),9.5+k*0.35,0.25)
# küf: gerilim yükselişi + büyük DING (12-15 sn)
t=tt(2.6); add(np.sin(2*np.pi*np.cumsum(180+420*(t/2.6)**2)/SR)*(t/2.6),12.4,0.09)
for f,g in ((1568,1),(2093,0.6),(3136,0.3)): add(np.sin(2*np.pi*f*tt(2.0))*np.exp(-tt(2.0)*2),15.0,0.16*g)
# büyüteç parıltısı
for at in (13.0,17.2):
    for k,f in enumerate((2637,3136,3520)): add(np.sin(2*np.pi*f*tt(0.4))*np.exp(-tt(0.4)*9),at+k*0.07,0.04)
# kutlama: alkış (19.5-24)
tc=19.6
while tc<24:
    tc+=rng.exponential(0.025)
    t=tt(0.02); add(rng.normal(size=len(t))*np.exp(-t*300),tc,rng.uniform(0.05,0.15)*(1-(tc-19.6)/5))
# son ding
for f,g in ((1318,1),(1760,0.6),(2637,0.3)): add(np.sin(2*np.pi*f*tt(1.6))*np.exp(-tt(1.6)*2.5),27.2,0.08*g)
mix/=np.abs(mix).max()/0.85; mix[-int(SR*0.6):]*=np.linspace(1,0,int(SR*0.6))
w=wave.open('aud.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype(np.int16).tobytes()); w.close()
