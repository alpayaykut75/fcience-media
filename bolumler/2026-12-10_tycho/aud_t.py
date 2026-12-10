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
for at in (0.05,3.7,6.9,10.2,13.9,14.6,18.2,21.1,23.8,24.8):
    s=rng.normal(size=int(SR*0.06)); s=np.convolve(s,np.ones(8)/8,'same')*np.exp(-tt(0.06)*60); add(s,at,0.3)
for at in (10.8,):
    t=tt(0.15); add(np.sin(2*np.pi*np.cumsum(500+900*t/0.15)/SR)*np.exp(-t*18),at,0.18)
for at in (4.9,11.4,19.4,27.1):
    d=0.4; s=rng.normal(size=int(SR*d)); s=np.convolve(s,np.ones(40)/40,'same')*np.sin(np.pi*tt(d)/d); add(s,at,0.7)
# metal tık tık (0-3.5): parmak burna
for n in range(int(3.4*2.6)+1):
    at=(n+0.15)/2.6
    if at>3.4: break
    t=tt(0.25); add((np.sin(2*np.pi*2900*t)+0.6*np.sin(2*np.pi*4370*t)+0.3*np.sin(2*np.pi*6100*t))*np.exp(-t*22),at,0.12)
# rasathane: yumuşak yıldız çıngırakları (3.5-10)
for at in np.arange(4.0,9.8,0.9):
    f=nf(int(rng.choice([86,88,91,93]))); t=tt(0.8); add(np.sin(2*np.pi*f*t)*np.exp(-t*5),at,0.04)
# düello: kılıç şakırtıları (10-18), 12 sn büyük çarpışma
def clang(at,g):
    t=tt(0.6); add((np.sin(2*np.pi*1850*t)+0.7*np.sin(2*np.pi*2730*t)+0.5*np.sin(2*np.pi*4120*t))*np.exp(-t*7)+rng.normal(size=len(t))*np.exp(-t*60)*0.6,at,g)
for at in (10.5,11.0,11.5,13.0,14.1,15.2,16.3,17.2): clang(at,0.08)
clang(12.0,0.3)
t=tt(0.5); add(np.sin(2*np.pi*np.cumsum(900-600*t)/SR)*np.exp(-t*5)*0.5,12.05,0.12)
# pirinç ortaya çıkıyor: ding (21.1)
for f,g in ((1568,1),(2093,0.6),(3136,0.3)): add(np.sin(2*np.pi*f*tt(1.6))*np.exp(-tt(1.6)*2.5),21.1,0.13*g)
# terazi gıcırtısı
for at in (18.6,20.0,22.5):
    t=tt(0.35); add(np.sin(2*np.pi*np.cumsum(600+200*np.sin(t*30))/SR)*np.sin(np.pi*t/0.35),at,0.03)
for f,g in ((1318,1),(1760,0.6),(2637,0.3)): add(np.sin(2*np.pi*f*tt(1.6))*np.exp(-tt(1.6)*2.5),27.2,0.08*g)
mix/=np.abs(mix).max()/0.85; mix[-int(SR*0.6):]*=np.linspace(1,0,int(SR*0.6))
w=wave.open('aud.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype(np.int16).tobytes()); w.close()
