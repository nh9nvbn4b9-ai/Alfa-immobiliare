# Renders the home intro as ONE continuous video: the photo lights up, the camera closes in on a floor,
#   python3 strumenti/render.py sorgenti assets/home-orizzontale.mp4 1920 1080 <registrazione del tour .mov>
# the photo opens at that floor into light, the floor seen from above settles exactly on the tour's
# first frame, and the tour continues in the same file.
#   python3 render.py <assets dir> <out.mp4> <W> <H> [--stills t1,t2,...]
import sys, subprocess
import numpy as np
from PIL import Image, ImageFilter

A, OUT, W, H = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
STILLS = [float(x) for x in sys.argv[6].split(',')] if len(sys.argv) > 6 and sys.argv[5] == '--stills' else None
FPS = 60
RATE = 1.25                      # tour playback speed
UP = 2                           # photo is pre-upscaled for cleaner close-ups
PW, PH = 941, 1672
BX0, BX1, BCX = 128, 816, 472    # facade
FY0, FY1 = 668, 781              # the floor that opens
FY = (FY0 + FY1) / 2
VW, VH = 1170, 1180              # tour frame
MCX, MCY, MW, MH = 581, 647, 1096, 1063   # floor model inside the tour's first frame
PAPER = np.array([251, 251, 251], np.float32) / 255
NIGHT = np.array([27, 22, 34], np.float32) / 255
WARM = np.array([255, 246, 233], np.float32) / 255
land = W >= H

T_SWEEP, T_GLOW, T_CAM, T_OPEN, T_MODEL = (.3, 2.2), (1.7, 2.8), (.6, 4.3), (3.6, 5.9), (3.8, 6.0)
T_END = 6.0
VID_SECONDS = 9.95 / RATE

clamp = lambda v, a=0., b=1.: np.minimum(b, np.maximum(a, v))
span = lambda t, ab: float(clamp((t - ab[0]) / (ab[1] - ab[0])))
smooth = lambda x: x * x * (3 - 2 * x)
smoother = lambda x: x * x * x * (x * (x * 6 - 15) + 10)
inout = lambda x: 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2
lerp = lambda a, b, t: a + (b - a) * t

def load(name, up=UP):
    im = Image.open(f'{A}/{name}').convert('RGB')
    if up != 1:
        im = im.resize((im.width * up, im.height * up), Image.LANCZOS).filter(ImageFilter.UnsharpMask(1.2, 40, 2))
    return np.asarray(im, np.float32) / 255

ON, OFF = load('palazzo.jpg'), load('palazzo-spento.jpg')
SH, SW_ = ON.shape[:2]
ys = (np.arange(SH) + .5) / UP
xs = (np.arange(SW_) + .5) / UP
# warm glow around the chosen floor and a mask of the floor itself
gx = ((xs - BCX) / 380) ** 2
gy = ((ys - FY) / 75) ** 2
GLOW = np.exp(-(gy[:, None] + gx[None, :]) * 1.6)[..., None] * np.array([1.0, .78, .52], np.float32)
FLOOR = np.exp(-(((ys - FY) / 70) ** 2)[:, None] * 2 - (((xs - BCX) / 360) ** 4)[None, :])[..., None]
# beyond the photo's sides: its own edge colours carried outwards (sky, trees, street), softened
from scipy.ndimage import gaussian_filter1d
def edges(img):
    l = gaussian_filter1d(img[:, :14 * UP].mean(axis=1), 60 * UP, axis=0)
    r = gaussian_filter1d(img[:, -14 * UP:].mean(axis=1), 60 * UP, axis=0)
    return l, r
EDGE_ON, EDGE_OFF = edges(ON), edges(OFF)
MODEL = Image.open(f'{A}/piano.webp').convert('RGBA')

# ---------- camera ----------
def wide():
    s = H / 1560 if land else max(H / 1560, W / 900)
    tx, ty = W / 2 - BCX * s, H / 2 - 860 * s
    if PW * s >= W: tx = min(0, max(W - PW * s, tx))
    ty = min(0, max(H - PH * s, ty))
    return s, tx, ty
def focus():
    s = W * 1.02 / PW if land else W * 1.15 / (BX1 - BX0)
    return s, W / 2 - BCX * s, H / 2 - FY * s
def mix(Aa, Bb, u):
    k = Bb[0] / Aa[0]
    qx = (Bb[1] - k * Aa[1]) / (1 - k); qy = (Bb[2] - k * Aa[2]) / (1 - k); m = k ** u
    return Aa[0] * m, qx + m * (Aa[1] - qx), qy + m * (Aa[2] - qy)
def camera(t):
    s, tx, ty = mix(wide(), focus(), smoother(span(t, T_CAM)))
    p = 1 + .07 * inout(span(t, (T_OPEN[0], T_END)))
    return s * p, W / 2 - (W / 2 - tx) * p, H / 2 - (H / 2 - ty) * p

FIT = min(W / VW, H / VH)
PLATE = (FIT, W / 2 - VW * FIT / 2, H / 2 - VH * FIT / 2)

def sample(img, yy, xx):
    """bilinear sample of img at row coords yy (H,) and column coords xx (W,), separable"""
    h, w = img.shape[:2]
    y0 = np.clip(np.floor(yy).astype(int), 0, h - 2); fy = np.clip(yy - y0, 0, 1)[:, None, None]
    x0 = np.clip(np.floor(xx).astype(int), 0, w - 2); fx = np.clip(xx - x0, 0, 1)[None, :, None]
    r = img[y0] * (1 - fy) + img[y0 + 1] * fy
    return r[:, x0] * (1 - fx) + r[:, x0 + 1] * fx

def intro(t):
    s, tx, ty = camera(t)
    # lights: street to roof, then the chosen floor glows
    sw = lerp(-12, 112, inout(span(t, T_SWEEP)))
    m = clamp((sw - (1 - ys / PH) * 100 + 9) / 18)
    m = (m * m * (3 - 2 * m))[:, None, None]
    g = smooth(span(t, T_GLOW))
    src = OFF * (1 - m) + ON * m
    src = src * (1 - .16 * g * (1 - FLOOR))
    src = 1 - (1 - src) * (1 - .5 * g * GLOW)

    # the photo opens at the floor: rows near the floor stretch apart, the rest slides away, no cuts
    op = span(t, T_OPEN)
    Aopen = (smooth(op) ** 1.6) * H * 3.2
    yf = ty + FY * s                         # floor centre on screen
    wv = (FY1 - FY0) * s * .5
    Y = np.arange(H) + .5
    o = Y - yf
    if Aopen > .5:
        ut = np.linspace(-H * 6, H * 6, 24001)
        ot = ut + Aopen / 2 * np.tanh(ut / wv)
        u = np.interp(o, ot, ut)
        dodu = 1 + Aopen / (2 * wv) / np.cosh(np.clip(u / wv, -30, 30)) ** 2
    else:
        u, dodu = o, np.ones_like(o)
    Ysrc = yf + u
    yy = (Ysrc - ty) / s                    # photo rows (photo px)
    xx = ((np.arange(W) + .5) - tx) / s
    img = sample(src, yy * UP - .5, xx * UP - .5)
    # photo alpha: soft at the photo's sides, nothing beyond its top and bottom
    ax = clamp(np.minimum(xx, PW - xx) / 70)
    ax = ax * ax * (3 - 2 * ax)
    ay = clamp(np.minimum(yy, PH - yy) / 6)
    alpha = (ay[:, None] * ax[None, :])[..., None]
    if alpha.min() < 1:
        img = img * alpha + NIGHT * (1 - alpha)
    # light: where the floor is stretched open it turns into light, then the light fills everything
    col = WARM * (1 - smooth(span(t, (4.6, 5.7)))) + PAPER * smooth(span(t, (4.6, 5.7)))
    L = clamp((1 - 1 / dodu - .12) / .4)
    L = smooth(L)
    L = np.maximum(L, smooth(span(t, (4.7, 5.6))))[:, None, None]
    img = img * (1 - L) + col * L

    # the floor, seen from above: it unfolds out of the opening onto the tour's first frame
    mu = smoother(span(t, T_MODEL))
    if mu > 0:
        k0 = (BX1 - BX0) * s / MW
        f0 = (FY1 - FY0) * s / (MH * k0)
        kp, pl, pt = PLATE
        k = k0 * (kp / k0) ** mu
        th = np.arccos(min(.999, f0)) * (1 - smooth(mu) ** .8)
        cx = lerp(tx + BCX * s, pl + MCX * kp, mu)
        cy = lerp(yf, pt + MCY * kp, mu)
        a = smooth(span(t, (4.15, 4.6)))
        return img, (k, th, cx, cy, a)
    return img, None

def to_pil(img):
    return Image.fromarray((np.clip(img, 0, 1) * 255 + .5).astype(np.uint8))

def coeffs(dst, src):
    """PIL perspective coefficients mapping output points dst to input points src"""
    M = []
    for (x, y), (u, v) in zip(dst, src):
        M.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); M.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    return np.linalg.solve(np.array(M, float), np.array([c for p in src for c in p], float))

FOCAL = max(W, H) * 1.7
def put_model(im, spec):
    k, th, cx, cy, a = spec
    src = [(0, 0), (VW, 0), (VW, VH), (0, VH)]
    dst = []
    for x, y in src:
        X, Yy = k * (x - MCX), k * (y - MCY)
        Z = -Yy * np.sin(th)                 # far side of the floor goes away from the camera
        q = FOCAL / (FOCAL + Z)
        dst.append((cx + X * q, cy + Yy * np.cos(th) * q))
    rgba = MODEL.transform((W, H), Image.PERSPECTIVE, tuple(coeffs(dst, src)), Image.BICUBIC, fillcolor=(0, 0, 0, 0))
    if a < 1:
        al = np.asarray(rgba.getchannel('A'), np.float32) * a
        rgba.putalpha(Image.fromarray(al.astype(np.uint8)))
    base = im.convert('RGBA'); base.alpha_composite(rgba)
    return base.convert('RGB')

def tour_frame(fr, vt):
    kp, pl, pt = PLATE
    cover = max(W / (VW * kp), H / (VH * kp), 1)
    e = inout(float(clamp((vt - .15) / 2.3)))
    z = lerp(1, cover * 1.003, e)
    k = kp * z
    cx, cy = pl + VW * kp / 2, pt + VH * kp / 2
    ox, oy = cx - VW * k / 2, cy - VH * k / 2
    return fr.transform((W, H), Image.AFFINE, (1 / k, 0, -ox / k, 0, 1 / k, -oy / k), Image.BICUBIC, fillcolor=tuple(int(v * 255) for v in PAPER))

def intro_frame(t):
    img, spec = intro(t)
    im = to_pil(img)
    return put_model(im, spec) if spec else im

if STILLS is not None:
    rd = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', f'{A}/tour.mp4', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    first = Image.frombytes('RGB', (VW, VH), rd.stdout.read(VW * VH * 3)); rd.kill()
    for t in STILLS:
        im = intro_frame(t) if t < T_END else tour_frame(first, 0)
        im.save(f'{OUT}_{t}.jpg', quality=85)
    sys.exit()

enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                        '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-profile:v', 'high', '-level', '4.2', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', OUT], stdin=subprocess.PIPE)
n_intro = int(round(T_END * FPS))
last = None
for i in range(n_intro):
    last = intro_frame(i / FPS)
    enc.stdin.write(last.tobytes())
    if i == 0: last.save(OUT.rsplit('.', 1)[0] + '-poster.jpg', quality=82)
    if i % 60 == 0: print('intro', i, flush=True)

MOV = sys.argv[5]
pts = [float(x) for x in subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'frame=pts_time', '-of', 'csv=p=0', MOV],
                                         capture_output=True, text=True).stdout.replace(',', ' ').split()]
rd = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', MOV, '-vf', 'crop=1170:1180:4:4', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
def nxt():
    buf = rd.stdout.read(VW * VH * 3)
    return np.frombuffer(buf, np.uint8).reshape(VH, VW, 3).astype(np.float32) if len(buf) == VW * VH * 3 else None
END = 9.95
i, fa, fb = 0, nxt(), nxt()
n_vid = int(END / RATE * FPS)
for j in range(n_vid + 1):
    vt = min(END - 1e-3, j / FPS * RATE)
    while i + 1 < len(pts) - 1 and pts[i + 1] <= vt and fb is not None:
        i += 1; fa = fb; fb = nxt()
    w = 0 if fb is None else clamp((vt - pts[i]) / max(1e-3, pts[i + 1] - pts[i]))
    cur = Image.fromarray((fa * (1 - w) + (fb if fb is not None else fa) * w + .5).astype(np.uint8))
    im = tour_frame(cur, vt)
    if j < 15:
        im = Image.blend(last, im, smooth(j / 15))
    enc.stdin.write(im.tobytes())
    if j % 60 == 0: print('tour', j, flush=True)
rd.kill()
enc.stdin.close(); enc.wait()
print('done', OUT)
