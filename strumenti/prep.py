# Builds the image assets for the intro from the user's photo and the first video frame.
#   palazzo.jpg         the photo as given (lights on)
#   palazzo-spento.jpg  the same photo with the building's lights off
#   piano.webp          video frame 0 with the white background turned transparent (body opaque, shadow soft)
import sys
import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageEnhance
from scipy import ndimage

photo, frame0, out = sys.argv[1:4]

# ---------- lights off ----------
im = Image.open(photo).convert('RGB')
a = np.asarray(im, np.float32) / 255
r, g, b = a[..., 0], a[..., 1], a[..., 2]
lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
H, W = lum.shape
sm = lambda x, e0, e1: np.clip((x - e0) / (e1 - e0), 0, 1) ** 2 * (3 - 2 * np.clip((x - e0) / (e1 - e0), 0, 1))
# warm artificial light: bright and clearly warmer than blue
warm = sm(r - b, 0.06, 0.32) * sm(lum, 0.22, 0.6)
# building silhouette (main block, penthouse) and everything from the street down
mask = Image.new('L', (W, H), 0)
from PIL import ImageDraw
d = ImageDraw.Draw(mask)
d.rectangle([128, 196, 816, H], fill=255)
d.rectangle([318, 98, 626, 200], fill=255)
d.rectangle([0, 1395, W, H], fill=255)
bld = np.asarray(mask.filter(ImageFilter.GaussianBlur(2)), np.float32) / 255
# unlit: highlights (windows, wall washers) squeezed down to the level of plain stone, cool and desaturated
knee = lambda x, c: np.where(x < c, x, c + (x - c) * 0.18)
L = knee(lum, 0.36)
grey = L[..., None]
cool = np.array([0.80, 0.86, 1.0], np.float32)
chroma = a / np.maximum(lum, 1e-3)[..., None]
desat = grey * (cool * 0.72 + chroma * 0.28)
inside = desat * (0.68 * (1 - 0.3 * warm))[..., None]
outside = a * (0.88 - 0.6 * warm)[..., None]
off = inside * bld[..., None] + outside * (1 - bld[..., None])
Image.fromarray((np.clip(off, 0, 1) * 255).astype(np.uint8)).save(f'{out}/palazzo-spento.jpg', quality=86, optimize=True, progressive=True)
im.save(f'{out}/palazzo.jpg', quality=88, optimize=True, progressive=True)

# ---------- floor model cut out of video frame 0 ----------
f = np.asarray(Image.open(frame0).convert('RGB'), np.float32)
mn = f.min(axis=2)
sat = f.max(axis=2) - mn
paper = (mn > 236) & (sat < 10)
# background = near-white region connected to the border; everything else is the model
lab, _ = ndimage.label(paper)
border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
bg = np.isin(lab, list(border))
body = ~bg
body = ndimage.binary_fill_holes(ndimage.binary_opening(body, iterations=1))
body = ndimage.gaussian_filter(body.astype(np.float32), 4.0) > 0.5
# shadow on the paper: colour-to-alpha against the paper white
white = np.median(f[bg], axis=0)
sh = np.clip(((white - f) / white).max(axis=2) * 1.0, 0, 1)
sh = np.where(bg, sh, 0)
soft = ndimage.gaussian_filter(body.astype(np.float32), 0.8)
alpha = soft  # body only: the soft shadow comes with the video frame itself
# un-premultiply over the paper so it recomposes exactly over the same white
al = np.clip(alpha, 1e-3, 1)[..., None]
fg = np.clip((f - (1 - al) * white) / al, 0, 255)
fg = np.where(body[..., None], f, fg)
rgba = np.dstack([fg, alpha * 255]).astype(np.uint8)
Image.fromarray(rgba, 'RGBA').save(f'{out}/piano.webp', quality=90, method=6)
ys, xs = np.nonzero(body)
print('paper', white, 'model bbox', xs.min(), ys.min(), xs.max(), ys.max(), 'size', f.shape)

# ---------- the street without the building (what is behind it) ----------
def plate(src, dark):
    a = np.asarray(Image.open(src).convert('RGB'), np.float32)
    H, W, _ = a.shape
    x0, x1, y0, y1 = 122, 822, 30, 1420
    # sky colour per row, from clean strips of sky on both sides of the building
    rows = np.arange(H)
    side = np.concatenate([a[:, 92:116], a[:, 828:852]], axis=1)
    sky = np.median(side, axis=1)
    lo, hi = 190, 830
    sky[:lo] = sky[lo]
    sky[hi:] = sky[hi]
    sky = ndimage.gaussian_filter1d(sky, 20, axis=0)
    # far tree line behind the building at street level
    t = np.clip((rows - 1190) / 150, 0, 1)[:, None]
    t = t * t * (3 - 2 * t)
    col = sky * (1 - t) + np.array(dark, np.float32) * t
    fill = np.repeat(col[:, None, :], x1 - x0, axis=1)
    rng = np.random.default_rng(3)
    fill += rng.normal(0, 1.6, fill.shape)
    full = a.copy(); full[:, x0:x1] = fill
    m = np.zeros((H, W), np.float32); m[y0:y1, x0:x1] = 1
    m = ndimage.gaussian_filter(m, 4)
    out_ = full * m[..., None] + a * (1 - m[..., None])
    return Image.fromarray(np.clip(out_, 0, 255).astype(np.uint8))

plate(f'{out}/palazzo.jpg', (30, 30, 34)).save(f'{out}/strada.jpg', quality=86, optimize=True, progressive=True)
plate(f'{out}/palazzo-spento.jpg', (20, 20, 25)).save(f'{out}/strada-spenta.jpg', quality=86, optimize=True, progressive=True)
lato = ImageOps.mirror(Image.open(f'{out}/palazzo.jpg')).resize((236, 418), Image.LANCZOS).filter(ImageFilter.GaussianBlur(6))
ImageEnhance.Brightness(lato).enhance(.55).save(f'{out}/palazzo-lato.jpg', quality=80)
