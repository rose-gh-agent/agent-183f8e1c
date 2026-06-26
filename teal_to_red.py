from PIL import Image
import numpy as np

SRC = '/home/user/attachments/rs.jpeg'
DST = '/home/user/output/rs_red.png'

img = Image.open(SRC).convert('RGB')
arr = np.array(img, dtype=np.float32) / 255.0
r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]

# Vectorized RGB -> HSV
mx = arr.max(axis=-1)
mn = arr.min(axis=-1)
diff = mx - mn

hue = np.zeros_like(mx)
mask = diff > 1e-6
# (hue computed but discarded since we force red; kept for clarity/no use)
val = mx
sat = np.where(mx > 1e-6, diff / np.where(mx > 1e-6, mx, 1.0), 0.0)

# Force hue to red (0 degrees) for non-black pixels; leave near-black untouched.
bright = (r + g + b) > 0.15
new_hue = np.where(bright, 0.0, hue)

# Vectorized HSV -> RGB
h6 = (new_hue * 6.0) % 6.0
i = np.floor(h6).astype(int)
f = h6 - i
p = val * (1.0 - sat)
q = val * (1.0 - sat * f)
t = val * (1.0 - sat * (1.0 - f))

nr = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5],
               [val, q, p, p, t, val], default=val)
ng = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5],
               [t, val, val, q, p, p], default=val)
nb = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5],
               [p, p, t, val, val, q], default=val)

out = np.stack([nr, ng, nb], axis=-1)
# Preserve near-black background exactly
out = np.where(bright[..., None], out, arr)

result = (np.clip(out, 0.0, 1.0) * 255.0).round().astype(np.uint8)
Image.fromarray(result).save(DST)

chk = np.array(Image.open(DST).convert('RGB'))
m = chk.reshape(-1, 3).sum(1) > 60
print('Saved', DST, 'shape', chk.shape)
print('non-black mean RGB (should be red-dominant):', chk.reshape(-1, 3)[m].mean(0))
