import random

from PIL import Image, ImageFilter, ImageStat


def stylize(img):
    """Random handwriting-like variations. Apply to the clean line, before noise is added."""
    w, h = img.size
    bg = int(ImageStat.Stat(img).median[0])  # the background shade of this line

    if random.random() < 0.5:  # slant, centred on the middle row
        s = random.uniform(-0.2, 0.2)
        img = img.transform((w, h), Image.Transform.AFFINE, (1, s, -s * h / 2, 0, 1, 0),
                            resample=Image.Resampling.BILINEAR, fillcolor=bg)

    if random.random() < 0.25:  # bolder strokes, blended so the letters do not merge
        img = Image.blend(img, img.filter(ImageFilter.MinFilter(3)), random.uniform(0.25, 0.6))

    if random.random() < 0.3:  # narrower letters, padded with the background shade
        scale = random.uniform(0.8, 0.95)
        narrow = img.resize((int(w * scale), h), Image.Resampling.BILINEAR)
        canvas = Image.new("L", (w, h), bg)
        canvas.paste(narrow, (0, 0))
        img = canvas
    return img