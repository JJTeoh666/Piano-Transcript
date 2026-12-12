"""Draw the app icon (teal tile with piano keys) as a multi-size .ico: python make_icon.py out.ico"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 512


def tile() -> Image.Image:
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    # vertical teal gradient inside a rounded square
    gradient = Image.new("RGBA", (SIZE, SIZE))
    top, bottom = (31, 145, 130), (12, 78, 69)
    for y in range(SIZE):
        f = y / (SIZE - 1)
        gradient.paste(tuple(round(a + (b - a) * f) for a, b in zip(top, bottom)) + (255,), (0, y, SIZE, y + 1))
    mask = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(mask).rounded_rectangle((16, 16, SIZE - 16, SIZE - 16), radius=112, fill=255)
    image.paste(gradient, (0, 0), mask)

    draw = ImageDraw.Draw(image)
    left, right, key_top, key_bottom = 104, SIZE - 104, 150, SIZE - 130
    width = (right - left) / 3
    for index in range(3):  # three white keys
        x0 = left + index * width
        draw.rounded_rectangle((x0 + 7, key_top, x0 + width - 7, key_bottom), radius=22, fill=(250, 252, 252, 255))
    for boundary in (1, 2):  # two black keys between them
        x = left + boundary * width
        draw.rounded_rectangle((x - 30, key_top - 2, x + 30, key_top + (key_bottom - key_top) * 0.58), radius=14,
                               fill=(17, 32, 38, 255))
    # coral playhead
    draw.rounded_rectangle((SIZE * 0.70, 112, SIZE * 0.70 + 16, SIZE - 96), radius=8, fill=(240, 90, 60, 255))
    return image


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "icon.ico")
    tile().save(out, sizes=[(16, 16), (20, 20), (24, 24), (32, 32), (40, 40), (48, 48), (64, 64), (128, 128), (256, 256)])
    tile().resize((256, 256), Image.LANCZOS).save(out.with_suffix(".png"))
    print(out)


if __name__ == "__main__":
    main()
