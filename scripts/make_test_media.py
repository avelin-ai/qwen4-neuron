"""Draw the test images and the test video used by the multimodal checks (no third-party media).

  shapes.png     a red circle, a blue square and a green triangle on white
  sign.png       the words "AWS Trainium" and "Qwen4" in black on a yellow board
  chart.png      a bar chart: four bars of heights 3, 7, 5, 9 labelled A-D
  ball/          a red ball moving left to right over 8 frames (2 fps), frame_000.png ...
  chart_large.png, shapes_small.png   the same at 2000 x 1500 and 256 x 256 pixels (the largest and the smallest patch
                 bucket of the vision encoder)
and next to the media directory, multimodal.jsonl: the questions (id, prompt, images / video, paths relative to it).
Run: python scripts/make_test_media.py --out prompts/media
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    (out / "ball").mkdir(parents=True, exist_ok=True)

    im = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((40, 150, 220, 330), fill=(220, 30, 30))
    d.rectangle((250, 150, 420, 320), fill=(30, 60, 220))
    d.polygon([(450, 330), (620, 330), (535, 160)], fill=(30, 170, 60))
    im.save(out / "shapes.png")

    im = Image.new("RGB", (800, 400), (250, 215, 40))
    d = ImageDraw.Draw(im)
    d.text((400, 150), "AWS Trainium", fill="black", font=font(80), anchor="mm")
    d.text((400, 270), "Qwen4", fill="black", font=font(80), anchor="mm")
    im.save(out / "sign.png")

    im = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(im)
    d.line((60, 420, 600, 420), fill="black", width=3)
    d.line((60, 420, 60, 40), fill="black", width=3)
    for i, (lab, v) in enumerate(zip("ABCD", (3, 7, 5, 9))):
        x = 110 + i * 125
        d.rectangle((x, 420 - v * 40, x + 70, 420), fill=(70, 110, 200))
        d.text((x + 35, 445), lab, fill="black", font=font(32), anchor="mm")
        d.text((x + 35, 420 - v * 40 - 22), str(v), fill="black", font=font(28), anchor="mm")
    im.save(out / "chart.png")

    im.resize((2000, 1500), Image.BICUBIC).save(out / "chart_large.png")
    Image.open(out / "shapes.png").resize((256, 256), Image.BICUBIC).save(out / "shapes_small.png")

    for k in range(8):
        im = Image.new("RGB", (512, 288), (235, 235, 235))
        d = ImageDraw.Draw(im)
        x = 40 + k * 60
        d.ellipse((x - 30, 114, x + 30, 174), fill=(220, 30, 30))
        im.save(out / "ball" / f"frame_{k:03d}.png")

    prompts = [
        {"id": "img_shapes", "images": ["shapes.png"],
         "prompt": "List the shapes in this image and the colour of each, from left to right."},
        {"id": "img_sign", "images": ["sign.png"], "prompt": "What text is written on the board?"},
        {"id": "img_chart", "images": ["chart.png"],
         "prompt": "Which bar is the tallest, and what are the values of all four bars?"},
        {"id": "img_two", "images": ["shapes.png", "sign.png"],
         "prompt": "Describe the first image in one sentence, then the second image in one sentence."},
        {"id": "vid_ball", "video": {"frames": "ball", "fps": 2},
         "prompt": "What moves in this video, and in which direction?"},
        {"id": "img_es", "images": ["shapes.png"], "prompt": "¿Cuántas figuras hay en la imagen y de qué colores son?"},
        {"id": "img_large", "images": ["chart_large.png"], "prompt": "What is the value of bar C?"},
        {"id": "img_small", "images": ["shapes_small.png"], "prompt": "How many shapes are in this image?"},
    ]
    for p in prompts:  # paths relative to the jsonl
        if "images" in p:
            p["images"] = [f"{out.name}/{x}" for x in p["images"]]
        if "video" in p:
            p["video"]["frames"] = f"{out.name}/{p['video']['frames']}"
    (out.parent / "multimodal.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in prompts))
    print("wrote", out)


if __name__ == "__main__":
    main()
