"""生成 X 用的对比图：NLL 降了，准确率没动。"""
from PIL import Image, ImageDraw, ImageFont
import os

W, H = 1600, 900
BG = (13, 17, 23)
FG = (230, 237, 243)
DIM = (139, 148, 158)
ACCENT = (88, 166, 255)
WARN = (248, 81, 73)
GOOD = (63, 185, 80)
GRID = (48, 54, 61)

F = r"C:\Windows\Fonts"
def font(name, size):
    for f in (name, "segoeuib.ttf", "arialbd.ttf", "arial.ttf"):
        p = os.path.join(F, f)
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()

f_title = font("segoeuib.ttf", 46)
f_sub = font("segoeui.ttf", 26)
f_h = font("segoeuib.ttf", 30)
f_lbl = font("segoeui.ttf", 24)
f_big = font("segoeuib.ttf", 64)
f_small = font("segoeui.ttf", 21)
f_mono = font("consola.ttf", 22)

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)

d.text((60, 48), "Looping Qwen4-35B-A3B on a frozen base:", font=f_title, fill=FG)
d.text((60, 108), "perplexity drops, capability does not move", font=f_title, fill=ACCENT)
d.text((60, 178), "56.8B MoE · 4-bit · 28 GB VRAM (RTX 4070 + V100) · 15 paired GSM8K problems",
       font=f_sub, fill=DIM)

# ---------- 左：NLL 降幅 ----------
LX, LY, LW, LH = 60, 270, 700, 380
d.rectangle([LX, LY, LX + LW, LY + LH], outline=GRID, width=2)
d.text((LX + 24, LY + 18), "Held-out NLL improvement", font=f_h, fill=FG)

bars = [("Code", 7.6, ACCENT), ("Math", 24.2, ACCENT), ("Prose", 9.3, ACCENT)]
base_y = LY + LH - 70
max_h = 210
for i, (name, val, col) in enumerate(bars):
    bx = LX + 90 + i * 200
    h = int(max_h * val / 25)
    d.rectangle([bx, base_y - h, bx + 110, base_y], fill=col)
    d.text((bx + 10, base_y - h - 34), f"+{val:.1f}%", font=f_lbl, fill=FG)
    d.text((bx + 26, base_y + 14), name, font=f_lbl, fill=DIM)
d.line([LX + 40, base_y, LX + LW - 40, base_y], fill=GRID, width=2)

# ---------- 右：准确率 ----------
RX, RY, RW, RH = 840, 270, 700, 380
d.rectangle([RX, RY, RX + RW, RY + RH], outline=GRID, width=2)
d.text((RX + 24, RY + 18), "GSM8K accuracy (paired, n=15)", font=f_h, fill=FG)

base2 = RY + RH - 70
for i, (name, val, col) in enumerate([("T=1 (single pass)", 80.0, DIM),
                                     ("T=2 (looped)", 80.0, WARN)]):
    bx = RX + 130 + i * 240
    h = int(max_h * val / 100)
    d.rectangle([bx, base2 - h, bx + 140, base2], fill=col)
    d.text((bx + 22, base2 - h - 38), f"{val:.1f}%", font=f_lbl, fill=FG)
    d.text((bx - 14, base2 + 14), name, font=f_lbl, fill=DIM)
d.line([RX + 40, base2, RX + RW - 40, base2], fill=GRID, width=2)
d.text((RX + RW - 190, RY + 24), "1 fixed", font=f_small, fill=GOOD)
d.text((RX + RW - 190, RY + 54), "1 broken", font=f_small, fill=WARN)

# ---------- 底部结论 ----------
d.line([60, 700, W - 60, 700], fill=GRID, width=2)
x = 60
for txt, col in (("−10~24% perplexity ", DIM), ("→ ", FG), ("±0% accuracy", WARN)):
    d.text((x, 726), txt, font=f_big, fill=col)
    x += int(d.textlength(txt, font=f_big))

d.text((60, 812),
       "The frozen layers are a fixed map f, so looping just evaluates f(f(x)). "
       "The adapter learned 98.5% identity pass-through.",
       font=f_small, fill=DIM)
d.text((60, 848),
       "github.com/SorcererOfPickles/qwen4-loop-adapter-results",
       font=f_mono, fill=ACCENT)

out = r"C:\AI\qwen4-loop-adapter\report\x_post.png"
img.save(out, quality=95)
print("saved", out, os.path.getsize(out) // 1024, "KB")
