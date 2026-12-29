# -*- coding: utf-8 -*-
"""make_terminal_shots.py — 把真实运行日志渲染成终端窗口风格图片 (供报告"运行截图"使用)."""
import os
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
FIG = os.path.join(HERE, '..', 'figures')

FONT_MONO = r'C:\Windows\Fonts\consola.ttf'
FONT_CJK = r'C:\Windows\Fonts\msyh.ttc'
SIZE = 21
BG = (12, 12, 12)
FG = (220, 220, 220)
GREEN = (137, 209, 133)
YELLOW = (220, 220, 150)
CYAN = (110, 200, 230)
BAR = (45, 45, 45)


def render(text_lines, title, out_path, size=SIZE, width_chars=None, highlight=None):
    f_mono = ImageFont.truetype(FONT_MONO, size)
    f_cjk = ImageFont.truetype(FONT_CJK, size)
    cw = f_mono.getlength('M')              # ASCII 字符宽度
    cjk_w = size * 1.02
    line_h = int(size * 1.38)
    highlight = highlight or {}

    def text_width(s):
        return sum(cw if ord(c) < 128 else cjk_w for c in s)

    maxw = max(text_width(s) for s in text_lines) if text_lines else 400
    pad = 18
    bar_h = 38
    W = int(max(maxw + 2 * pad, 760))
    H = int(bar_h + pad + line_h * len(text_lines) + pad)
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, bar_h], fill=BAR)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([14 + i * 26, 11, 14 + i * 26 + 16, 27], fill=c)
    d.text((100, 8), title, font=f_cjk, fill=(200, 200, 200))
    y = bar_h + pad // 2
    for line in text_lines:
        x = pad
        for ch in line:
            f = f_mono if ord(ch) < 128 else f_cjk
            color = FG
            for key, col in highlight.items():
                if key in line:
                    color = col
                    break
            d.text((x, y), ch, font=f, fill=color)
            x += cw if ord(ch) < 128 else cjk_w
        y += line_h
    img.save(out_path)


def main():
    # ---- 1. Python 复现日志 ----
    lines = open(os.path.join(RES, 'reproduce_log.txt'), encoding='utf-8').read().splitlines()
    lines = [l for l in lines if l.strip()]
    sel = lines[:4] + lines[4:9] + lines[9:13] + lines[-8:]
    render(sel, 'PowerShell  —  python run_reproduce.py  (Flower17)', os.path.join(FIG, 'fig09_terminal_python.png'),
           highlight={'SimpleMKKM': CYAN, 'Avg-KKM': YELLOW, 'MKKM': YELLOW, 'sigma': GREEN, 'obj': GREEN})

    # ---- 2. MATLAB 官方代码日志 ----
    raw = open(os.path.join(RES, 'matlab_official_log.txt'), 'rb').read()
    try:
        txt = raw.decode('gbk', errors='ignore')
    except Exception:
        txt = raw.decode('utf-8', errors='ignore')
    lines = [l.rstrip() for l in txt.splitlines() if l.strip()]
    keep = []
    for l in lines:
        if any(k in l for k in ['Flower17', 'MKKM]', 'SimpleMKKM]', 'variation']):
            keep.append(l)
    wrapped = []
    for l in keep:
        l = l.replace('\t', '    ')
        while len(l) > 86:
            cut = l.rfind(' ', 0, 86)          # 在空格处断行, 避免把数字截断
            if cut < 50:
                cut = 86
            wrapped.append(l[:cut])
            l = '      ' + l[cut:].lstrip()
        wrapped.append(l)
    render(wrapped, 'MATLAB R2024a  —  run_official_flower17  (官方代码)', os.path.join(FIG, 'fig10_terminal_matlab.png'),
           highlight={'SimpleMKKM]': CYAN, 'MKKM]': YELLOW})

    # ---- 3. 改进实验日志 ----
    lines = open(os.path.join(RES, 'improve_flower_log.txt'), encoding='utf-8').read().splitlines()
    keep = [l for l in lines if any(k in l for k in ['===', 'time', 'ACC', 'saved', 'T='])]
    # 去掉逐轮明细
    render(keep[:34], 'PowerShell  —  python run_improve.py flower  (改进消融)', os.path.join(FIG, 'fig11_terminal_improve.png'),
           highlight={'===': CYAN, 'time': GREEN})


if __name__ == '__main__':
    main()
    print('terminal shots done')