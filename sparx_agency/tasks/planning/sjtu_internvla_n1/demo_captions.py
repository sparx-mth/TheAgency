"""Static, bilingual recording footer. No ROS, GPU or speech-model dependencies."""

import json

import numpy as np


def caption_strip(path, width):
    from PIL import Image, ImageDraw, ImageFont, features

    if not features.check('raqm'):
        raise RuntimeError('The Hebrew preview requires Pillow built with libraqm for bidirectional text')
    with open(path, encoding='utf-8') as f:
        text = json.load(f)
    font = ImageFont.truetype('DejaVuSans.ttf', 20)
    rows = []
    for label, key, direction in [('HEBREW ASR', 'hebrew', 'rtl'), ('ENGLISH TRANSLATION', 'english', 'ltr')]:
        line = ''
        for word in text[key].split():
            candidate = (line + ' ' + word).lstrip()
            if line and font.getlength(candidate, direction=direction) > width - 260:
                rows.append((label, line, direction))
                label, line = '', word
            else:
                line = candidate
        rows.append((label, line, direction))
    image = Image.new('RGB', (width, 8 + 30 * len(rows)), (18, 22, 27))
    draw = ImageDraw.Draw(image)
    for index, (label, line, direction) in enumerate(rows):
        y = 6 + 30 * index
        draw.text((10, y), label, font=font, fill=(90, 210, 230))
        rtl = direction == 'rtl'
        draw.text((width - 12 if rtl else 245, y), line, font=font, fill='white',
                  direction=direction, anchor='ra' if rtl else 'la')
    return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])  # recorder uses OpenCV BGR
