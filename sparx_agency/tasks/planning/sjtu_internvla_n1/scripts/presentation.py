"""Offline presentation edit; title holds are for readability, not inference timing."""

import argparse
import json
import subprocess
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, features


def font(size):
    return ImageFont.truetype('DejaVuSans.ttf', size)


def check():
    if not features.check('raqm'):
        raise RuntimeError('Bilingual titles require Pillow with libraqm')
    font(42)
    subprocess.run(['ffprobe', '-version'], stdout=subprocess.DEVNULL, check=True)
    encoders = subprocess.check_output(['ffmpeg', '-hide_banner', '-encoders'], text=True)
    if 'libx264 ' not in encoders or ' aac ' not in encoders:
        raise RuntimeError('FFmpeg needs libx264 and AAC')


def card(directory, stage, voice):
    image = Image.new('RGB', (1920, 1080), '#101924')
    draw = ImageDraw.Draw(image)
    draw.text((120, 100), 'INTERNVLA-N1    /    HOSPITAL SIMULATION', font=font(32), fill='#62e0ce')
    heading = ['Voice command', 'Speech to text', 'English instruction'][stage]
    draw.text((120, 210), heading, font=font(80))
    for i in range(3):
        draw.rectangle((120 + 560*i, 360, 660 + 560*i, 367), fill='#62e0ce' if i <= stage else '#354556')
    if not stage:
        draw.text((120, 500), 'Listening to the original Hebrew command', font=font(52))
    for i, (key, timing, direction) in enumerate([('hebrew', 'decode_ms', 'rtl'),
                                                   ('english', 'translation_ms', 'ltr')]):
        if i >= stage:
            break
        y = 435 + 280*i
        draw.text((120, y), f'{key.upper()}    /    {voice[timing]:.0f} ms', font=font(32), fill='#62e0ce')
        for size in range(58, 24, -2):
            face = font(size)
            lines = ['']
            for word in voice[key].split():
                candidate = (lines[-1] + ' ' + word).strip()
                if face.getlength(candidate, direction=direction) > 1670:
                    lines.append(word)
                else:
                    lines[-1] = candidate
            if len(lines) * (size + 12) <= 210 and all(face.getlength(s, direction=direction) <= 1670 for s in lines):
                break
        else:
            raise ValueError('Command too long for readable titles')
        for n, line in enumerate(lines):
            draw.text((960, y + 60 + n*(size+12)), line, anchor='ma', direction=direction, font=face)
    if voice.get('translation_model'):
        draw.text((120, 1012), 'Speech to text   /   ivrit.ai Whisper Large v3 Turbo', font=font(30), fill='#62e0ce')
        draw.text((1020, 1012), 'Hebrew to English   /   ' + voice['translation_model'], font=font(30), fill='#62e0ce')
    image.save(directory / f'stage{stage}.png')


def render(directory, seconds):
    master = directory / 'flight.mkv'
    stats = json.loads((directory / 'flight.mkv.json').read_text())
    elapsed = stats['elapsed']
    if not (stats['s1_trt'] and stats['s2'] and elapsed >= seconds and elapsed > 0
            and stats['frames'] >= 13.5 * elapsed and stats['camera_frames'] >= 5 * elapsed):
        raise RuntimeError(f'Incomplete dual-head capture or insufficient frame rate: {stats}')
    voice = json.loads((directory / 'voice.json').read_text(encoding='utf-8'))
    command = directory / 'command.wav'
    with wave.open(str(command)) as audio:
        holds = [audio.getnframes() / audio.getframerate() + 0.4, 2.0, 3.0]
    args = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-y']
    for i, duration in enumerate(holds):
        card(directory, i, voice)
        args += ['-loop', '1', '-framerate', '30', '-t', str(duration), '-i', str(directory / f'stage{i}.png')]
    # A fixed legend lives outside the camera and map. Live timings come from the recorder.
    banner = Image.new('RGB', (1920, 100), '#101924')
    draw = ImageDraw.Draw(banner)
    for x, label in [(480, 'SLOW HEAD   /   BF16   ·   Visual goal'),
                     (1440, 'FAST HEAD   /   TensorRT   ·   Trajectory')]:
        draw.text((x, 50), label, font=font(36), anchor='mm', fill='#62e0ce')
    banner.save(directory / 'legend.png')
    args += ['-i', str(master), '-i', str(command), '-i', str(directory / 'legend.png')]
    graph = ''.join(f'[{i}:v]format=yuv420p,setsar=1[v{i}];' for i in range(3))
    graph += ('[3:v]scale=1920:980:force_original_aspect_ratio=decrease:force_divisible_by=2,'
              'pad=1920:1080:(ow-iw)/2:100+(980-ih)/2:color=0x101924,setsar=1[scene];'
              '[scene][5:v]overlay=0:0,fps=30,format=yuv420p[v3];'
              '[v0][v1][v2][v3]concat=n=4:v=1:a=0[out]')
    temp = directory / 'presentation.partial.mp4'
    subprocess.run(args + ['-filter_complex', graph, '-map', '[out]', '-map', '4:a', '-af', 'apad',
                           '-shortest', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p',
                           '-c:a', 'aac', '-ar', '48000', '-b:a', '128k', '-movflags', '+faststart', str(temp)], check=True)
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(temp)]))
    streams = {s['codec_type']: s for s in probe['streams']}
    video = streams['video']
    if ((video['codec_name'], video['width'], video['height'], streams['audio']['codec_name']) != ('h264', 1920, 1080, 'aac')
            or abs(float(video['duration']) - sum(holds) - stats['frames']/15) > 0.25):
        raise RuntimeError('Unexpected output streams or truncated flight')
    final = directory / 'presentation.mp4'
    temp.replace(final)
    print(final)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, help='omit to check dependencies only')
    parser.add_argument('--seconds', type=int, default=90)
    args = parser.parse_args()
    check()
    if args.directory:
        render(args.directory, args.seconds)
