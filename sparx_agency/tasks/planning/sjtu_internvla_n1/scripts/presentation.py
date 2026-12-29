"""Offline presentation edit; title holds are for readability, not inference timing."""

import argparse
import json
import math
import os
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


def delivery_frames(master, stats):
    """Hold the most recent real frame at each 30 Hz tick; never compress a gap."""
    import cv2

    times = [row[0] for row in stats['timeline']]
    if (len(times) != stats['frames'] or not times or times[0] != 0 or
            any(not 0 < b-a <= 0.5 for a, b in zip(times, times[1:] + [stats['elapsed']]))):
        raise RuntimeError('Discontinuous capture timeline')
    start = stats.get('edit_start', 0.0)
    cap = cv2.VideoCapture(str(master))
    try:
        index = -1
        for tick in range(math.ceil((stats['elapsed'] - start) * 30)):
            while index + 1 < len(times) and times[index + 1] <= start + tick / 30:
                ok, frame = cap.read()
                if not ok or frame.shape != (980, 1920, 3):
                    raise RuntimeError('Invalid lossless frame')
                index += 1
            yield memoryview(frame).cast('B')
    finally:
        cap.release()


def render(directory, seconds):
    master = directory / 'flight.mkv'
    stats = json.loads((directory / 'flight.mkv.json').read_text())
    elapsed = stats['elapsed']
    if not (stats['s1_trt'] and stats['s2'] and elapsed >= seconds and elapsed > 0
            and stats['frames'] >= 13.5 * elapsed and stats['camera_frames'] >= 5 * elapsed):
        raise RuntimeError('Incomplete dual-head capture or insufficient frame rate')
    timed = 'timeline' in stats
    duration = stats['frames']/15
    if timed:
        duration = elapsed - stats.get('edit_start', 0.0)
        if not seconds <= duration <= elapsed:
            raise RuntimeError('Invalid flight edit duration')
        stamps = {}
        for t, stamp in stats['timeline']:
            stamps.setdefault(stamp, t)
        changes = list(stamps.values()) + [elapsed]
        if len(stamps) < 5 * elapsed or any(b-a > 0.5 for a, b in zip(changes, changes[1:])):
            raise RuntimeError('Insufficient unique camera stamps or frozen sensor')
    packets = subprocess.check_output(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0',
                                       '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', str(master)])
    if int(packets) != stats['frames']:
        raise RuntimeError('Source frame count does not match recorder')
    voice = json.loads((directory / 'voice.json').read_text(encoding='utf-8'))
    command = directory / 'command.wav'
    original = os.environ.get('N1_PRESENTATION_WAV')
    if original:
        with wave.open(original) as src, wave.open(str(command)) as clip:
            if (src.getparams()[:3] != clip.getparams()[:3] or not clip.getnframes()
                    or src.getnframes() > clip.getnframes() + src.getframerate()
                    or clip.readframes(clip.getnframes()) not in src.readframes(src.getnframes())):
                raise ValueError('Original WAV does not match the accepted utterance')
        command = Path(original)
    with wave.open(str(command)) as audio:
        holds = [audio.getnframes() / audio.getframerate() + max(0.4, voice['decode_ms']/1000),
                 max(2.0, voice['translation_ms']/1000), 3.0]
        holds = [math.ceil(t * 30) / 30 for t in holds]
        audio_samples = round((sum(holds) + math.ceil(duration * 30)/30) * audio.getframerate())
    args = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-y']
    for i, hold in enumerate(holds):
        card(directory, i, voice)
        args += ['-loop', '1', '-framerate', '30', '-t', str(hold), '-i', str(directory / f'stage{i}.png')]
    # A fixed legend lives outside the camera and map. Live timings come from the recorder.
    banner = Image.new('RGB', (1920, 100), '#101924')
    draw = ImageDraw.Draw(banner)
    for x, label, detail in [(480, 'InternVLA-N1    /    Hospital simulation',
                              'Fast: TensorRT    •    Slow: BF16    •    Hz from inference time'),
                             (1440, 'Hospital map    /    Local path',
                              'Red: visual goal    •    Yellow: committed    •    Green: flown')]:
        draw.text((x, 30), label, font=font(34), anchor='mm', fill='#62e0ce')
        draw.text((x, 72), detail, font=font(24), anchor='mm', fill='white')
    banner.save(directory / 'legend.png')
    if timed:
        args += ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1920x980', '-r', '30', '-i', 'pipe:0']
    else:
        args += ['-i', str(master)]
    args += ['-i', str(command), '-i', str(directory / 'legend.png')]
    graph = ''.join(f'[{i}:v]format=bgr0,setsar=1[v{i}];' for i in range(3))
    graph += ('[3:v]fps=30,scale=1920:980:force_original_aspect_ratio=decrease:force_divisible_by=2,'
              'format=bgr0,pad=1920:1080:(ow-iw)/2:100+(980-ih)/2:color=0x101924,setsar=1[scene];'
              '[scene][5:v]overlay=0:0:format=rgb,format=bgr0[v3];'
              '[v0][v1][v2][v3]concat=n=4:v=1:a=0,setpts=N/(30*TB)[out]')
    lossless = directory / 'presentation.mkv'
    intermediate = directory / 'presentation.partial.mkv'
    make_master = args + ['-filter_complex', graph, '-map', '[out]', '-map', '4:a',
                          '-af', f'apad=whole_len={audio_samples}',
                          '-r', '30', '-c:v', 'ffv1', '-level', '3', '-threads', '8',
                          '-pix_fmt', 'bgr0', '-c:a', 'pcm_s16le', str(intermediate)]
    if timed:
        with subprocess.Popen(make_master, stdin=subprocess.PIPE) as process:
            for frame in delivery_frames(master, stats):
                process.stdin.write(frame)
        if process.returncode:
            raise RuntimeError('Lossless edit failed')
    else:
        subprocess.run(make_master, check=True)
    intermediate.replace(lossless)
    temp = directory / 'presentation.partial.mp4'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-y', '-i', str(lossless),
                    '-c:v', 'libx264', '-preset', 'medium', '-crf', '15', '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', '-ar', '48000', '-b:a', '160k', '-movflags', '+faststart', str(temp)], check=True)
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(temp)]))
    streams = {s['codec_type']: s for s in probe['streams']}
    video = streams['video']
    if ((video['codec_name'], video['width'], video['height'], streams['audio']['codec_name']) != ('h264', 1920, 1080, 'aac')
            or video['avg_frame_rate'] != '30/1'
            or abs(float(video['duration']) - float(streams['audio']['duration'])) > 0.05
            or abs(float(video['duration']) - sum(holds) - duration) > 0.25):
        raise RuntimeError('Unexpected output streams or truncated flight')
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(temp), '-f', 'null', '-'], check=True)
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
