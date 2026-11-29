"""Write rendered RGB frames to GIF or MP4."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import tempfile


@contextmanager
def video_writer(path: Path, size: tuple[int, int], fps: float, ffmpeg="ffmpeg"):
    """Pillow buffers GIF frames; FFmpeg streams MP4 frames through stdin."""
    if path.suffix == '.gif':
        from PIL import Image
        frames = []
        try:
            yield lambda pixels: frames.append(Image.fromarray(pixels))
            frames[0].save(path, save_all=True, append_images=frames[1:],
                           duration=max(10, round(1000./fps/10)*10), loop=0, disposal=2)
        finally:
            for frame in frames:
                frame.close()
        return
    executable = shutil.which(ffmpeg)
    if executable is None:
        raise ValueError('FFmpeg is required for MP4; pass --ffmpeg /path/to/ffmpeg or write a GIF')
    command = [executable, '-hide_banner', '-loglevel', 'error', '-y',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{size[0]}x{size[1]}',
               '-r', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            yield lambda pixels: process.stdin.write(pixels.tobytes())
            process.stdin.close()
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError('FFmpeg failed: '+errors.read().decode(errors='replace'))
        except BrokenPipeError as exc:
            process.wait()
            errors.seek(0)
            raise RuntimeError('FFmpeg failed: '+errors.read().decode(errors='replace')) from exc
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if not process.stdin.closed:
                process.stdin.close()
