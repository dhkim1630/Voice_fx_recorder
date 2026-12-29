"""
MR(반주) 관련 기능: 유튜브 다운로드, 오디오 디코딩(키 조절), 영상 프레임 재생.

ffmpeg 는 imageio-ffmpeg 패키지에 포함된 실행 파일을 사용하므로 따로 설치할 필요가 없습니다.
"""
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # 패키지가 없으면 PATH 의 ffmpeg 사용
    FFMPEG = "ffmpeg"

# 윈도우에서 ffmpeg 실행 시 검은 콘솔 창이 뜨지 않게 + 오디오 처리를 방해하지 않게 낮은 우선순위로
_NO_WINDOW = 0x08000000 | 0x00004000 if sys.platform == "win32" else 0


def _run(cmd):
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, creationflags=_NO_WINDOW)


# ----------------------------------------------------------------------------
# 유튜브 다운로드
# ----------------------------------------------------------------------------
class _QuietLogger:
    """exe(창 모드)에서는 stdout 이 없어 yt-dlp 출력이 오류를 내므로 조용히 처리."""

    def debug(self, msg):
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass


def download_youtube(url, folder, on_progress=None):
    """유튜브 영상을 480p 이하 mp4 로 받는다. (파일경로, 제목) 반환.
    이미 받은 영상이면 다시 받지 않는다."""
    import yt_dlp

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def hook(d):
        if on_progress is None:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            on_progress(f"다운로드 중... {done / total * 100:.0f}%" if total else "다운로드 중...")
        elif d.get("status") == "finished":
            on_progress("다운로드 완료, 처리 중...")

    opts = {
        # 영상+소리가 합쳐진 mp4 를 우선 (ffmpeg 병합 불필요), 없으면 따로 받아 병합
        "format": "b[height<=480][ext=mp4]/bv*[height<=480]+ba/b",
        "outtmpl": str(folder / "%(title).80s [%(id)s].%(ext)s"),
        "merge_output_format": "mp4",
        "ffmpeg_location": FFMPEG,
        "noplaylist": True,
        "windowsfilenames": True,
        "logger": _QuietLogger(),
        "noprogress": True,
        "progress_hooks": [hook],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if "entries" in info:  # 재생목록 링크인 경우 첫 곡
            info = info["entries"][0]
        reqs = info.get("requested_downloads") or []
        path = reqs[0]["filepath"] if reqs else ydl.prepare_filename(info)
    return path, info.get("title") or Path(path).stem


# ----------------------------------------------------------------------------
# 오디오 디코딩
# ----------------------------------------------------------------------------
def decode_audio(path, sr, semitones=0):
    """파일의 오디오를 (N, 2) float32 배열로 디코딩. semitones 만큼 키를 바꾼다(템포 유지)."""
    filters = []
    if semitones:
        r = 2 ** (semitones / 12.0)
        filters.append(f"aresample={sr},asetrate={sr * r:.3f},aresample={sr},atempo={1 / r:.6f}")
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(sr)]
    if filters:
        cmd += ["-af", ",".join(filters)]
    cmd += ["-f", "f32le", "-"]
    p = _run(cmd)
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError("오디오를 읽을 수 없습니다.\n" + p.stderr.decode("utf-8", "replace")[-500:])
    return np.frombuffer(p.stdout, dtype="<f4").reshape(-1, 2).copy()


# ----------------------------------------------------------------------------
# 노래 키(조) 분석
# ----------------------------------------------------------------------------
# 메이저/마이너 조에서 각 음(으뜸음 기준 0~11)이 쓰이는 정도 (Temperley 의 통계)
_KEY_MAJ = np.array([.748, .060, .488, .082, .670, .460, .096, .715, .104, .366, .057, .400])
_KEY_MIN = np.array([.712, .084, .474, .618, .049, .460, .105, .747, .404, .067, .133, .330])


def _chroma(data, sr):
    """12음 분포를 구간(약 20초)별로 계산. 악기 조율이 표준과 달라도 맞춰서 셈."""
    d = max(1, sr // 11025)
    fs = sr / d
    n = 8192 if fs < 16000 else 16384
    hop = n // 2
    win = np.hanning(n).astype(np.float32)
    f = np.fft.rfftfreq(n, 1 / fs)
    lo, hi = np.searchsorted(f, (60.0, 2000.0))
    kern = np.hanning(4 * d + 3)[1:-1].astype(np.float32)
    kern /= kern.sum()
    step = int(20 * sr)
    pitches, weights, seg = [], [], []
    for si, a in enumerate(range(0, len(data), step)):
        x = data[a:a + step + n * d].mean(axis=1)
        x = (np.convolve(x, kern, "same") if d > 1 else x)[::d]
        for i in range(0, len(x) - n, hop):
            fr = x[i:i + n]
            if float(np.dot(fr, fr)) / n < 1e-6:
                continue
            m = np.abs(np.fft.rfft(fr * win))[lo - 1:hi + 1]
            c = m[1:-1]
            k = np.where((c > m[:-2]) & (c >= m[2:]) & (c > c.max() * 0.01))[0]
            if len(k) == 0:
                continue
            la, lb, lc = np.log(m[k] + 1e-9), np.log(m[k + 1] + 1e-9), np.log(m[k + 2] + 1e-9)
            den = la - 2 * lb + lc
            sh = np.where(np.abs(den) > 1e-9, 0.5 * (la - lc) / np.where(den == 0, 1, den), 0)
            fq = (k + lo + np.clip(sh, -.5, .5)) * fs / n
            w = np.sqrt(c[k]) / (1 + (fq / 1000) ** 2)      # 배음이 많은 고음은 덜 반영
            pitches.append(69 + 12 * np.log2(fq / 440))
            weights.append(w / w.sum())
            seg.append(np.full(len(k), si))
            time.sleep(0)                                   # 오디오 처리에 양보
        time.sleep(0.003)
    if not pitches:
        return None
    p, w, g = map(np.concatenate, (pitches, weights, seg))
    tune = float(np.angle(np.sum(w * np.exp(2j * np.pi * p))) / (2 * np.pi))
    p = p - tune
    q = np.round(p).astype(int)
    w = w * np.maximum(0, 1 - 2 * np.abs(p - q))
    C = np.zeros((int(g.max()) + 1, 12))
    np.add.at(C, (g, q % 12), w)
    return C


def analyze_key(data, sr):
    """노래의 키 추정. (으뜸음 0~11, 마이너 여부, 확실한 정도 0~1) 또는 None."""
    C = _chroma(data, sr)
    if C is None:
        return None
    T = np.array([np.roll(p, k) for p in (_KEY_MAJ, _KEY_MIN) for k in range(12)])
    T = T - T.mean(axis=1, keepdims=True)
    T /= np.linalg.norm(T, axis=1, keepdims=True)

    def score(c):
        c = c - c.mean()
        return T @ (c / (np.linalg.norm(c) + 1e-12))
    s = score(C.sum(axis=0))
    best = int(np.argmax(s))
    if s[best] < 0.35:
        return None
    second = float(np.max(np.delete(s, best)))
    return best % 12, best >= 12, float(np.clip((s[best] - second) / 0.12, 0, 1))


def has_video(path):
    p = _run([FFMPEG, "-hide_banner", "-i", str(path)])
    text = p.stderr.decode("utf-8", "replace")
    return any("Video:" in line and "attached pic" not in line for line in text.splitlines())


# ----------------------------------------------------------------------------
# 영상 재생 (오디오 재생 위치에 맞춰 프레임을 내보냄)
# ----------------------------------------------------------------------------
class VideoPlayer:
    W, H, FPS = 640, 360, 25

    def __init__(self):
        self.proc = None
        self.thread = None
        self.latest = None      # 가장 최근에 보여줄 프레임 (RGB bytes)
        self.serial = 0         # 프레임이 바뀔 때마다 증가
        self._stop = threading.Event()

    def start(self, path, t0, clock):
        """t0 초부터 재생. clock() 은 현재 재생 위치(초)를, 일시정지 중이면 None 을 반환."""
        self.stop()
        self._stop = threading.Event()
        w, h, fps = self.W, self.H, self.FPS
        vf = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
              f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps}")
        cmd = [FFMPEG, "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-i", str(path),
               "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW,
                                     bufsize=w * h * 3 * 4)
        self.thread = threading.Thread(target=self._run, args=(self.proc, self._stop, t0, clock),
                                       daemon=True)
        self.thread.start()

    def _run(self, proc, stop, t0, clock):
        size = self.W * self.H * 3
        i = 0
        while not stop.is_set():
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            ts = t0 + i / self.FPS
            if i > 0:  # 첫 프레임은 바로 보여주고, 이후는 재생 위치에 맞춰 대기
                while not stop.is_set():
                    c = clock()
                    if c is not None and c >= ts:
                        break
                    time.sleep(0.005)
            i += 1
            self.latest = buf
            self.serial += 1

    def stop(self):
        self._stop.set()
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass
            self.proc = None
        if self.thread is not None:
            self.thread.join(timeout=2)
            self.thread = None
