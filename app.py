"""
보이스 이펙트 녹음기 (Windows)

- 마이크 입력에 실시간으로 사운드 효과를 걸고, 버튼/단축키로 즉시 켜고 끕니다.
- 유튜브 링크(또는 내 파일)의 MR 을 영상과 함께 재생하면서 노래를 녹음합니다.
- 녹음 파일에는 효과가 적용된 목소리 + MR 이 섞여 저장됩니다(목소리만/원본 따로 저장 옵션).

실행:  python app.py
"""
import datetime
import gc
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import wave
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
import sounddevice as sd

import mr as mrlib
from applog import Stats, db, diagnose, log
from effects import DISPLAY_ORDER, HOTKEYS, NOTE_NAMES, PRESETS, SCALES, TAB_DESC, TABS, create_effects

VERSION = "4.0"
BLOCKSIZE = 512


NUM_CUSTOM = 7   # 커스텀 프리셋 칸 수


def settings_dir():
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    d = Path(base) / "VoiceFXRecorder"
    d.mkdir(parents=True, exist_ok=True)
    return d


# 한글 입력 상태에서 들어오는 자모 → 영문 키
JAMO_TO_KEY = {
    "ㅂ": "Q", "ㅃ": "Q", "ㅈ": "W", "ㅉ": "W", "ㄷ": "E", "ㄸ": "E", "ㄱ": "R", "ㄲ": "R",
    "ㅅ": "T", "ㅆ": "T", "ㅛ": "Y", "ㅕ": "U", "ㅑ": "I", "ㅐ": "O", "ㅒ": "O", "ㅔ": "P", "ㅖ": "P",
    "ㅁ": "A", "ㄴ": "S", "ㅇ": "D", "ㄹ": "F", "ㅎ": "G", "ㅗ": "H",
}


def load_app_settings():
    try:
        return json.loads((settings_dir() / "settings.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_app_settings(d):
    try:
        (settings_dir() / "settings.json").write_text(json.dumps(d, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    except Exception:
        pass


_SOLFA = ["도", "도#", "레", "레#", "미", "파", "파#", "솔", "솔#", "라", "라#", "시"]
_NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def song_key_name(tonic, minor):
    return f"{_NOTES[tonic]} {'마이너' if minor else '메이저'} ({_SOLFA[tonic]})"


SONG_KEYS = [song_key_name(i, m) for m in (False, True) for i in range(12)]


class Tooltip:
    """마우스를 올리면 잠시 뒤 설명 말풍선을 띄움. Tooltip.enabled 로 전체 켜기/끄기."""
    enabled = True

    def __init__(self, widget, text, delay=450):
        self.w = widget
        self.text = text
        self.delay = delay
        self.job = None
        self.tip = None
        widget.bind("<Enter>", self._enter, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _enter(self, e=None):
        self._hide()
        if Tooltip.enabled:
            self.job = self.w.after(self.delay, self._show)

    def _show(self):
        self.job = None
        text = self.text() if callable(self.text) else self.text
        if not text or not Tooltip.enabled:
            return
        try:
            tw = tk.Toplevel(self.w)
        except tk.TclError:
            return
        tw.wm_overrideredirect(True)
        try:
            tw.attributes("-topmost", True)
        except tk.TclError:
            pass
        tk.Label(tw, text=text, justify="left", bg="#fffbe0", fg="#222", relief="solid", bd=1,
                 wraplength=340, font=("맑은 고딕", 9), padx=7, pady=5).pack()
        tw.update_idletasks()
        x, y = self.w.winfo_pointerx() + 14, self.w.winfo_pointery() + 20
        sw, sh = self.w.winfo_screenwidth(), self.w.winfo_screenheight()
        if x + tw.winfo_reqwidth() > sw:
            x = max(0, sw - tw.winfo_reqwidth() - 4)
        if y + tw.winfo_reqheight() > sh - 40:
            y = max(0, self.w.winfo_pointery() - tw.winfo_reqheight() - 10)
        tw.geometry(f"+{x}+{y}")
        self.tip = tw

    def _hide(self, e=None):
        if self.job:
            try:
                self.w.after_cancel(self.job)
            except tk.TclError:
                pass
            self.job = None
        if self.tip is not None:
            try:
                self.tip.destroy()
            except tk.TclError:
                pass
            self.tip = None


def disable_ime(widget):
    """창(과 그 안의 모든 위젯)에서 한글 입력기를 꺼서 단축키가 항상 영문/숫자로 들어오게 함."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        widget.update_idletasks()
        hwnd = widget.winfo_id()
        for h in (hwnd, ctypes.windll.user32.GetParent(hwnd)):
            if h:
                ctypes.windll.imm32.ImmAssociateContextEx(h, None, 0x0001)  # IACE_CHILDREN
    except Exception:
        pass


def key_of(event):
    """눌린 '물리 키'를 문자로. 한/영 입력 상태와 상관없이 동작하도록 키 코드를 사용."""
    if event.char in JAMO_TO_KEY:
        return JAMO_TO_KEY[event.char]
    if sys.platform == "win32":
        kc = event.keycode
        if 0x30 <= kc <= 0x39:          # 숫자 0~9
            return chr(kc)
        if 0x60 <= kc <= 0x69:          # 숫자패드 0~9
            return chr(kc - 0x30)
        if 0x41 <= kc <= 0x5A:          # A~Z
            return chr(kc)
        return ""
    ks = event.keysym
    if ks.startswith("KP_"):
        ks = ks[3:]
    return ks.upper() if len(ks) == 1 else ""


def fmt_time(sec):
    sec = max(0, int(sec))
    return f"{sec // 60:02d}:{sec % 60:02d}"


# ----------------------------------------------------------------------------
# WAV 파일 기록 (별도 스레드 - 오디오 콜백을 막지 않도록)
# ----------------------------------------------------------------------------
class WavWriter:
    def __init__(self, path, sr, channels=1):
        self.path = path
        self.q = queue.Queue()
        self.wf = wave.open(str(path), "wb")
        self.wf.setnchannels(channels)
        self.wf.setsampwidth(2)
        self.wf.setframerate(sr)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def push(self, x):
        self.q.put(x)

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            pcm = (np.clip(item, -1.0, 1.0) * 32767).astype("<i2")
            self.wf.writeframes(pcm.tobytes())
        self.wf.close()

    def close(self):
        self.q.put(None)
        self.thread.join()


# ----------------------------------------------------------------------------
# 가상 마이크 출력용 버퍼 (서로 다른 장치 사이에 오디오를 넘겨줌)
# ----------------------------------------------------------------------------
class Fifo:
    """마이크 쪽 장치와 가상 케이블은 시계가 조금씩 달라, 그대로 넘기면 버퍼가 언젠가 넘치거나 빈다.
    그래서 꺼내는 속도를 최대 0.3% 범위에서 미세하게 조절해 쌓인 양을 일정하게 유지한다."""
    FADE = 128

    def __init__(self, cap, prime):
        self.buf = np.zeros(cap, np.float32)
        self.cap, self.prime = cap, prime
        self.high = cap * 3 // 4   # 이보다 쌓이면 한 번에 줄임
        self.r = 0
        self.n = 0
        self.frac = 0.0
        self.level = float(prime)
        self.last = 0.0
        self.primed = False
        self.fade_in = True
        self.gaps = 0              # 모자라서 끊긴 횟수
        self.skips = 0             # 넘쳐서 건너뛴 횟수
        self.lock = threading.Lock()

    def push(self, x):
        with self.lock:
            k = len(x)
            if self.n + k > self.cap:  # 꺼내 가는 쪽이 멈춘 경우: 오래된 것 버림
                drop = self.n + k - self.cap
                self.r = (self.r + drop) % self.cap
                self.n -= drop
                if self.primed:
                    self.skips += 1
                    self.fade_in = True
            w = (self.r + self.n) % self.cap
            self.buf[(w + np.arange(k)) % self.cap] = x
            self.n += k

    def _read(self, t):
        """읽기 위치에서 t(실수 샘플)만큼 떨어진 곳의 값 (4점 3차 보간)."""
        i = t.astype(np.int64)
        f = (t - i).astype(np.float32)
        a, b, c, d = (self.buf[(self.r + i + j) % self.cap] for j in range(4))
        return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))

    def pull(self, k):
        out = np.zeros(k, np.float32)
        with self.lock:
            if not self.primed:
                if self.n < self.prime:
                    return out
                self.primed = True
                self.fade_in = True
                self.level = float(self.n)
            F = min(self.FADE, k)
            self.level += 0.02 * (self.n - self.level)
            step = 1.0 + min(0.003, max(-0.003, (self.level - self.prime) * 1e-6))
            t = self.frac + np.arange(k) * step

            old = None
            if self.n > self.high:  # 너무 쌓임 → 원래 양으로 줄이되 겹쳐서 이음
                old = self._read(t[:F])
                skip = self.n - self.prime
                self.r = (self.r + skip) % self.cap
                self.n -= skip
                self.level = float(self.n)
                self.skips += 1

            m = int(np.count_nonzero(t + 4 <= self.n))
            if m:
                out[:m] = self._read(t[:m])
            if old is not None:
                w = np.linspace(0, 1, F, dtype=np.float32)
                out[:F] = old * (1 - w) + out[:F] * w
            elif self.fade_in and m:
                q = min(F, m)
                out[:q] *= np.linspace(0, 1, q, dtype=np.float32)
            self.fade_in = False
            if m < k:  # 모자람 → 뚝 끊지 않고 줄이면서 멈춘 뒤, 다시 모아서 내보냄
                if m:
                    q = min(F, m)
                    out[m - q:m] *= np.linspace(1, 0, q, dtype=np.float32)
                else:
                    out[:F] = self.last * np.linspace(1, 0, F, dtype=np.float32)
                self.gaps += 1
                self.primed = False
                self.r = (self.r + self.n) % self.cap
                self.n = 0
                self.frac = 0.0
                self.last = 0.0
                return out
            end = self.frac + k * step
            adv = int(end)
            self.frac = end - adv
            self.r = (self.r + adv) % self.cap
            self.n -= adv
            self.last = float(out[-1])
        return out


# ----------------------------------------------------------------------------
# 목소리 + MR 을 합칠 때 최대 음량을 넘어 찌그러지지 않게 눌러 주는 리미터 (추가 지연 없음)
# ----------------------------------------------------------------------------
class MixLimiter:
    SUB = 64

    def __init__(self, ceiling=0.98):
        self.ceiling = ceiling
        self.g = 1.0

    def process(self, x, sr):
        """x: (N,) 또는 (N, ch). 새 배열을 돌려준다."""
        n = len(x)
        mag = np.abs(x) if x.ndim == 1 else np.abs(x).max(axis=1)
        if self.g >= 1.0 and float(mag.max()) <= self.ceiling:
            return x
        edges = np.arange(0, n, self.SUB)
        need = np.minimum(1.0, self.ceiling / np.maximum(np.maximum.reduceat(mag, edges), 1e-9))
        up = self.SUB / (sr * 0.25)    # 약 0.25초에 걸쳐 원래 음량으로 복귀
        pts = [self.g]
        for i in range(len(need)):
            tgt = need[i] if i + 1 == len(need) else min(need[i], need[i + 1])
            pts.append(float(min(tgt, pts[-1] + up)))
        pts[0] = min(pts[0], 1.0)
        self.g = pts[-1]
        gain = np.interp(np.arange(1, n + 1), np.append(edges, n), pts).astype(np.float32)
        y = x * (gain if x.ndim == 1 else gain[:, None])
        # 블록 첫머리에서 갑자기 커진 소리만 남음 → 마지막 안전장치
        return np.clip(y, -1.0, 1.0)


def _wasapi_extra(dev):
    api = sd.query_hostapis(sd.query_devices(dev)["hostapi"])["name"]
    if "WASAPI" in api:
        try:
            return sd.WasapiSettings(auto_convert=True)
        except TypeError:
            pass
    return None


# ----------------------------------------------------------------------------
# 오디오 엔진
# ----------------------------------------------------------------------------
class AudioEngine:
    def __init__(self):
        self.effects = create_effects()
        self.stream = None
        self.sr = 48000
        self.out_latency = 0.0
        self.monitor = True
        self.monitor_vol = 1.0    # 내 목소리 듣기 볼륨 (송출·녹음에는 영향 없음)
        self.input_gain = 1.0
        self.master = 1.0
        self.in_peak = 0.0
        self.out_peak = 0.0
        self.writers = ()         # (믹스 writer, 목소리만 writer|None, 원본 writer|None)
        self.paused = False
        self.rec_frames = 0
        # MR
        self.mr = None            # (N, 2) float32, self.sr 기준
        self.mr_pos = 0
        self.mr_playing = False
        self.mr_ended = False
        self.mr_vol = 0.8
        self.sync_samples = 0     # 녹음·송출 시 MR 을 늦춰 목소리와 맞추는 양
        # 가상 마이크 (디스코드/게임으로 보내기)
        self.vmic = None          # Fifo
        self.vmic_stream = None
        self.vmic_with_mr = False
        # 합칠 때 쓰는 리미터 (헤드폰 / 녹음 / 송출)
        self.lim_out, self.lim_rec, self.lim_vm = MixLimiter(), MixLimiter(), MixLimiter()
        self.stats = Stats()      # 로그용 측정값
        # 끊김 진단용 횟수
        self.slow = 0             # 처리가 제시간에 끝나지 못함
        self.dev_glitch = 0       # 장치가 끊김을 알려옴 (마이크·헤드폰)
        self.vm_glitch = 0        # 장치가 끊김을 알려옴 (가상 케이블)
        self.count_from = 0.0     # 시작 직후의 불안정 구간은 세지 않음

    def reset_glitches(self):
        self.slow = self.dev_glitch = self.vm_glitch = 0
        vm = self.vmic
        if vm is not None:
            vm.gaps = vm.skips = 0
        self.count_from = time.perf_counter() + 1.0

    def _note(self, t0, frames, status):
        t1 = time.perf_counter()
        st = self.stats
        st.cb += 1
        st.busy += t1 - t0
        st.worst = max(st.worst, t1 - t0)
        if status:
            st.status[f"장치:{status}"] += 1
        if t0 < self.count_from:
            vm = self.vmic
            if vm is not None:
                vm.gaps = vm.skips = 0
            return
        if status:
            self.dev_glitch += 1
        if t1 - t0 > frames / self.sr:
            self.slow += 1

    @property
    def running(self):
        return self.stream is not None

    @staticmethod
    def _slice(data, start, frames):
        out = np.zeros((frames, 2), np.float32)
        s, e = max(start, 0), min(start + frames, len(data))
        if e > s:
            out[s - start:e - start] = data[s:e]
        return out

    # -- 오디오 처리 ------------------------------------------------------
    def _process(self, indata, frames):
        x = indata[:, 0].astype(np.float32) * self.input_gain
        raw = x
        for fx in self.effects:
            try:
                x = fx.run(x)
            except Exception as e:   # 효과 하나가 실패해도 그 효과만 건너뛰고 소리는 계속 내보냄
                self.stats.fail(f"효과 '{fx.name}' 처리", e)
                fx.reset()
        y = np.clip(x * self.master, -1.0, 1.0).astype(np.float32)

        st = self.stats
        st.peak("mic", indata)
        st.peak("voice", y)

        # MR 재생 블록
        data = self.mr
        playing = self.mr_playing and data is not None
        mr_out = None
        pos = self.mr_pos
        if playing:
            mr_out = self._slice(data, pos, frames) * self.mr_vol
            st.peak("mr", mr_out)
            self.mr_pos = pos + frames
            if self.mr_pos >= len(data):
                self.mr_playing = False
                self.mr_ended = True

        self.in_peak = max(self.in_peak, float(np.abs(raw).max()))
        self.out_peak = max(self.out_peak, float(np.abs(y).max()))

        # 헤드폰으로 들은 반주에 맞춰 부른 목소리는 (입력+출력 지연) 만큼 늦게 들어오므로
        # 녹음·송출에는 그만큼 이전 위치의 MR 을 섞는다. 켜져 있는 효과가 만드는 지연도 자동으로 더함.
        mr_sync = None
        if playing:
            fx_lat = 0
            for fx in self.effects:
                if fx.enabled:
                    try:
                        fx_lat += int(fx.latency())
                    except Exception:  # 지연 계산 실패가 소리 전체를 끊지 않도록
                        pass
            mr_sync = self._slice(data, pos - self.sync_samples - fx_lat, frames) * self.mr_vol

        w = self.writers
        if w and not self.paused:
            mix = np.repeat(y[:, None], 2, axis=1)
            if mr_sync is not None:
                mix += mr_sync
            w[0].push(self.lim_rec.process(mix, self.sr))
            if w[1] is not None:
                w[1].push(y.copy())
            if w[2] is not None:
                w[2].push(np.clip(raw, -1, 1).copy())
            self.rec_frames += frames
        vm = self.vmic
        if vm is not None:
            s = y
            if self.vmic_with_mr and mr_sync is not None:
                s = self.lim_vm.process(y + mr_sync.mean(axis=1), self.sr)
            vm.push(s)
            st.peak("send", s)
        return y, mr_out

    def _cb_duplex(self, indata, outdata, frames, time_info, status):
        t0 = time.perf_counter()
        try:
            y, mr_out = self._process(indata, frames)
            ch = outdata.shape[1]
            out = np.zeros((frames, ch), np.float32)
            if self.monitor:
                out += y[:, None] * self.monitor_vol
            if mr_out is not None:
                out += mr_out if ch == 2 else mr_out.mean(axis=1, keepdims=True)
            outdata[:] = self.lim_out.process(out, self.sr)
            self.stats.peak("phones", outdata)
        except Exception as e:  # 콜백에서 예외가 나면 스트림이 멈추므로 방어
            outdata.fill(0)
            self.stats.fail("소리 처리", e)
        self._note(t0, frames, status)

    def _cb_input(self, indata, frames, time_info, status):
        t0 = time.perf_counter()
        try:
            self._process(indata, frames)
        except Exception as e:
            self.stats.fail("소리 처리", e)
        self._note(t0, frames, status)

    # -- 시작/정지 ---------------------------------------------------------
    def start(self, in_dev, out_dev):
        self.stop()
        din = sd.query_devices(in_dev)
        sr = int(din["default_samplerate"])
        api = sd.query_hostapis(din["hostapi"])["name"]

        extra = None
        if "WASAPI" in api:
            try:
                extra = sd.WasapiSettings(auto_convert=True)
            except TypeError:
                extra = None

        if sr != self.sr:
            self.mr = None  # 샘플레이트가 바뀌면 MR 은 다시 디코딩해야 함
        self.sr = sr
        for fx in self.effects:
            fx.prepare(sr)

        if out_dev is None:
            self.stream = sd.InputStream(
                device=in_dev, samplerate=sr, blocksize=BLOCKSIZE, channels=1,
                dtype="float32", latency="low", callback=self._cb_input,
                extra_settings=extra)
        else:
            dout = sd.query_devices(out_dev)
            out_ch = max(1, min(2, dout["max_output_channels"]))
            self.stream = sd.Stream(
                device=(in_dev, out_dev), samplerate=sr, blocksize=BLOCKSIZE,
                channels=(1, out_ch), dtype="float32", latency="low",
                callback=self._cb_duplex,
                extra_settings=(extra, extra) if extra else None)
        self.reset_glitches()
        try:
            self.stream.start()
        except Exception:
            self.stream = None
            raise
        lat = self.stream.latency
        if isinstance(lat, (tuple, list)):
            self.out_latency = float(lat[1])
            total = float(sum(lat))
        else:
            self.out_latency = 0.0
            total = float(lat)
        total += BLOCKSIZE / sr
        log("오디오", f"시작: {api} · {sr} Hz · 마이크 '{din['name']}' · 헤드폰 "
                      f"'{'(출력 안 함)' if out_dev is None else dout['name']}' · 장치 지연 {self._lat_ms(self.stream)} ms")
        return sr, api, total

    @staticmethod
    def _lat_ms(st):
        try:
            v = st.latency
            return " / ".join(f"{x * 1000:.0f}" for x in (v if isinstance(v, (tuple, list)) else (v,)))
        except Exception:
            return "?"

    def start_vmic(self, dev):
        self.stop_vmic()
        fifo = Fifo(BLOCKSIZE * 16, BLOCKSIZE * 4)  # 평소 약 40ms 를 쌓아 두고 보냄
        info = sd.query_devices(dev)
        ch = max(1, min(2, info["max_output_channels"]))
        # 가상 케이블 쪽은 귀로 듣는 소리가 아니므로 지연보다 안정성을 우선
        lat = max(0.03, float(info.get("default_low_output_latency", 0.0)))

        def cb(outdata, frames, time_info, status):
            try:
                outdata[:] = fifo.pull(frames)[:, None]
            except Exception as e:  # 예외가 새어 나가면 송출이 아예 멈추므로 방어
                outdata.fill(0)
                self.stats.fail("가상 케이블", e)
            self.stats.vm_cb += 1
            if status:
                self.stats.status[f"가상 케이블:{status}"] += 1
                if time.perf_counter() > self.count_from:
                    self.vm_glitch += 1

        st = sd.OutputStream(device=dev, samplerate=self.sr, blocksize=BLOCKSIZE, channels=ch,
                             dtype="float32", latency=lat, callback=cb,
                             extra_settings=_wasapi_extra(dev))
        st.start()
        log("송출", f"시작: {info['name']} · {self.sr} Hz · {ch}채널 · 장치 지연 {self._lat_ms(st)} ms")
        self.vmic_stream = st
        self.vmic = fifo
        self.reset_glitches()

    def stop_vmic(self):
        self.vmic = None
        st, self.vmic_stream = self.vmic_stream, None
        if st is not None:
            try:
                st.stop()
                st.close()
            except Exception:
                pass

    def stop(self):
        self.stop_recording()
        self.stop_vmic()
        self.mr_playing = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            finally:
                self.stream = None

    # -- 녹음 --------------------------------------------------------------
    def start_recording(self, folder, save_voice, save_raw):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        main = WavWriter(folder / f"녹음_{stamp}.wav", self.sr, 2)
        voice = WavWriter(folder / f"녹음_{stamp}_목소리만.wav", self.sr) if save_voice else None
        raw = WavWriter(folder / f"녹음_{stamp}_원본.wav", self.sr) if save_raw else None
        self.rec_frames = 0
        self.paused = False
        self.writers = (main, voice, raw)
        return main.path

    def stop_recording(self):
        w = self.writers
        self.writers = ()
        for writer in w:
            if writer is not None:
                writer.close()
        return w[0].path if w else None

    @property
    def recording(self):
        return bool(self.writers)

    # 현재 헤드폰에서 들리는 MR 위치(초). 영상 동기화용.
    def mr_clock(self):
        if not self.mr_playing:
            return None
        return self.mr_pos / self.sr - self.out_latency


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------
ON_BG, OFF_BG = "#2e9e4f", "#d9d9d9"
ON_FG, OFF_FG = "white", "black"
TEXT_WIDGETS = (tk.Entry, ttk.Entry, ttk.Combobox, tk.Spinbox, ttk.Spinbox)


class App:
    def __init__(self, root):
        self.root = root
        self.engine = AudioEngine()
        self.folder = Path.home() / "Music" / "VoiceFX"
        self.fx_buttons = {}
        self.param_vars = {}
        self.fx_by_key = {fx.key: fx for fx in self.engine.effects}
        self.app_settings = load_app_settings()
        Tooltip.enabled = bool(self.app_settings.get("help", True))
        self.help_var = tk.BooleanVar(value=Tooltip.enabled)
        self._fx_busy = False          # 효과/프리셋 전환 중에는 다른 효과·프리셋을 못 누르게 함
        self.preset_btns = []
        self._texts = {}
        self.log_win = None
        self._log_state = {}
        self._log_hints = None
        self._log_errs = set()
        self._log_next = time.perf_counter() + 2
        self.disp_in = 0.0
        self.disp_out = 0.0

        # MR 상태
        self.mr_path = None
        self.mr_title = ""
        self.mr_has_video = False
        self.mr_key_loaded = 0
        self.mr_rec_together = False   # "MR+녹음" 으로 함께 시작했는지
        self.mr_paused_by_rec = False
        self.seek_dragging = False
        self.song_path = None          # 노래 키를 분석한 파일
        self.song_base = None          # 원래(키 조절 전) 노래 키: (으뜸음 0~11, 마이너 여부)
        self.song_note = ""            # 자동 분석 결과 설명
        self.jobs = queue.Queue()      # 백그라운드 작업 결과
        self.busy = False
        self.video = mrlib.VideoPlayer()
        self.video_win = None
        self.video_serial = -1

        root.title("보이스 이펙트 녹음기")
        root.minsize(1080, 560)
        sh = root.winfo_screenheight()
        root.geometry(f"1240x{min(900, sh - 90)}+20+10")
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build_device_bar()
        self._build_vmic()
        self._build_mr()
        self._build_presets()
        self._build_effects()
        self._build_bottom()
        self._bind_keys()
        self._add_tips()

        self.refresh_devices()
        self.root.after(30, self.tick)

    # -- 장치 선택 영역 ------------------------------------------------------
    def _build_device_bar(self):
        f = ttk.LabelFrame(self.root, text="오디오 장치")
        f.pack(fill="x", padx=8, pady=(8, 4))

        ttk.Label(f, text="드라이버").grid(row=0, column=0, padx=4, pady=4, sticky="w")
        self.api_cb = ttk.Combobox(f, state="readonly", width=22)
        self.api_cb.grid(row=0, column=1, padx=4, pady=4)
        self.api_cb.bind("<<ComboboxSelected>>", lambda e: self.fill_device_lists())

        ttk.Label(f, text="마이크(입력)").grid(row=0, column=2, padx=4, sticky="w")
        self.in_cb = ttk.Combobox(f, state="readonly", width=38)
        self.in_cb.grid(row=0, column=3, padx=4)

        ttk.Label(f, text="헤드폰(출력)").grid(row=1, column=2, padx=4, sticky="w")
        self.out_cb = ttk.Combobox(f, state="readonly", width=38)
        self.out_cb.grid(row=1, column=3, padx=4, pady=4)

        ttk.Button(f, text="새로고침", command=self.refresh_devices).grid(row=1, column=1, sticky="w", padx=4)

        self.start_btn = tk.Button(f, text="▶ 오디오 시작", width=14, bg="#3b6fd6", fg="white",
                                   font=("맑은 고딕", 10, "bold"), command=self.toggle_audio)
        self.start_btn.grid(row=0, column=4, rowspan=2, padx=10, pady=4, sticky="ns")

        self.status = ttk.Label(f, text="정지됨", foreground="gray")
        self.status.grid(row=0, column=5, rowspan=2, padx=6, sticky="w")

    # -- 가상 마이크 (디스코드/게임) -------------------------------------------
    def _build_vmic(self):
        f = ttk.LabelFrame(self.root, text="가상 마이크  (디스코드 · 게임 · 방송에 효과 목소리 보내기)")
        f.pack(fill="x", padx=8, pady=4)
        self.vmic_var = tk.BooleanVar(value=False)
        tk.Checkbutton(f, text="효과 목소리 내보내기", variable=self.vmic_var,
                       font=("맑은 고딕", 10, "bold"), command=self.toggle_vmic).pack(side="left", padx=4, pady=4)
        ttk.Label(f, text="보낼 장치").pack(side="left", padx=(8, 2))
        self.vmic_cb = ttk.Combobox(f, state="readonly", width=22)
        self.vmic_cb.pack(side="left")
        self.vmic_mr_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="MR도 같이 보내기", variable=self.vmic_mr_var,
                        command=lambda: setattr(self.engine, "vmic_with_mr", self.vmic_mr_var.get())
                        ).pack(side="left", padx=8)
        self.vmic_status = ttk.Label(f, text="", foreground="#555")
        self.vmic_status.pack(side="left", padx=4)
        ttk.Button(f, text="설정 방법", command=self.vmic_help).pack(side="right", padx=4)
        self.glitch_lbl = ttk.Label(f, text="", foreground="#555")
        self.glitch_lbl.pack(side="right", padx=4)
        self.glitch_lbl.bind("<Button-1>", lambda e: self.engine.reset_glitches())

    def vmic_help(self):
        if messagebox.askyesno(
                "가상 마이크 설정 방법",
                "1) VB-Audio Virtual Cable(무료)을 설치하고 PC를 재부팅합니다.\n"
                "2) 여기서 '보낼 장치'를 'CABLE Input' 으로 고르고 체크합니다.\n"
                "3) 디스코드: 설정 > 음성 및 비디오 > 입력 장치 = 'CABLE Output'\n"
                "   게임: 게임 설정의 마이크를 'CABLE Output' 으로 선택\n"
                "   (마이크 선택이 없는 게임은 Windows 소리 설정에서\n"
                "    'CABLE Output' 을 기본 입력 장치로 지정)\n"
                "4) 디스코드의 노이즈 억제 / 에코 제거는 꺼 주세요.\n"
                "   켜 두면 로봇·에코 같은 효과를 잡음으로 보고 지웁니다.\n\n"
                "VB-Audio 다운로드 페이지를 열까요?"):
            import webbrowser
            webbrowser.open("https://vb-audio.com/Cable/")

    def toggle_vmic(self):
        if not self.vmic_var.get():
            self.engine.stop_vmic()
            self.vmic_cb.config(state="readonly")
            self.vmic_status.config(text="꺼짐", foreground="#555")
            return
        if self.vmic_cb.current() < 0 or not self.vm_ids:
            self.vmic_var.set(False)
            self.vmic_help()
            return
        if not self.engine.running:
            self.vmic_status.config(text="오디오 시작 시 함께 켜집니다", foreground="#a60")
            return
        dev = self.vm_ids[self.vmic_cb.current()]
        try:
            self.engine.start_vmic(dev)
        except Exception as e:
            self.vmic_var.set(False)
            log.exception("오류", f"가상 마이크 시작 실패: 장치 {dev} '{self.vmic_cb.get()}'", e)
            messagebox.showerror("가상 마이크 실패",
                                 f"{e}\n\n드라이버를 'MME' 로 바꿔 보거나, 다른 장치를 선택해 보세요.")
            return
        self.vmic_cb.config(state="disabled")
        self.vmic_status.config(text="● 내보내는 중", foreground="#2e7d32")

    # -- MR (반주) 영역 -----------------------------------------------------
    def _build_mr(self):
        f = ttk.LabelFrame(self.root, text="MR / 반주  (유튜브 링크 또는 내 파일)")
        f.pack(fill="x", padx=8, pady=4)

        r0 = ttk.Frame(f)
        r0.pack(fill="x", padx=4, pady=(4, 2))
        ttk.Label(r0, text="유튜브 링크").pack(side="left")
        self.url_var = tk.StringVar()
        url = ttk.Entry(r0, textvariable=self.url_var, width=55)
        url.pack(side="left", padx=4)
        url.bind("<Return>", lambda e: (self.load_youtube(), self.root.focus_set()))
        self.yt_btn = ttk.Button(r0, text="불러오기", command=self.load_youtube)
        self.yt_btn.pack(side="left", padx=2)
        self.file_btn = ttk.Button(r0, text="내 파일 열기", command=self.load_file)
        self.file_btn.pack(side="left", padx=2)
        self.mr_status = ttk.Label(r0, text="MR 없음", foreground="#555")
        self.mr_status.pack(side="left", padx=8)

        r1 = ttk.Frame(f)
        r1.pack(fill="x", padx=4, pady=(2, 6))
        self.play_btn = ttk.Button(r1, text="▶ 재생 (F5)", width=12, command=self.mr_toggle_play)
        self.play_btn.pack(side="left")
        ttk.Button(r1, text="⏮ 처음으로 (F6)", command=self.mr_rewind).pack(side="left", padx=2)

        self.seek_var = tk.DoubleVar(value=0)
        self.seek = ttk.Scale(r1, from_=0, to=1, variable=self.seek_var, length=200)
        self.seek.pack(side="left", padx=6)
        self.seek.bind("<ButtonPress-1>", lambda e: setattr(self, "seek_dragging", True))
        self.seek.bind("<ButtonRelease-1>", self._on_seek_release)
        self.mr_time = ttk.Label(r1, text="00:00 / 00:00", font=("Consolas", 10))
        self.mr_time.pack(side="left")

        self.songkey_btn = ttk.Button(r1, text="오토튠에 적용", width=15, command=self.apply_song_key)
        self.songkey_btn.pack(side="right", padx=(2, 4))
        self.songkey_cb = ttk.Combobox(r1, width=14, state="disabled", values=SONG_KEYS)
        self.songkey_cb.pack(side="right", padx=2)
        self.songkey_cb.bind("<<ComboboxSelected>>", self._on_songkey_pick)
        ttk.Label(r1, text="노래 키:", font=("맑은 고딕", 10, "bold")).pack(side="right")
        self.songkey_lbl = ttk.Label(r1, text="", foreground="#555")
        self.songkey_lbl.pack(side="right", padx=6)

        r1 = ttk.Frame(f)   # 둘째 줄
        r1.pack(fill="x", padx=4, pady=(0, 6))

        ttk.Label(r1, text="  MR 볼륨").pack(side="left")
        self.mr_vol = tk.DoubleVar(value=80)
        self.mr_vol.trace_add("write", lambda *a: self._set_engine("mr_vol", self.mr_vol, 100))
        mv = ttk.Scale(r1, from_=0, to=150, variable=self.mr_vol, length=90)
        mv.pack(side="left")
        self.bind_wheel(mv, self.mr_vol, 0, 150, 5)

        ttk.Label(r1, text="  키").pack(side="left")
        self.key_var = tk.IntVar(value=0)
        ttk.Spinbox(r1, from_=-6, to=6, textvariable=self.key_var, width=3, state="readonly").pack(side="left")
        self.key_btn = ttk.Button(r1, text="적용", width=4, command=self.apply_key)
        self.key_btn.pack(side="left", padx=2)

        ttk.Label(r1, text="  싱크 보정(ms)").pack(side="left")
        self.sync_var = tk.IntVar(value=0)
        self.sync_var.trace_add("write", self._on_sync)
        sp = ttk.Spinbox(r1, from_=0, to=1000, increment=5, textvariable=self.sync_var, width=5)
        sp.pack(side="left")
        sp.bind("<Return>", lambda e: self.root.focus_set())
        self.bind_wheel(sp, self.sync_var, 0, 1000, 5)

        self.video_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r1, text="영상 보기", variable=self.video_var,
                        command=self._update_video_window).pack(side="left", padx=6)

        self.sing_btn = tk.Button(r1, text="🎤 MR + 녹음 시작 (F8)", bg="#8e24aa", fg="white",
                                  font=("맑은 고딕", 10, "bold"), command=self.sing)
        self.sing_btn.pack(side="right", padx=4)
        self.auto_stop_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r1, text="곡 끝나면 녹음 정지", variable=self.auto_stop_var).pack(side="right")

    # -- 프리셋 --------------------------------------------------------------
    def _build_presets(self):
        names = list(PRESETS)
        per_row = (len(names) + 1) // 2
        for r in range(2):
            f = ttk.Frame(self.root)
            f.pack(fill="x", padx=8, pady=(2, 0))
            ttk.Label(f, text="빠른 프리셋:" if r == 0 else "", width=10).pack(side="left", padx=(2, 2))
            for name in names[r * per_row:(r + 1) * per_row]:
                b = ttk.Button(f, text=name, command=lambda n=name: self.apply_preset(n))
                b.pack(side="left", padx=2)
                self.preset_btns.append(b)
                fx_names = ", ".join(self.fx_by_key[k].name for k in PRESETS[name][1])
                Tooltip(b, f"{PRESETS[name][0]}\n\n사용 효과: {fx_names}")
            if r == 0:
                hc = ttk.Checkbutton(f, text="도움말 (마우스 올리면 설명)", variable=self.help_var,
                                     command=self.toggle_help)
                hc.pack(side="right", padx=4)
                self.help_chk = hc
            else:
                self.all_off_btn = tk.Button(f, text="모든 효과 끄기 (Esc)", bg="#c94040", fg="white",
                                             command=self.all_off)
                self.all_off_btn.pack(side="right", padx=4)

        # 커스텀 프리셋 (오디오 장치 + 효과 + 볼륨 + 가상 마이크 설정 저장)
        c = ttk.Frame(self.root)
        c.pack(fill="x", padx=8, pady=(2, 2))
        ttk.Label(c, text="내 프리셋:").pack(side="left", padx=(2, 6))
        self.custom = self._load_custom()
        self.custom_btns = []
        for i in range(NUM_CUSTOM):
            b = tk.Button(c, width=11, command=lambda i=i: self.custom_click(i))
            b.pack(side="left", padx=2)
            b.bind("<Button-3>", lambda e, i=i: self.custom_menu(e, i))
            self.custom_btns.append(b)
            self._update_custom_btn(i)
        ttk.Label(c, text="우클릭: 저장·이름  ·  Ctrl+1~7",
                  foreground="#777").pack(side="left", padx=8)
        self._flash = ttk.Label(c, text="", foreground="#1565c0")
        self._flash.pack(side="left", padx=4)

    # -- 효과 카드 (탭) -------------------------------------------------------
    def _build_effects(self):
        box = ttk.LabelFrame(self.root, text="사운드 효과  (버튼 클릭 또는 [단축키]로 실시간 ON/OFF · "
                                             "슬라이더는 마우스 휠로 조절 · 위에서 아래 순서로 적용)")
        box.pack(fill="both", expand=True, padx=8, pady=4)
        self.fx_box = box
        self.active_lbl = ttk.Label(box, text="", foreground="#1565c0", anchor="w")
        self.active_lbl.pack(fill="x", padx=6, pady=(0, 2))
        nb = ttk.Notebook(box)
        nb.pack(fill="both", expand=True)
        self.notebook = nb
        self.tab_frames = []
        self.scrollers = []   # (canvas, scrollbar)

        for t, (title, keys) in enumerate(TABS):
            page = ttk.Frame(nb)
            nb.add(page, text=title)
            self.tab_frames.append((page, title, keys))
            hks = ", ".join(HOTKEYS[DISPLAY_ORDER.index(k)] for k in keys)
            ttk.Label(page, text=f"{TAB_DESC[title]}   ·   단축키 {hks}",
                      foreground="#666").pack(fill="x", padx=6, pady=(3, 1))
            area = ttk.Frame(page)
            area.pack(fill="both", expand=True)
            outer = self._scroll_area(area)
            cols = len(keys) if len(keys) <= 7 else 5
            for i, key in enumerate(keys):
                self._build_card(outer, self.fx_by_key[key]).grid(
                    row=i // cols, column=i % cols, padx=3, pady=3, sticky="nsew")
            for c in range(cols):
                outer.columnconfigure(c, weight=1, uniform="fx")

        def on_wheel(e):  # 슬라이더가 아닌 곳에서 휠 → 효과 영역 스크롤
            w = e.widget
            if isinstance(w, str):
                return
            for canvas, vsb in self.scrollers:
                if str(w).startswith(str(canvas)) and vsb.winfo_ismapped():
                    d = -1 if (getattr(e, "num", 0) == 4 or getattr(e, "delta", 0) > 0) else 1
                    canvas.yview_scroll(d, "units")
                    return
        self.root.bind("<MouseWheel>", on_wheel, add="+")
        self.root.bind("<Button-4>", on_wheel, add="+")
        self.root.bind("<Button-5>", on_wheel, add="+")
        self._refresh_summary()

    def _scroll_area(self, parent):
        """창이 작으면 세로 스크롤되는 영역."""
        canvas = tk.Canvas(parent, highlightthickness=0, borderwidth=0)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side="left", fill="both", expand=True)
        outer = ttk.Frame(canvas)
        win = canvas.create_window(0, 0, anchor="nw", window=outer)

        def on_inner(e):
            canvas.configure(scrollregion=canvas.bbox("all"))
            need = outer.winfo_reqheight() > canvas.winfo_height() > 1
            if need and not vsb.winfo_ismapped():
                vsb.pack(side="right", fill="y", before=canvas)
            elif not need and vsb.winfo_ismapped():
                vsb.pack_forget()
                canvas.yview_moveto(0)
        outer.bind("<Configure>", on_inner)
        canvas.bind("<Configure>", lambda e: (canvas.itemconfigure(win, width=e.width), on_inner(e)))
        self.scrollers.append((canvas, vsb))
        if not hasattr(self, "fx_canvas"):
            self.fx_canvas = canvas
        return outer

    def _build_card(self, parent, fx):
        card = ttk.Frame(parent, relief="groove", padding=3)
        hk = HOTKEYS[DISPLAY_ORDER.index(fx.key)]
        btn = tk.Button(card, text="", width=17, relief="raised", wraplength=150,
                        font=("맑은 고딕", 9, "bold"), command=lambda f=fx: self.toggle_fx(f))
        btn.pack(fill="x")
        btn.hotkey = hk
        self.fx_buttons[fx.key] = btn
        Tooltip(btn, f"{fx.name}   [단축키 {hk}]\n\n{fx.desc}")
        for p in fx.params:
            var = tk.DoubleVar(value=p.default)
            var.trace_add("write", lambda *a, f=fx, k=p.key, v=var: self._on_param(f, k, v))
            self.param_vars[(fx.key, p.key)] = var
            if p.choices:
                row = ttk.Frame(card)
                row.pack(fill="x", pady=(4, 2))
                lbl = ttk.Label(row, text=p.label)
                lbl.pack(side="left", padx=(2, 4))
                cb = ttk.Combobox(row, state="readonly", values=p.choices, width=14)
                cb.current(int(p.default))
                cb.pack(side="left", fill="x", expand=True)

                def on_sel(e, v=var, c=cb):
                    v.set(c.current())
                    self.root.focus_set()   # 단축키가 바로 동작하도록

                def on_var(*a, v=var, c=cb, n=len(p.choices)):
                    try:
                        i = min(n - 1, max(0, int(round(float(v.get())))))
                    except (tk.TclError, ValueError):
                        return
                    if c.current() != i:
                        c.current(i)
                cb.bind("<<ComboboxSelected>>", on_sel)
                var.trace_add("write", on_var)
                self.bind_wheel(cb, var, p.lo, p.hi, 1)
                for w in (lbl, cb):
                    Tooltip(w, f"{p.label}\n\n{p.desc}")
            else:
                sc = tk.Scale(card, label=p.label, from_=p.lo, to=p.hi, resolution=p.step,
                              orient="horizontal", variable=var, length=140, takefocus=0)
                sc.pack(fill="x")
                self.bind_wheel(sc, var, p.lo, p.hi, p.step)
                Tooltip(sc, f"{p.label}   (기본값 {p.default:g})\n\n{p.desc}")
        if fx.key == "autotune":
            self.at_lbl = ttk.Label(card, text="", foreground="#1565c0")
            self.at_lbl.pack(anchor="w", padx=2)
        self.update_fx_button(fx)
        return card

    def _refresh_summary(self):
        if not hasattr(self, "tab_frames"):
            return
        for page, title, keys in self.tab_frames:
            n = sum(self.fx_by_key[k].enabled for k in keys)
            self.notebook.tab(page, text=f" {title}  ({n}) " if n else f" {title} ")
        on = [fx.name for fx in self.engine.effects if fx.enabled]   # 처리 순서
        self.active_lbl.config(text="켜진 효과 (적용 순서): " + ("  →  ".join(on) if on else "없음"))

    # -- 도움말 말풍선 ---------------------------------------------------------
    def toggle_help(self):
        Tooltip.enabled = bool(self.help_var.get())
        self.app_settings["help"] = Tooltip.enabled
        save_app_settings(self.app_settings)
        self.status_flash("도움말 켜짐" if Tooltip.enabled else "도움말 꺼짐")

    def _add_tips(self):
        tips = [
            ("api_cb", "오디오 드라이버. 지연이 적은 'Windows WASAPI' 를 추천합니다.\n소리가 안 나면 MME 로 바꿔 보세요."),
            ("in_cb", "목소리를 받을 마이크."),
            ("out_cb", "내 목소리(모니터)와 MR 을 들을 장치. 울림(하울링)을 막으려면 헤드폰을 쓰세요."),
            ("start_btn", "마이크와 헤드폰을 연결해 효과 처리를 시작합니다.\n녹음·가상 마이크 전에 먼저 눌러야 합니다."),
            ("vmic_cb", "효과 목소리를 보낼 가상 장치. 보통 'CABLE Input (VB-Audio Virtual Cable)'.\n"
                        "디스코드·게임에서는 마이크를 'CABLE Output' 으로 고르세요."),
            ("glitch_lbl", "소리가 끊긴 횟수입니다. 클릭하면 0 으로 돌아갑니다.\n"
                           "송출: 가상 마이크로 보내는 소리가 모자라거나 넘침\n"
                           "장치: 마이크·헤드폰 장치에서 끊김 (드라이버를 바꿔 보세요)\n"
                           "처리: 효과 계산이 제시간에 못 끝남 (효과를 줄이거나 다른 프로그램을 닫아 보세요)"),
            ("songkey_cb", "지금 MR 의 키입니다. MR 을 불러오면 자동으로 분석하고, MR 키를 바꾸면 함께 바뀝니다.\n"
                           "자동 분석은 틀릴 수 있습니다. 정확한 키를 알면 직접 고르세요."),
            ("songkey_btn", "오토튠의 키와 음계를 이 노래에 맞춥니다. (오토튠을 켜지는 않습니다)\n"
                            "피치·성별 변환이 켜져 있으면 바뀌는 높이까지 계산합니다."),
            ("mon_scale", "내 귀에 들리는 내 목소리 크기만 줄이거나 키웁니다.\n"
                          "송출·녹음되는 목소리와 MR 크기는 바뀌지 않습니다."),
            ("log_btn", "문제가 생겼을 때 원인을 찾는 데 쓰는 기록을 보고, 원하는 곳에 저장합니다."),
            ("help_chk", "체크하면 버튼·슬라이더에 마우스를 올렸을 때 설명이 나옵니다."),
            ("all_off_btn", "켜져 있는 모든 효과를 끕니다. (슬라이더 값은 그대로)"),
            ("sing_btn", "MR 을 처음부터 재생하면서 동시에 녹음을 시작합니다."),
            ("rec_btn", "녹음 시작 / 정지. 효과가 적용된 목소리(+MR)가 WAV 파일로 저장됩니다."),
            ("pause_btn", "녹음을 잠시 멈춥니다. 다시 누르면 이어서 녹음합니다."),
        ]
        for attr, text in tips:
            w = getattr(self, attr, None)
            if w is not None:
                Tooltip(w, text)
        for b in getattr(self, "custom_btns", []):
            Tooltip(b, "내 프리셋: 클릭하면 불러오기 (Ctrl+숫자)\n우클릭: 현재 설정 저장 · 이름 바꾸기 · 지우기\n"
                       "오디오 장치·효과·볼륨·가상 마이크 설정을 모두 저장합니다.")

    # -- 하단: 레벨, 볼륨, 녹음 ----------------------------------------------
    def _build_bottom(self):
        f = ttk.LabelFrame(self.root, text="녹음")
        f.pack(fill="x", padx=8, pady=(4, 8), side="bottom", before=self.fx_box)

        meters = ttk.Frame(f)
        meters.grid(row=0, column=0, rowspan=2, padx=6, pady=4, sticky="w")
        ttk.Label(meters, text="입력").grid(row=0, column=0, sticky="w")
        self.in_meter = tk.Canvas(meters, width=180, height=14, bg="#222", highlightthickness=0)
        self.in_meter.grid(row=0, column=1, padx=4, pady=2)
        ttk.Label(meters, text="목소리").grid(row=1, column=0, sticky="w")
        self.out_meter = tk.Canvas(meters, width=180, height=14, bg="#222", highlightthickness=0)
        self.out_meter.grid(row=1, column=1, padx=4, pady=2)
        self.log_btn = ttk.Button(meters, text="로그 보기 / 저장", command=self.open_log)
        self.log_btn.grid(row=2, column=1, padx=4, pady=(6, 0), sticky="w")

        vols = ttk.Frame(f)
        vols.grid(row=0, column=1, rowspan=2, padx=6)
        self.in_gain = tk.DoubleVar(value=100)
        self.master = tk.DoubleVar(value=100)
        self.in_gain.trace_add("write", lambda *a: self._set_engine("input_gain", self.in_gain, 100))
        self.master.trace_add("write", lambda *a: self._set_engine("master", self.master, 100))
        g = tk.Scale(vols, label="마이크 증폭 (%)", from_=0, to=400, orient="horizontal",
                     variable=self.in_gain, length=112, takefocus=0)
        g.grid(row=0, column=0)
        self.bind_wheel(g, self.in_gain, 0, 400, 5)
        m = tk.Scale(vols, label="목소리 볼륨 (%)", from_=0, to=200, orient="horizontal",
                     variable=self.master, length=112, takefocus=0)
        m.grid(row=0, column=1)
        self.bind_wheel(m, self.master, 0, 200, 5)
        self.mon_vol = tk.DoubleVar(value=100)
        self.mon_vol.trace_add("write", lambda *a: self._set_engine("monitor_vol", self.mon_vol, 100))
        self.mon_scale = tk.Scale(vols, label="듣기 볼륨 (%)", from_=0, to=200, orient="horizontal",
                                  variable=self.mon_vol, length=112, takefocus=0)
        self.mon_scale.grid(row=1, column=0)
        self.bind_wheel(self.mon_scale, self.mon_vol, 0, 200, 5)

        opts = ttk.Frame(f)
        opts.grid(row=0, column=2, rowspan=2, padx=6, sticky="w")
        self.monitor_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="내 목소리 듣기 (헤드폰 권장)", variable=self.monitor_var,
                        command=lambda: setattr(self.engine, "monitor", self.monitor_var.get())).pack(anchor="w")
        self.voice_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="목소리만 따로 저장 (MR 제외)", variable=self.voice_var).pack(anchor="w")
        self.raw_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="효과 없는 원본도 저장", variable=self.raw_var).pack(anchor="w")
        self.folder_lbl = ttk.Label(opts, text="", foreground="#555")
        self.folder_lbl.pack(anchor="w")
        fb = ttk.Frame(opts)
        fb.pack(anchor="w")
        ttk.Button(fb, text="저장 폴더 변경", command=self.choose_folder).pack(side="left")
        ttk.Button(fb, text="폴더 열기", command=self.open_folder).pack(side="left", padx=4)
        self._update_folder_label()

        rec = ttk.Frame(f)
        rec.grid(row=0, column=3, rowspan=2, padx=10, sticky="e")
        f.columnconfigure(3, weight=1)
        self.rec_btn = tk.Button(rec, text="● 녹음 (F9)", width=13, bg="#d33", fg="white",
                                 font=("맑은 고딕", 12, "bold"), command=self.toggle_record)
        self.rec_btn.grid(row=0, column=0, padx=3)
        self.pause_btn = tk.Button(rec, text="❚❚ 일시정지 (F10)", width=15, state="disabled",
                                   command=self.toggle_pause)
        self.pause_btn.grid(row=0, column=1, padx=3)
        self.time_lbl = ttk.Label(rec, text="00:00:00", font=("Consolas", 18, "bold"))
        self.time_lbl.grid(row=1, column=0, columnspan=2)
        self.file_lbl = ttk.Label(rec, text="", foreground="#555")
        self.file_lbl.grid(row=2, column=0, columnspan=2)

    def _bind_keys(self):
        # 입력칸이 아닌 곳을 클릭하면 키보드 포커스를 창으로 돌려 단축키가 항상 동작하게 함
        self.root.bind_all("<Button-1>", self._release_focus, add="+")
        self.root.bind("<Key>", self.on_key)
        self.root.bind("<Escape>", lambda e: self.all_off())
        self.root.bind("<F5>", lambda e: self.mr_toggle_play())
        self.root.bind("<F6>", lambda e: self.mr_rewind())
        self.root.bind("<F8>", lambda e: self.sing())
        self.root.bind("<F9>", lambda e: self.toggle_record())
        self.root.bind("<F10>", lambda e: self.toggle_pause())

    # -- 장치 목록 -----------------------------------------------------------
    def refresh_devices(self):
        if self.engine.running:
            messagebox.showinfo("안내", "오디오를 정지한 뒤 새로고침하세요.")
            return
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass
        self.apis = sd.query_hostapis()
        names = [a["name"] for a in self.apis]
        self.api_cb["values"] = names
        # 지연이 가장 짧은 WASAPI 우선, 없으면 첫 번째
        pick = next((i for i, n in enumerate(names) if "WASAPI" in n), 0)
        self.api_cb.current(pick)
        self.fill_device_lists()
        try:
            devs = sd.query_devices()
            rows = [f"{i:3d} {self.apis[d['hostapi']]['name']} | {d['name']} | 입력 {d['max_input_channels']} "
                    f"출력 {d['max_output_channels']} | {d['default_samplerate']:.0f} Hz"
                    for i, d in enumerate(devs)]
            log("장치", "목록\n" + "\n".join(rows))
        except Exception as e:
            log.exception("오류", "장치 목록 기록 실패", e)

    def fill_device_lists(self):
        api = self.apis[self.api_cb.current()]
        devs = sd.query_devices()
        self.in_ids = [i for i in api["devices"] if devs[i]["max_input_channels"] > 0]
        self.out_ids = [i for i in api["devices"] if devs[i]["max_output_channels"] > 0]
        self.in_cb["values"] = [devs[i]["name"] for i in self.in_ids]
        self.out_cb["values"] = ["(출력 안 함)"] + [devs[i]["name"] for i in self.out_ids]

        d_in = api.get("default_input_device", -1)
        d_out = api.get("default_output_device", -1)
        if self.in_ids:
            self.in_cb.current(self.in_ids.index(d_in) if d_in in self.in_ids else 0)
        else:
            self.in_cb.set("")
        if self.out_ids:
            self.out_cb.current(self.out_ids.index(d_out) + 1 if d_out in self.out_ids else 1)
        else:
            self.out_cb.current(0)

        # 가상 마이크 후보: 가상 케이블로 보이는 장치를 앞에
        keys = ("cable input", "voicemeeter", "virtual", "vb-audio")
        virt = [i for i in self.out_ids if any(k in devs[i]["name"].lower() for k in keys)]
        # 새 VB-Cable 에는 이름이 비슷한 "CABLE In 16ch" 도 있으므로 "CABLE Input" 을 항상 먼저
        virt.sort(key=lambda i: "cable input" not in devs[i]["name"].lower())
        self.vm_ids = virt + [i for i in self.out_ids if i not in virt]
        self.vmic_cb["values"] = [devs[i]["name"] for i in self.vm_ids]
        if virt:
            self.vmic_cb.current(0)
            self.vmic_status.config(text="", foreground="#555")
        else:
            self.vmic_cb.set("")
            self.vmic_status.config(text="가상 케이블 없음 → [설정 방법] 참고", foreground="#a60")

    # -- 오디오 시작/정지 ------------------------------------------------------
    def toggle_audio(self):
        if self.engine.running:
            if self.engine.recording:
                self.toggle_record()
            self.engine.stop()
            log("오디오", "정지")
            self.video.stop()
            self.vmic_cb.config(state="readonly")
            if self.vmic_var.get():
                self.vmic_status.config(text="오디오 시작 시 함께 켜집니다", foreground="#a60")
            self.start_btn.config(text="▶ 오디오 시작", bg="#3b6fd6")
            self.status.config(text="정지됨", foreground="gray")
            self._set_device_widgets("readonly")
            return
        if not self.in_ids or self.in_cb.current() < 0:
            messagebox.showerror("오류", "입력(마이크) 장치가 없습니다.")
            return
        in_dev = self.in_ids[self.in_cb.current()]
        oi = self.out_cb.current()
        out_dev = None if oi <= 0 else self.out_ids[oi - 1]
        try:
            sr, api, total_lat = self.engine.start(in_dev, out_dev)
        except Exception as e:
            log.exception("오류", f"오디오 시작 실패: {self.api_cb.get()} · 마이크 '{self.in_cb.get()}' · "
                                  f"헤드폰 '{self.out_cb.get()}'", e)
            messagebox.showerror(
                "오디오 시작 실패",
                f"{e}\n\n해결 방법:\n"
                "• 드라이버를 'MME' 또는 'Windows DirectSound' 로 바꿔 보세요.\n"
                "• 입력/출력 장치의 샘플레이트(소리 설정 > 장치 속성 > 고급)를 같게 맞춰 보세요.\n"
                "• Windows 설정 > 개인정보 > 마이크 에서 앱의 마이크 접근을 허용했는지 확인하세요.")
            return
        self.sync_var.set(int(round(total_lat * 1000)))
        self.start_btn.config(text="■ 오디오 정지", bg="#555")
        self.status.config(text=f"실행 중  {sr} Hz · {api} · 지연 약 {total_lat * 1000:.0f} ms",
                           foreground="#2e7d32")
        self._set_device_widgets("disabled")
        if self.vmic_var.get():
            self.toggle_vmic()
        # 샘플레이트가 바뀌었으면 MR 다시 디코딩
        if self.mr_path and self.engine.mr is None:
            self._start_decode(self.mr_path, self.mr_title, self.mr_key_loaded)

    def _set_device_widgets(self, state):
        for cb in (self.api_cb, self.in_cb, self.out_cb):
            cb.config(state=state)

    # -- MR 불러오기 ---------------------------------------------------------
    def _set_busy(self, busy, msg=None):
        self.busy = busy
        st = "disabled" if busy else "normal"
        for b in (self.yt_btn, self.file_btn, self.key_btn):
            b.config(state=st)
        if msg:
            self.mr_status.config(text=msg)

    def load_youtube(self):
        url = self.url_var.get().strip()
        if not url or self.busy:
            return
        self._mr_stop_all()
        self._set_busy(True, "유튜브 정보 가져오는 중...")
        folder = self.folder / "MR"

        def work():
            try:
                path, title = mrlib.download_youtube(
                    url, folder, on_progress=lambda m: self.jobs.put(("status", m)))
                self.jobs.put(("downloaded", path, title))
            except Exception as e:
                self.jobs.put(("error", "유튜브 다운로드 실패", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def load_file(self):
        if self.busy:
            return
        p = filedialog.askopenfilename(
            title="MR 파일 선택",
            filetypes=[("오디오/영상", "*.mp3 *.wav *.m4a *.flac *.ogg *.mp4 *.mkv *.webm *.avi *.mov"),
                       ("모든 파일", "*.*")])
        if p:
            self._mr_stop_all()
            self._start_decode(p, Path(p).stem, 0)

    def apply_key(self):
        if self.mr_path and not self.busy:
            was_pos = self.engine.mr_pos / self.engine.sr
            self._mr_stop_all()
            self._start_decode(self.mr_path, self.mr_title, int(self.key_var.get()), resume_at=was_pos)

    def _start_decode(self, path, title, key, resume_at=0.0):
        self._set_busy(True, "MR 읽는 중...")
        sr = self.engine.sr

        def work():
            try:
                data = mrlib.decode_audio(path, sr, key)
                video = mrlib.has_video(path)
                peak = max(float(np.abs(data[i:i + sr]).max()) for i in range(0, len(data), sr))
                self.jobs.put(("decoded", path, title, key, sr, data, video, resume_at, peak))
            except Exception as e:
                self.jobs.put(("error", "MR 불러오기 실패", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _handle_job(self, job):
        kind = job[0]
        if kind == "status":
            self.mr_status.config(text=job[1])
        elif kind == "downloaded":
            log("MR", "다운로드 완료")
            self._start_decode(job[1], job[2], int(self.key_var.get()))
        elif kind == "decoded":
            _, path, title, key, sr, data, video, resume_at, peak = job
            self._set_busy(False)
            if sr != self.engine.sr:  # 디코딩 중에 장치가 바뀐 경우
                self._start_decode(path, title, key, resume_at)
                return
            linked = path == self.song_path and self._songkey_linked()
            self.mr_path, self.mr_title, self.mr_key_loaded = path, title, key
            if path != self.song_path:
                self._analyze_song_key(path, key, sr, data)
            elif linked:            # 노래 키에 맞춰 둔 오토튠은 MR 키를 바꾸면 함께 따라감
                self.apply_song_key()
            self._show_song_key()
            self.mr_has_video = video
            self.engine.mr = data
            log("MR", f"준비됨: 길이 {fmt_time(len(data) / sr)} · {sr} Hz · 키 {key:+d} · "
                      f"최대 음량 {db(peak):.1f} dB · 영상 {'있음' if video else '없음'}")
            self.engine.mr_pos = int(min(resume_at, len(data) / sr) * sr)
            self.seek.config(to=max(1.0, len(data) / sr))
            k = f"  (키 {key:+d})" if key else ""
            self.mr_status.config(text=f"♪ {title}{k}")
            self._update_video_window()
            self._restart_video()
        elif kind == "songkey":
            _, path, key, res = job
            if path == self.song_path and self.song_base is None:     # 그 사이 직접 고르지 않았으면
                if res is None:
                    self.song_note = "못 찾음 (직접 선택)"
                    log("MR", "노래 키 분석: 찾지 못함")
                else:
                    tonic, minor, conf = res
                    self.song_base = ((tonic - key) % 12, bool(minor))
                    self.song_note = "자동 분석" if conf > 0.5 else "자동 분석 (불확실)"
                    log("MR", f"노래 키 분석: 원래 {song_key_name(*self.song_base)} · 확실도 {conf:.2f}")
                self._show_song_key()
        elif kind == "error":
            self._set_busy(False, "MR 없음" if self.engine.mr is None else None)
            if self.engine.mr is not None:
                self.mr_status.config(text=f"♪ {self.mr_title}")
            log("오류", f"{job[1]}: {job[2][-800:]}")
            messagebox.showerror(job[1], job[2][-800:])

    # -- 노래 키 -------------------------------------------------------------
    def _analyze_song_key(self, path, key, sr, data):
        self.song_path, self.song_base, self.song_note = path, None, "키 분석 중..."

        def work():
            try:
                res = mrlib.analyze_key(data, sr)
            except Exception as e:
                log("오류", f"노래 키 분석 실패: {e!r}")
                res = None
            self.jobs.put(("songkey", path, key, res))
        threading.Thread(target=work, daemon=True).start()

    def _song_key(self):
        """지금 MR 의 키 (키 조절 반영). 모르면 None."""
        if self.song_base is None:
            return None
        return (self.song_base[0] + self.mr_key_loaded) % 12, self.song_base[1]

    def _show_song_key(self):
        k = self._song_key()
        self.songkey_cb.config(state="readonly" if self.song_path else "disabled")
        self.songkey_cb.set(song_key_name(*k) if k else "")

    def _on_songkey_pick(self, _e=None):
        i = self.songkey_cb.current()
        if i >= 0:
            linked = self._songkey_linked()
            self.song_base = ((i % 12 - self.mr_key_loaded) % 12, i >= 12)
            self.song_note = "직접 선택"
            log("MR", f"노래 키 직접 선택: {SONG_KEYS[i]}")
            if linked:
                self.apply_song_key()
        self.songkey_cb.selection_clear()
        self.root.focus_set()

    def _songkey_target(self):
        """노래 키에 맞는 오토튠 (키, 음계). 오토튠 뒤에서 목소리 높이를 바꾸는 효과만큼 빼 줌."""
        k = self._song_key()
        if k is None:
            return None
        shift = sum(self.fx_by_key[n].v("semitones") for n in ("pitch", "gender") if self.fx_by_key[n].enabled)
        sc = int(self.param_vars[("autotune", "scale")].get())
        pair = {3: (3, 4), 4: (3, 4), 5: (5, 6), 6: (5, 6)}.get(sc, (0, 1))   # 5음·3음 음계는 종류 유지
        return int(k[0] - round(shift)) % 12, pair[k[1]]

    def _songkey_linked(self):
        return self._songkey_target() == tuple(
            int(self.param_vars[("autotune", n)].get()) for n in ("key", "scale"))

    def apply_song_key(self):
        t = self._songkey_target()
        if t:
            self.param_vars[("autotune", "key")].set(t[0])
            self.param_vars[("autotune", "scale")].set(t[1])
            log("MR", f"오토튠을 노래 키에 맞춤: {NOTE_NAMES[t[0]]} · {SCALES[t[1]]}")

    def _songkey_tick(self):
        text, k = self.song_note, self._song_key()
        want = int(self.key_var.get())
        if k and want != self.mr_key_loaded and not self.busy:
            text = "적용 시 → " + song_key_name((self.song_base[0] + want) % 12, k[1]).split(" (")[0]
        self._set_text(self.songkey_lbl, text)
        self._set_text(self.songkey_btn, "✓ 오토튠 맞춤" if k and self._songkey_linked() else "오토튠에 적용",
                       state="normal" if k else "disabled")

    # -- MR 재생 조작 --------------------------------------------------------
    def _mr_ready(self):
        if self.engine.mr is None:
            messagebox.showinfo("안내", "먼저 MR 을 불러오세요.")
            return False
        if not self.engine.running:
            messagebox.showinfo("안내", "먼저 [▶ 오디오 시작]을 눌러 주세요.")
            return False
        return True

    def mr_toggle_play(self):
        if not self._mr_ready():
            return
        e = self.engine
        if e.mr_playing:
            e.mr_playing = False
        else:
            if e.mr_pos >= len(e.mr):
                e.mr_pos = 0
                self._restart_video()
            e.mr_ended = False
            e.mr_playing = True

    def mr_rewind(self):
        self.engine.mr_pos = 0
        self._restart_video()

    def _mr_stop_all(self):
        self.engine.mr_playing = False
        self.video.stop()

    def _on_seek_release(self, event):
        self.seek_dragging = False
        if self.engine.mr is not None:
            self.engine.mr_pos = int(self.seek_var.get() * self.engine.sr)
            self._restart_video()

    def _on_sync(self, *a):
        try:
            ms = int(self.sync_var.get())
        except (tk.TclError, ValueError):
            return
        self.engine.sync_samples = int(ms * self.engine.sr / 1000)

    def sing(self):
        """MR 을 처음부터 재생하면서 동시에 녹음 시작 (녹음 중이면 둘 다 정지)."""
        if self.engine.recording:
            self.toggle_record()
            return
        if not self._mr_ready():
            return
        self.engine.mr_playing = False
        self.engine.mr_pos = 0
        self._restart_video()
        if not self._begin_recording():
            return
        self.mr_rec_together = True
        self.engine.mr_ended = False
        self.engine.mr_playing = True

    # -- 영상 창 ------------------------------------------------------------
    def _update_video_window(self):
        want = self.video_var.get() and self.mr_has_video and self.engine.mr is not None
        if want and self.video_win is None:
            from PIL import Image, ImageTk  # noqa: F401  (지연 로딩)
            self.video_win = tk.Toplevel(self.root)
            self.video_win.title("MR 영상")
            self.video_win.protocol("WM_DELETE_WINDOW", lambda: (self.video_var.set(False),
                                                                 self._update_video_window()))
            self.video_label = tk.Label(self.video_win, bg="black",
                                        width=mrlib.VideoPlayer.W, height=mrlib.VideoPlayer.H)
            self.video_label.pack(fill="both", expand=True)
            disable_ime(self.video_win)
            self.video_win.bind("<Key>", self.on_key)
            for k, fn in (("<F5>", self.mr_toggle_play), ("<F6>", self.mr_rewind),
                          ("<F8>", self.sing), ("<F9>", self.toggle_record),
                          ("<F10>", self.toggle_pause), ("<Escape>", self.all_off)):
                self.video_win.bind(k, lambda e, f=fn: f())
            self.video_serial = -1
            self._restart_video()
        elif not want and self.video_win is not None:
            self.video.stop()
            self.video_win.destroy()
            self.video_win = None

    def _restart_video(self):
        if self.video_win is None or not self.mr_path:
            self.video.stop()
            return
        t0 = self.engine.mr_pos / self.engine.sr
        self.video.start(self.mr_path, t0, self.engine.mr_clock)

    def _draw_video(self):
        if self.video_win is None or self.video.latest is None:
            return
        if self.video.serial == self.video_serial:
            return
        from PIL import Image, ImageTk
        self.video_serial = self.video.serial
        img = Image.frombytes("RGB", (mrlib.VideoPlayer.W, mrlib.VideoPlayer.H), self.video.latest)
        ww, wh = self.video_label.winfo_width(), self.video_label.winfo_height()
        if ww > 50 and wh > 50 and (ww, wh) != img.size:
            s = min(ww / img.width, wh / img.height)
            img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))))
        self._photo = ImageTk.PhotoImage(img)
        self.video_label.config(image=self._photo)

    # -- 효과 조작 -----------------------------------------------------------
    def _fx_begin(self):
        """효과/프리셋 전환 시작. 이미 전환 중이면 False (누른 것을 무시)."""
        if self._fx_busy:
            return False
        self._fx_busy = True
        self._fx_lock("disabled")
        return True

    def _fx_lock(self, state):
        for b in (*self.fx_buttons.values(), *self.preset_btns, *self.custom_btns, self.all_off_btn):
            b.config(state=state)

    def _fx_end(self):
        """바뀐 효과가 실제 소리에 모두 반영되면 잠금을 푼다."""
        t0, ready = time.perf_counter(), None

        def poll():
            nonlocal ready
            now, e = time.perf_counter(), self.engine
            if e.running and now - t0 < 1.5:      # 장치가 멈춰 있어도 1.5초 뒤에는 풀림
                if ready is None and all(fx._mix == (1.0 if fx.enabled else 0.0) for fx in e.effects):
                    # 전환된 소리가 효과 지연과 출력 버퍼를 지나 귀에 들릴 때까지
                    lat = sum(fx.latency() for fx in e.effects if fx.enabled) / e.sr
                    ready = now + lat + min(0.3, max(0.0, e.out_latency))
                if ready is None or now < ready:
                    self.root.after(15, poll)
                    return
            self._fx_busy = False
            self._fx_lock("normal")
        poll()

    def toggle_fx(self, fx):
        if not self._fx_begin():
            return
        fx.enabled = not fx.enabled
        self.update_fx_button(fx)
        self._fx_end()

    def update_fx_button(self, fx):
        btn = self.fx_buttons[fx.key]
        state = "ON" if fx.enabled else "OFF"
        btn.config(text=f"[{btn.hotkey}] {fx.name}   {state}",
                   bg=ON_BG if fx.enabled else OFF_BG,
                   fg=ON_FG if fx.enabled else OFF_FG,
                   activebackground=ON_BG if fx.enabled else OFF_BG,
                   relief="sunken" if fx.enabled else "raised")
        self._refresh_summary()

    def _on_param(self, fx, key, var):
        try:
            fx.values[key] = float(var.get())
        except tk.TclError:
            pass

    def all_off(self):
        if not self._fx_begin():
            return
        for fx in self.engine.effects:
            fx.enabled = False
            self.update_fx_button(fx)
        self._fx_end()

    def apply_preset(self, name):
        if not self._fx_begin():
            return
        preset = PRESETS[name][1]
        for fx in self.engine.effects:
            if fx.key in preset:
                vals = {p.key: p.default for p in fx.params}   # 기본값에서 시작
                vals.update(preset[fx.key])
                for k, v in vals.items():
                    self.param_vars[(fx.key, k)].set(v)
                fx.enabled = True
            else:
                fx.enabled = False
            self.update_fx_button(fx)
        self.status_flash(f"빠른 프리셋: {name}")
        self._fx_end()

    @staticmethod
    def _is_typing(w):
        """글자를 입력할 수 있는 칸인지 (읽기 전용 콤보박스 등은 제외)."""
        if not isinstance(w, TEXT_WIDGETS):
            return False
        try:
            return str(w.cget("state")) == "normal" and not isinstance(w, ttk.Combobox)
        except tk.TclError:
            return False

    def _release_focus(self, event):
        w = event.widget
        # 입력칸/콤보박스/스핀박스는 그대로 두고, 그 외(버튼·슬라이더·빈 곳)를 누르면 포커스 해제
        if isinstance(w, str) or isinstance(w, TEXT_WIDGETS):
            return
        try:
            w.winfo_toplevel().focus_set()
        except Exception:
            pass

    def on_key(self, event):
        if self._is_typing(event.widget):  # 입력칸에 글자를 치는 중에는 무시
            return
        ch = key_of(event)
        if not ch:
            return
        if event.state & 0x0004:  # Ctrl + 숫자 → 내 프리셋 불러오기
            if ch.isdigit() and 1 <= int(ch) <= NUM_CUSTOM:
                self.custom_click(int(ch) - 1)
            return
        if ch in HOTKEYS and not (event.state & 0x20000):   # Alt 조합 제외
            self.toggle_fx(self.fx_by_key[DISPLAY_ORDER[HOTKEYS.index(ch)]])
            return "break"

    # -- 마우스 휠로 슬라이더 조절 ------------------------------------------------
    def bind_wheel(self, widget, var, lo, hi, step):
        """휠 한 칸 = step, Shift+휠 = step x 10"""
        def on_wheel(e):
            if getattr(e, "num", 0) == 4 or getattr(e, "delta", 0) > 0:
                d = 1
            elif getattr(e, "num", 0) == 5 or getattr(e, "delta", 0) < 0:
                d = -1
            else:
                return "break"
            if e.state & 0x0001:
                d *= 10
            try:
                cur = float(var.get())
            except (tk.TclError, ValueError):
                cur = lo
            v = round(round((cur + d * step) / step) * step, 4)
            v = min(hi, max(lo, v))
            var.set(int(v) if isinstance(var, tk.IntVar) else v)
            return "break"
        widget.bind("<MouseWheel>", on_wheel)
        widget.bind("<Button-4>", on_wheel)
        widget.bind("<Button-5>", on_wheel)

    def _set_engine(self, attr, var, div):
        try:
            setattr(self.engine, attr, float(var.get()) / div)
        except (tk.TclError, ValueError):
            pass

    # -- 커스텀 프리셋 -----------------------------------------------------------
    def _custom_path(self):
        return settings_dir() / "custom_presets.json"

    def _load_custom(self):
        slots = [{"name": f"프리셋 {i + 1}", "data": None} for i in range(NUM_CUSTOM)]
        try:
            saved = json.loads(self._custom_path().read_text(encoding="utf-8"))
            for i, item in enumerate(saved[:NUM_CUSTOM]):
                slots[i]["name"] = str(item.get("name") or slots[i]["name"])
                slots[i]["data"] = item.get("data")
        except Exception:
            pass
        return slots

    def _save_custom(self):
        p = self._custom_path()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.custom, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    def _update_custom_btn(self, i):
        slot, b = self.custom[i], self.custom_btns[i]
        if slot["data"]:
            b.config(text=f"{i + 1}. {slot['name']}", bg="#cfe3ff", fg="black")
        else:
            b.config(text=f"{i + 1}. (비어 있음)", bg="#eeeeee", fg="#888")

    def custom_click(self, i):
        if self._fx_busy:
            return
        if self.custom[i]["data"]:
            self.apply_settings(self.custom[i]["data"], self.custom[i]["name"])
        elif messagebox.askyesno("내 프리셋", f"{i + 1}번 칸이 비어 있습니다.\n현재 설정을 저장할까요?"):
            self.custom_save(i)

    def custom_menu(self, event, i):
        m = tk.Menu(self.root, tearoff=0)
        m.add_command(label="현재 설정을 여기에 저장", command=lambda: self.custom_save(i))
        m.add_command(label="이름 변경", command=lambda: self.custom_rename(i))
        if self.custom[i]["data"]:
            m.add_command(label="불러오기", command=lambda: self.custom_click(i))
            m.add_separator()
            m.add_command(label="비우기", command=lambda: self.custom_clear(i))
        m.tk_popup(event.x_root, event.y_root)

    def custom_save(self, i):
        slot = self.custom[i]
        if slot["data"] and not messagebox.askyesno(
                "덮어쓰기", f"'{slot['name']}' 에 현재 설정을 덮어쓸까요?"):
            return
        if not slot["data"]:
            name = simpledialog.askstring("프리셋 이름", "이름을 입력하세요:",
                                          initialvalue=slot["name"], parent=self.root)
            if name is None:
                return
            slot["name"] = name.strip()[:20] or slot["name"]
        slot["data"] = self.capture_settings()
        self._save_custom()
        self._update_custom_btn(i)
        self.root.focus_set()

    def custom_rename(self, i):
        slot = self.custom[i]
        name = simpledialog.askstring("이름 변경", "새 이름 (최대 20자):",
                                      initialvalue=slot["name"], parent=self.root)
        if name and name.strip():
            slot["name"] = name.strip()[:20]
            self._save_custom()
            self._update_custom_btn(i)
        self.root.focus_set()

    def custom_clear(self, i):
        if messagebox.askyesno("비우기", f"'{self.custom[i]['name']}' 프리셋을 지울까요?"):
            self.custom[i] = {"name": f"프리셋 {i + 1}", "data": None}
            self._save_custom()
            self._update_custom_btn(i)

    def capture_settings(self):
        return {
            "api": self.api_cb.get(), "input": self.in_cb.get(), "output": self.out_cb.get(),
            "vmic": bool(self.vmic_var.get()), "vmic_device": self.vmic_cb.get(),
            "vmic_mr": bool(self.vmic_mr_var.get()),
            "mic_gain": float(self.in_gain.get()), "voice_vol": float(self.master.get()),
            "monitor": bool(self.monitor_var.get()), "monitor_vol": float(self.mon_vol.get()),
            "effects": {fx.key: {"on": fx.enabled, "values": dict(fx.values)}
                        for fx in self.engine.effects},
        }

    @staticmethod
    def _select_by_name(cb, name):
        vals = list(cb["values"])
        if name in vals:
            cb.current(vals.index(name))
            return True
        return False

    def apply_settings(self, d, title=""):
        if not self._fx_begin():
            return
        try:
            self._apply_settings(d, title)
        finally:
            self._fx_end()

    def _apply_settings(self, d, title):
        notes = []
        # 1) 효과
        fx_data = d.get("effects", {})
        for fx in self.engine.effects:
            e = fx_data.get(fx.key)
            if e:
                vals = e.get("values", {})
                for p in fx.params:     # 예전 버전에서 저장해 없는 값은 기본값으로
                    self.param_vars[(fx.key, p.key)].set(vals.get(p.key, p.default))
                fx.enabled = bool(e.get("on"))
            else:
                fx.enabled = False
            self.update_fx_button(fx)
        # 2) 볼륨 / 모니터
        self.in_gain.set(d.get("mic_gain", 100))
        self.master.set(d.get("voice_vol", 100))
        self.monitor_var.set(d.get("monitor", True))
        self.mon_vol.set(d.get("monitor_vol", 100))
        self.engine.monitor = self.monitor_var.get()
        self.vmic_mr_var.set(d.get("vmic_mr", False))
        self.engine.vmic_with_mr = self.vmic_mr_var.get()

        # 3) 가상 마이크는 잠시 끄고
        if self.vmic_var.get():
            self.vmic_var.set(False)
            self.toggle_vmic()

        # 4) 오디오 장치 (바뀐 경우에만 다시 시작)
        cur = (self.api_cb.get(), self.in_cb.get(), self.out_cb.get())
        want = (d.get("api"), d.get("input"), d.get("output"))
        if cur != want:
            if self.engine.recording:
                notes.append("녹음 중이라 오디오 장치는 바꾸지 않았습니다.")
            else:
                was_running = self.engine.running
                if was_running:
                    self.toggle_audio()           # 정지
                ok = self._select_by_name(self.api_cb, want[0])
                if ok:
                    self.fill_device_lists()
                ok = self._select_by_name(self.in_cb, want[1]) and ok
                ok = self._select_by_name(self.out_cb, want[2]) and ok
                if not ok:
                    notes.append("저장된 오디오 장치 중 일부를 찾지 못해 현재 장치를 사용합니다.\n"
                                 "(장치가 연결되어 있는지 확인하세요)")
                if was_running:
                    self.toggle_audio()           # 다시 시작

        # 5) 가상 마이크 장치 / 켜기
        if d.get("vmic_device"):
            if not self._select_by_name(self.vmic_cb, d["vmic_device"]) and d.get("vmic"):
                notes.append(f"가상 마이크 장치 '{d['vmic_device']}' 를 찾지 못했습니다.")
        if d.get("vmic") and self.vmic_cb.current() >= 0:
            self.vmic_var.set(True)
            self.toggle_vmic()

        self.status_flash(f"프리셋 불러옴: {title}")
        if notes:
            messagebox.showwarning("프리셋", "\n\n".join(notes))
        self.root.focus_set()

    def status_flash(self, text):
        if not hasattr(self, "_flash"):
            return
        self._flash.config(text=text)
        if getattr(self, "_flash_job", None):
            self.root.after_cancel(self._flash_job)
        self._flash_job = self.root.after(3000, lambda: self._flash.config(text=""))

    # -- 녹음 --------------------------------------------------------------
    def _begin_recording(self):
        if not self.engine.running:
            messagebox.showinfo("안내", "먼저 [▶ 오디오 시작]을 눌러 주세요.")
            return False
        try:
            path = self.engine.start_recording(self.folder, self.voice_var.get(), self.raw_var.get())
        except Exception as e:
            log.exception("오류", "녹음 시작 실패", e)
            messagebox.showerror("녹음 실패", str(e))
            return False
        self.rec_btn.config(text="■ 정지 (F9)", bg="#900")
        self.sing_btn.config(text="■ 녹음 정지 (F8)")
        self.pause_btn.config(state="normal")
        self.file_lbl.config(text=f"녹음 중: {Path(path).name}")
        return True

    def toggle_record(self):
        if self.engine.recording:
            path = self.engine.stop_recording()
            if self.mr_rec_together:
                self.engine.mr_playing = False
            self.mr_rec_together = False
            self.mr_paused_by_rec = False
            self.rec_btn.config(text="● 녹음 (F9)", bg="#d33")
            self.sing_btn.config(text="🎤 MR + 녹음 시작 (F8)")
            self.pause_btn.config(state="disabled", text="❚❚ 일시정지 (F10)")
            self.file_lbl.config(text=f"저장됨: {Path(path).name}")
            return
        self._begin_recording()

    def toggle_pause(self):
        e = self.engine
        if not e.recording:
            return
        e.paused = not e.paused
        # MR 과 함께 녹음 중이면 MR 도 같이 멈췄다가 이어서 재생
        if e.paused and e.mr_playing:
            e.mr_playing = False
            self.mr_paused_by_rec = True
        elif not e.paused and self.mr_paused_by_rec:
            e.mr_playing = True
            self.mr_paused_by_rec = False
        self.pause_btn.config(text="▶ 계속 (F10)" if e.paused else "❚❚ 일시정지 (F10)")

    def choose_folder(self):
        d = filedialog.askdirectory(initialdir=str(self.folder))
        if d:
            self.folder = Path(d)
            self._update_folder_label()

    def open_folder(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(self.folder)
        else:
            subprocess.Popen(["xdg-open", str(self.folder)])

    def _update_folder_label(self):
        s = str(self.folder)
        self.folder_lbl.config(text="저장 위치: " + (s if len(s) < 40 else "…" + s[-39:]))

    # -- 주기적 화면 갱신 -------------------------------------------------------
    def _draw_meter(self, canvas, level):
        canvas.delete("all")
        w, h = int(canvas["width"]), int(canvas["height"])
        db = 20 * np.log10(level + 1e-9)
        frac = min(1.0, max(0.0, (db + 60) / 60))
        color = "#3c3" if db < -12 else ("#ec3" if db < -3 else "#e33")
        canvas.create_rectangle(0, 0, w * frac, h, fill=color, width=0)
        for mark in (-24, -12, -6):
            x = w * (mark + 60) / 60
            canvas.create_line(x, 0, x, h, fill="#666")

    def _set_text(self, w, text, **kw):
        """바뀐 경우에만 글자를 다시 그림 (오디오 처리를 방해하지 않도록)."""
        new = (text, tuple(kw.items()))
        if self._texts.get(w) != new:
            self._texts[w] = new
            w.config(text=text, **kw)

    # -- 디버그 로그 -----------------------------------------------------------
    def _log_poll(self):
        """2초마다: 바뀐 설정, 오디오 상태, 자동 진단을 기록."""
        e = self.engine
        now = {
            "마이크 증폭": f"{e.input_gain * 100:.0f}%", "목소리 볼륨": f"{e.master * 100:.0f}%",
            "MR 볼륨": f"{e.mr_vol * 100:.0f}%", "내 목소리 듣기": f"켬 {e.monitor_vol * 100:.0f}%" if e.monitor else "끔",
            "MR도 같이 보내기": "켬" if e.vmic_with_mr else "끔",
            "내보내기": "켬" if e.vmic is not None else "끔",
            "MR 재생": "재생" if e.mr_playing else "멈춤",
            "싱크 보정": f"{e.sync_samples * 1000 / e.sr:.0f}ms",
            "녹음": ("일시정지" if e.paused else "녹음 중") if e.recording else "안 함",
            "효과": ", ".join(
                fx.name + ("(" + " ".join(f"{k}={v:g}" for k, v in fx.values.items()) + ")" if fx.values else "")
                for fx in e.effects if fx.enabled) or "없음",
        }
        diff = [f"{k}={v}" for k, v in now.items() if self._log_state.get(k) != v]
        if diff:
            log("설정", " · ".join(diff))
        self._log_state = now

        st = e.stats
        while st.err:
            where, ex = st.err.popleft()
            if (where, repr(ex)) not in self._log_errs:   # 같은 오류는 자세한 내용을 한 번만
                self._log_errs.add((where, repr(ex)))
                log.exception("오류", f"{where} 중 오류", ex)
        d = st.take()
        flags, st.status = st.status, type(st.status)()
        if not e.running:
            self._log_hints = None
            return
        vm = e.vmic
        ms = 1000 * d["busy"] / d["cb"] if d["cb"] else 0
        send = ""
        if vm is not None:
            send = (f" 송출 {db(d['send']):.0f} | 케이블 호출 {d['vm_cb']} 버퍼 {vm.n * 1000 / e.sr:.0f}ms"
                    f" 모자람 {vm.gaps} 넘침 {vm.skips}")
        log("상태", f"음량(dB) 마이크 {db(d['mic']):.0f} 목소리 {db(d['voice']):.0f} MR {db(d['mr']):.0f}"
                    f" 헤드폰 {db(d['phones']):.0f}{send} | 호출 {d['cb']} 처리 평균 {ms:.1f} 최대 {d['worst'] * 1000:.1f}ms"
                    f" | 끊김 장치 {e.dev_glitch} 케이블 {e.vm_glitch} 처리 {e.slow}")
        if flags:
            log("경고", " · ".join(f"{k} x{n}" for k, n in flags.items()))
        d.update(gain=e.input_gain, master=e.master, mr_vol=e.mr_vol, playing=e.mr_playing,
                 vmic=vm is not None, with_mr=e.vmic_with_mr)
        hints = diagnose(d)
        if hints != self._log_hints:   # 같은 진단을 되풀이해서 적지 않음
            self._log_hints = hints
            log("진단", "\n".join(hints) if hints else "이상 없음")

    def open_log(self):
        if self.log_win is not None:
            self.log_win.lift()
            self.log_win.focus_set()
            return
        w = self.log_win = tk.Toplevel(self.root)
        w.title("로그")
        w.geometry("980x460")
        bar = ttk.Frame(w)
        bar.pack(fill="x", padx=6, pady=6)
        ttk.Button(bar, text="로그 저장...", command=self.save_log).pack(side="left")
        ttk.Button(bar, text="전체 복사", command=self.copy_log).pack(side="left", padx=4)
        self.log_follow = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="새 기록 따라가기", variable=self.log_follow).pack(side="left", padx=8)
        self.log_msg = ttk.Label(bar, text="문제가 생긴 직후에 저장해 주세요.", foreground="#555")
        self.log_msg.pack(side="left", padx=8)
        box = ttk.Frame(w)
        box.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        sb = ttk.Scrollbar(box)
        sb.pack(side="right", fill="y")
        t = self.log_text = tk.Text(box, wrap="word", font=("맑은 고딕", 9), state="disabled",
                                    yscrollcommand=sb.set)
        t.pack(side="left", fill="both", expand=True)
        sb.config(command=t.yview)
        t.tag_config("err", foreground="#c00")
        t.tag_config("hint", foreground="#0050b0")
        self._log_shown = 0

        def close():
            self.log_win = None
            w.destroy()
        w.protocol("WM_DELETE_WINDOW", close)
        w.bind("<Escape>", lambda e: close())
        self._log_refresh(w)

    def _log_refresh(self, w):
        if self.log_win is not w:
            return
        lines, self._log_shown = log.since(self._log_shown)
        if lines:
            t = self.log_text
            t.config(state="normal")
            for ln in lines:
                tag = "err" if "[오류]" in ln or "[경고]" in ln else "hint" if "[진단]" in ln else ""
                t.insert("end", ln + "\n", tag)
            extra = int(t.index("end-1c").split(".")[0]) - 6000
            if extra > 0:
                t.delete("1.0", f"{extra}.0")
            t.config(state="disabled")
            if self.log_follow.get():
                t.see("end")
        w.after(500, lambda: self._log_refresh(w))

    def save_log(self):
        name = f"VoiceFX_로그_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"
        path = filedialog.asksaveasfilename(parent=self.log_win, title="로그 저장", initialfile=name,
                                            defaultextension=".txt", filetypes=[("텍스트 파일", "*.txt")])
        if not path:
            return
        try:
            log.save(path)
            self.log_msg.config(text=f"저장됨: {Path(path).name}", foreground="#2e7d32")
        except Exception as e:
            messagebox.showerror("로그 저장 실패", str(e), parent=self.log_win)

    def copy_log(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(log.text())
        self.log_msg.config(text="복사됨", foreground="#2e7d32")

    def _show_glitches(self):
        e = self.engine
        vm = e.vmic
        cut = e.vm_glitch + (vm.gaps + vm.skips if vm is not None else 0)
        if not e.running:
            text = ""
        else:
            text = f"끊김: 송출 {cut} 장치 {e.dev_glitch} 처리 {e.slow}"
        self._set_text(self.glitch_lbl, text,
                       foreground="#c00" if cut + e.dev_glitch + e.slow else "#555")

    def tick(self):
        e = self.engine
        try:
            while True:
                self._handle_job(self.jobs.get_nowait())
        except queue.Empty:
            pass

        self.disp_in = max(e.in_peak, self.disp_in * 0.9)
        self.disp_out = max(e.out_peak, self.disp_out * 0.9)
        e.in_peak = e.out_peak = 0.0
        self._draw_meter(self.in_meter, self.disp_in)
        self._draw_meter(self.out_meter, self.disp_out)

        self._show_glitches()
        self._songkey_tick()
        if time.perf_counter() >= self._log_next:
            self._log_next = time.perf_counter() + 2
            try:
                self._log_poll()
            except Exception as ex:
                log.exception("오류", "로그 기록 실패", ex)

        # MR 상태 표시
        if e.mr is not None:
            pos, dur = e.mr_pos / e.sr, len(e.mr) / e.sr
            self._set_text(self.mr_time, f"{fmt_time(pos)} / {fmt_time(dur)}")
            if not self.seek_dragging:
                self.seek_var.set(min(pos, dur))
        self._set_text(self.play_btn, "❚❚ 일시정지 (F5)" if e.mr_playing else "▶ 재생 (F5)")
        if e.mr_ended:
            e.mr_ended = False
            if self.mr_rec_together and self.auto_stop_var.get() and e.recording:
                self.root.after(300, lambda: self.engine.recording and self.toggle_record())
        self._draw_video()

        at = self.fx_by_key.get("autotune")
        if at is not None and hasattr(self, "at_lbl"):
            f0 = at.detected if (at.enabled and e.running) else None
            if f0:
                m = int(round(69 + 12 * np.log2(f0 / 440.0)))
                names = ["도", "도#", "레", "레#", "미", "파", "파#", "솔", "솔#", "라", "라#", "시"]
                self._set_text(self.at_lbl, f"감지된 음: {f0:6.1f} Hz  ({names[m % 12]}{m // 12 - 1})")
            else:
                self._set_text(self.at_lbl, "감지된 음: -")

        if e.recording:
            s = int(e.rec_frames / e.sr)
            self.time_lbl.config(text=f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}",
                                 foreground="#c00" if not e.paused else "#888")
        else:
            self.time_lbl.config(foreground="black")
        self.root.after(30, self.tick)

    def on_close(self):
        try:
            self.video.stop()
            self.engine.stop()
        finally:
            self.root.destroy()


def tune_process():
    """화면 갱신이나 다른 프로그램 때문에 오디오 처리가 밀리지 않게 한다."""
    sys.setswitchinterval(0.0005)   # 화면 쪽 코드가 오디오 스레드에 더 빨리 양보 (기본 5ms)
    if sys.platform == "win32":
        try:
            import ctypes
            k = ctypes.WinDLL("kernel32")
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
            k.SetPriorityClass(k.GetCurrentProcess(), 0x8000)  # 보통보다 높음
        except Exception:
            pass


def main():
    # exe(창 모드)에서는 stdout/stderr 가 없어 print 가 오류를 내므로 대체
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    if sys.platform == "win32":
        try:  # 고해상도 모니터에서 글자 흐림 방지
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    log.open(settings_dir() / "logs")
    log.start(VERSION, sd)
    tune_process()
    root = tk.Tk()
    log.install_hooks(root)
    ico = Path(__file__).with_name("icon.ico")
    if sys.platform == "win32" and ico.exists():
        try:
            root.iconbitmap(default=str(ico))
        except tk.TclError:
            pass
    try:
        ttk.Style().theme_use("vista" if sys.platform == "win32" else "clam")
    except tk.TclError:
        pass
    App(root)
    disable_ime(root)
    gc.collect()
    gc.freeze()   # 시작할 때 만든 객체는 청소 대상에서 제외 → 재생 중 멈칫거림 감소
    root.mainloop()


if __name__ == "__main__":
    main()
