"""
디버그 로그.

- 메모리에 최근 기록을 보관하고(로그 창 표시·저장용), 같은 내용을 설정 폴더의 logs/voicefx.log 에도 남긴다.
- 오디오 콜백에서는 파일/화면 작업을 하면 소리가 끊기므로, 콜백은 Stats 에 숫자만 모으고
  화면 스레드가 주기적으로 꺼내 기록한다.
"""
import collections
import datetime
import faulthandler
import math
import os
import platform
import re
import sys
import threading
import traceback
from pathlib import Path

MAX_LINES = 6000
MAX_FILE = 2_000_000


def db(v):
    return -120.0 if v <= 1e-6 else 20 * math.log10(v)


class Log:
    def __init__(self):
        self.lines = collections.deque(maxlen=MAX_LINES)
        self.serial = 0           # 지금까지 기록한 줄 수 (로그 창이 새 줄만 가져가도록)
        self.header = []          # 프로그램/PC 정보. 저장할 때 항상 맨 앞에 넣음
        self.lock = threading.RLock()
        self.file = None
        self.path = None
        self.size = 0
        self._crash = None
        home = str(Path.home())
        self._homes = [h for h in {home, home.replace("\\", "/"), home.replace("\\", "\\\\")} if len(h) > 3]

    def open(self, folder):
        try:
            folder = Path(folder)
            folder.mkdir(parents=True, exist_ok=True)
            self.path = folder / "voicefx.log"
            self._rotate()
            # 파이썬 밖(오디오 드라이버 등)에서 강제 종료될 때의 기록
            self._crash = open(folder / "crash.log", "a", encoding="utf-8")
            faulthandler.enable(self._crash)
        except Exception:
            self.file = None

    def _rotate(self):
        if self.file is not None:
            self.file.close()
            self.file = None
        if self.path.exists():
            os.replace(self.path, self.path.with_name("voicefx_이전.log"))
        self.file = open(self.path, "w", encoding="utf-8-sig")
        self.size = 0

    def clean(self, text):
        """사용자 폴더 경로(윈도우 계정 이름)는 로그에 남기지 않는다."""
        text = re.sub(r"\x1b\[[0-9;]*m", "", str(text))
        text = re.sub(r"https?://\S+", "<주소>", text)
        for h in self._homes:
            text = re.sub(re.escape(h), "~", text, flags=re.IGNORECASE)
        return text

    def __call__(self, tag, text):
        now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        with self.lock:
            for i, part in enumerate(self.clean(text).splitlines() or [""]):
                line = f"{now} [{tag}] {part}" if i == 0 else f"{'':12} {part}"
                self.lines.append(line)
                self.serial += 1
                if self.file is not None:
                    try:
                        self.file.write(line + "\n")
                        self.file.flush()
                        self.size += len(line)
                        if self.size > MAX_FILE:
                            self._rotate()
                            self.file.write("\n".join(self.header) + "\n")
                    except Exception:
                        self.file = None

    def exception(self, tag, what, exc=None):
        exc = exc or sys.exc_info()[1]
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if exc else ""
        self(tag, f"{what}\n{tb.rstrip()}")

    def since(self, serial):
        """serial 이후에 추가된 줄들과 현재 serial."""
        with self.lock:
            k = min(self.serial - serial, len(self.lines))
            return (list(self.lines)[-k:] if k > 0 else []), self.serial

    def text(self):
        with self.lock:
            # 앞부분이 밀려났을 때만 프로그램/PC 정보를 다시 붙임
            head = self.header + ["(오래된 기록 생략)"] if self.serial > len(self.lines) else []
            return "\n".join(head + list(self.lines)) + "\n"

    def save(self, path):
        Path(path).write_text(self.text(), encoding="utf-8-sig")

    def start(self, version, sd):
        def pa():
            try:
                return sd.get_portaudio_version()[1]
            except Exception:
                return "?"
        self.header = [
            f"VoiceFXRecorder v{version}  로그",
            f"시작: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"OS: {platform.platform()}  /  Python {platform.python_version()}  /  "
            f"sounddevice {getattr(sd, '__version__', '?')}  /  {pa()}",
            f"CPU: {platform.processor() or platform.machine()}  /  논리 코어 {os.cpu_count()}",
        ]
        for h in self.header:
            self("시작", h)

    def install_hooks(self, root=None):
        def hook(t, e, tb):
            if e is not None:
                self.exception("오류", "처리되지 않은 오류", e)
        sys.excepthook = hook
        threading.excepthook = lambda a: hook(a.exc_type, a.exc_value, a.exc_traceback)
        if root is not None:
            root.report_callback_exception = hook


log = Log()


class Stats:
    """오디오 콜백이 숫자만 적어 두는 곳. take() 로 꺼내면서 0 으로 되돌린다."""
    FIELDS = ("mic", "voice", "mr", "phones", "send",     # 최대 음량 (0~1)
              "cb", "vm_cb",                              # 콜백 호출 횟수
              "busy", "worst", "errors")                  # 처리 시간 합/최대(초), 오류 수

    def __init__(self):
        self.err = collections.deque(maxlen=5)
        self.status = collections.Counter()
        self.take()

    def take(self):
        old = {k: getattr(self, k, 0) for k in self.FIELDS}
        for k in self.FIELDS:
            setattr(self, k, 0)
        return old

    def peak(self, name, x):
        v = float(abs(x).max()) if len(x) else 0.0
        if v > getattr(self, name):
            setattr(self, name, v)

    def fail(self, where, e):
        self.errors += 1
        if len(self.err) < self.err.maxlen:
            self.err.append((where, e))


def diagnose(d):
    """측정값에서 흔한 문제를 찾아 사람이 읽을 문장으로 돌려준다.
    d: Stats.take() 결과 + 설정값 (App._log_poll 참고)"""
    out = []
    if not d["cb"]:
        return ["마이크/헤드폰 장치가 멈춰 있음 → 오디오를 정지했다가 다시 시작하거나 드라이버를 바꿔 보세요"]
    mic, voice, mr, send = (db(d[k]) for k in ("mic", "voice", "mr", "send"))
    if d["errors"]:
        return ["소리 처리 중 오류가 남 (바로 위 [오류] 참고) → 이 로그를 저장해서 보내 주세요"]
    if d["gain"] <= 0:
        out.append("[마이크 증폭]이 0% → 목소리가 나가지 않음")
    elif mic < -60:
        out.append("마이크 소리가 거의 안 들어옴 → 말하는 중이었다면 마이크 선택·음소거·접근 허용을 확인")
    elif d["master"] <= 0:
        out.append("[목소리 볼륨]이 0% → 목소리가 나가지 않음")
    elif mic > -45 and voice < -60:
        out.append("마이크는 들어오는데 효과를 거치며 사라짐 → 노이즈 게이트/노이즈 제거를 끄거나 기준을 낮추세요")
    if d["playing"]:
        if d["mr_vol"] <= 0:
            out.append("[MR 볼륨]이 0% → MR 이 들리지 않음")
        elif mr < -40:
            out.append(f"MR 소리가 매우 작음 → [MR 볼륨]({d['mr_vol'] * 100:.0f}%)을 올리거나 조용한 구간인지 확인")
    if d["vmic"]:
        if not d["vm_cb"]:
            out.append("가상 케이블 장치가 소리를 가져가지 않음 → [효과 목소리 내보내기]를 껐다 켜거나 드라이버를 바꿔 보세요")
        elif send < -60 and max(voice, mr if d["with_mr"] and d["playing"] else -120) > -40:
            out.append("소리는 있는데 가상 케이블로 나가지 않음 → 이 로그를 저장해서 보내 주세요")
        if d["playing"] and not d["with_mr"]:
            out.append("[MR도 같이 보내기]가 꺼져 있음 → 상대방에게는 목소리만 나감")
    else:
        out.append("[효과 목소리 내보내기]가 꺼져 있음 → 디스코드/게임으로는 나가지 않음")
    return out
