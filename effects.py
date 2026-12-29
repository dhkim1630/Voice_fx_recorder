"""
실시간 사운드 효과 모음 (26종, v3).

모든 효과는 오디오 콜백에서 블록 단위(예: 512 샘플)로 호출되며,
numpy/scipy 로 벡터화되어 있어 파이썬에서도 실시간 처리가 가능합니다.
입력/출력은 모노 float32 1차원 배열입니다.

각 효과/슬라이더에는 화면의 도움말(마우스 올리기)과 사용설명서에 쓰이는
설명(desc)이 붙어 있습니다.
"""
import bisect
import functools
import math

import numpy as np
from scipy import signal


# ----------------------------------------------------------------------------
# 공통 구조
# ----------------------------------------------------------------------------
class Param:
    """슬라이더(또는 choices 가 있으면 선택 상자) 하나."""

    def __init__(self, key, label, lo, hi, default, step=1.0, desc="", choices=None):
        self.key = key
        self.label = label
        self.desc = desc
        self.choices = choices
        if choices:
            lo, hi, step = 0, len(choices) - 1, 1
        self.lo = lo
        self.hi = hi
        self.default = default
        self.step = step


class Ring:
    """절대 샘플 인덱스로 읽고 쓰는 링 버퍼 (지연선)."""

    def __init__(self, size):
        self.size = int(size)
        self.buf = np.zeros(self.size, np.float32)
        self.t = 0  # 지금까지 쓴 샘플 수 (= 다음에 쓸 절대 위치)

    def write(self, x):
        n = len(x)
        idx = (self.t + np.arange(n)) % self.size
        self.buf[idx] = x
        self.t += n

    def read_int(self, pos):
        return self.buf[pos % self.size]

    def read(self, pos):
        """소수 위치를 선형 보간으로 읽기."""
        i0 = np.floor(pos).astype(np.int64)
        frac = (pos - i0).astype(np.float32)
        a = self.buf[i0 % self.size]
        b = self.buf[(i0 + 1) % self.size]
        return a + (b - a) * frac


class Effect:
    key = ""
    name = ""
    desc = ""
    params = []

    def __init__(self):
        self.values = {p.key: p.default for p in self.params}
        self.enabled = False
        self.sr = 48000
        self._mix = 0.0  # 켜기/끄기 시 클릭음 방지용 크로스페이드 값 (0~1)
        self.prepare(self.sr)

    def prepare(self, sr):
        self.sr = int(sr)
        self._mix = 0.0
        self.reset()

    def reset(self):
        pass

    def v(self, key):
        return self.values[key]

    def iv(self, key):
        return int(round(self.values[key]))

    def process(self, x):
        return x

    def latency(self):
        """이 효과가 만드는 지연(샘플). 녹음할 때 MR 과 목소리를 맞추는 데 사용."""
        ps = getattr(self, "ps", None)
        if isinstance(ps, _Psola):          # 노이즈 제거는 ps 를 스펙트럼 배열 이름으로 씀
            return ps.L
        st = getattr(self, "stft", None)
        if isinstance(st, _Stft):
            return st.N
        return getattr(self, "LA", 0)

    def run(self, x):
        """켜짐/꺼짐 상태를 부드럽게 전환하면서 효과 적용."""
        target = 1.0 if self.enabled else 0.0
        if self._mix == 0.0 and target == 0.0:
            return x
        if self._mix == 0.0:
            self.reset()  # 새로 켤 때 이전 잔향/에코 찌꺼기 제거
        wet = np.asarray(self.process(x), dtype=np.float32)
        n = len(x)
        step = n / (self.sr * 0.03)  # 30ms 동안 페이드
        if target > self._mix:
            end = min(1.0, self._mix + step)
        elif target < self._mix:
            end = max(0.0, self._mix - step)
        else:
            end = self._mix
        if self._mix == 1.0 and end == 1.0:
            out = wet
        else:
            ramp = np.linspace(self._mix, end, n, dtype=np.float32)
            out = x + (wet - x) * ramp
        self._mix = end
        return out


def _ramp(a, b, n):
    return np.linspace(a, b, n, endpoint=False, dtype=np.float32)


def _block_db(x):
    return 20 * math.log10(math.sqrt(float(np.mean(x * x)) + 1e-12) + 1e-12)


# ----------------------------------------------------------------------------
# 공용 부품: 피치 시프터, STFT 처리기, 스펙트럼 포락선
# ----------------------------------------------------------------------------
class _Stft:
    """실시간 STFT 분석/합성 (프레임 1024, 홉 256, 지연 약 16ms).
    fn(스펙트럼들...) -> 출력 스펙트럼."""

    def __init__(self, N=1024, H=256, nin=1):
        self.N, self.H = N, H
        self.win = np.hanning(N + 1)[:-1]
        self.norm = H / np.sum(self.win ** 2)
        self.frames = [np.zeros(N) for _ in range(nin)]
        self.inq = [np.zeros(0) for _ in range(nin)]
        self.acc = np.zeros(N)
        self.outq = np.zeros(H)

    def process(self, xs, fn):
        N, H = self.N, self.H
        for i, x in enumerate(xs):
            self.inq[i] = np.concatenate((self.inq[i], x))
        outs = [self.outq]
        while len(self.inq[0]) >= H:
            specs = []
            for i in range(len(xs)):
                fr = self.frames[i]
                fr[:-H] = fr[H:]
                fr[-H:] = self.inq[i][:H]
                self.inq[i] = self.inq[i][H:]
                specs.append(np.fft.rfft(fr * self.win))
            y = np.fft.irfft(fn(*specs), N) * self.win * self.norm
            self.acc += y
            outs.append(self.acc[:H].copy())
            self.acc[:-H] = self.acc[H:]
            self.acc[-H:] = 0.0
        allout = np.concatenate(outs)
        n = len(xs[0])
        self.outq = allout[n:]
        return allout[:n].astype(np.float32)


def _envelope(mag, lifter):
    """켑스트럼으로 구한 스펙트럼 포락선(목소리 음색의 윤곽)."""
    c = np.fft.irfft(np.log(mag + 1e-9))
    c[lifter:len(c) - lifter + 1] = 0.0
    return np.exp(np.fft.rfft(c).real)


def _yin(frame, sr, fmin=70.0, fmax=1000.0, thresh=0.15):
    """YIN 음높이 검출. 음높이(Hz) 또는 None."""
    N = len(frame)
    W = N // 2
    tmax = min(int(sr / fmin), W)
    tmin = max(2, int(sr / fmax))
    x = frame - frame.mean()
    nfft = 2 * N
    r = np.fft.irfft(np.conj(np.fft.rfft(x[:W], nfft)) * np.fft.rfft(x, nfft))[:tmax]
    cs = np.concatenate(([0.0], np.cumsum(x * x)))
    taus = np.arange(tmax)
    d = cs[W] + (cs[taus + W] - cs[taus]) - 2 * r
    d[0] = 0.0
    cm = np.cumsum(d[1:])
    dn = np.ones(tmax)
    dn[1:] = d[1:] * np.arange(1, tmax) / (cm + 1e-12)
    cand = np.where(dn[tmin:tmax - 1] < thresh)[0]
    if len(cand) == 0:
        return None
    t = cand[0] + tmin
    while t + 1 < tmax - 1 and dn[t + 1] < dn[t]:
        t += 1
    a, b, c = dn[t - 1], dn[t], dn[t + 1]
    den = a - 2 * b + c
    shift = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
    return sr / (t + min(1.0, max(-1.0, shift)))


def _biquad_sos(kind, fs, f, gain_db=0.0, q=0.707):
    """RBJ 2차 필터 계수 → sos 한 줄 [b0 b1 b2 1 a1 a2]."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * math.pi * f / fs
    cs, sn = math.cos(w0), math.sin(w0)
    alpha = sn / (2 * q)
    if kind == "peak":
        b = [1 + alpha * A, -2 * cs, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cs, 1 - alpha / A]
    else:  # 셸빙 (S=1)
        alpha = sn / 2 * math.sqrt(2)
        sq = 2 * math.sqrt(A) * alpha
        if kind == "lowshelf":
            b = [A * ((A + 1) - (A - 1) * cs + sq), 2 * A * ((A - 1) - (A + 1) * cs),
                 A * ((A + 1) - (A - 1) * cs - sq)]
            a = [(A + 1) + (A - 1) * cs + sq, -2 * ((A - 1) + (A + 1) * cs),
                 (A + 1) + (A - 1) * cs - sq]
        else:
            b = [A * ((A + 1) + (A - 1) * cs + sq), -2 * A * ((A - 1) + (A + 1) * cs),
                 A * ((A + 1) + (A - 1) * cs - sq)]
            a = [(A + 1) - (A - 1) * cs + sq, 2 * ((A - 1) - (A + 1) * cs),
                 (A + 1) - (A - 1) * cs - sq]
    return [b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]


@functools.lru_cache(maxsize=512)
def _butter_cached(order, freq, btype, fs):
    return signal.butter(order, freq, btype=btype, fs=fs, output="sos")


def _butter(order, freq, btype, fs, output="sos"):
    """필터 설계는 느려서(보코더는 16개) 효과를 켤 때 소리가 밀릴 수 있으므로 결과를 재사용한다."""
    freq = tuple(float(f) for f in freq) if np.ndim(freq) else float(freq)
    return _butter_cached(order, freq, btype, fs).copy()


class _SosFilter(Effect):
    """scipy sos 필터 공통 처리 (상태 유지 + 파라미터 바뀌면 재설계)."""

    def design(self):
        raise NotImplementedError

    def _key(self):
        return tuple(self.values.values())

    def reset(self):
        self.sos = self.design()
        self.zi = np.zeros((self.sos.shape[0], 2))
        self._last = self._key()

    def filt(self, x):
        key = self._key()
        old = None
        if key != self._last:
            sos = self.design()
            if sos.shape != self.sos.shape:   # 기울기 변경: 필터 단수가 달라 이전 상태를 못 씀
                old, _ = signal.sosfilt(self.sos, x, zi=self.zi)
                self.zi = np.zeros((sos.shape[0], 2))
            self.sos = sos
            self._last = key
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        if old is not None:                   # 옛 필터 → 새 필터로 부드럽게 전환
            y = old + (y - old) * np.linspace(0.0, 1.0, len(x))
        return y.astype(np.float32)



# ----------------------------------------------------------------------------
# 공용 부품 (v3)
# ----------------------------------------------------------------------------
def _db2lin(db):
    return 10.0 ** (db / 20.0)


def _read_cubic(ring, pos):
    """Ring 버퍼를 3차(캣멀-롬) 보간으로 읽기. 선형 보간보다 고음이 덜 뭉개짐."""
    i1 = np.floor(pos).astype(np.int64)
    f = (pos - i1).astype(np.float32)
    S = ring.size
    xm1 = ring.buf[(i1 - 1) % S]
    x0 = ring.buf[i1 % S]
    x1 = ring.buf[(i1 + 1) % S]
    x2 = ring.buf[(i1 + 2) % S]
    c1 = 0.5 * (x1 - xm1)
    c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2
    c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1)
    return ((c3 * f + c2) * f + c1) * f + x0


class _Delay:
    """고정 지연 (지연이 있는 효과에서 원래 목소리를 맞춰 섞을 때 사용)."""

    def __init__(self, n):
        self.buf = np.zeros(int(n), np.float32)

    def __call__(self, x):
        if len(self.buf) == 0:
            return x
        z = np.concatenate((self.buf, x))
        self.buf = z[len(x):]
        return z[:len(x)]


class _Drift:
    """천천히 무작위로 움직이는 값(-1~1). 코러스·더블링의 사람 같은 흔들림용."""

    def __init__(self, sr, rate=0.5, seed=None):
        self.sr = sr
        self.rate = rate
        self.rng = np.random.default_rng(seed)
        self.v = 0.0
        self.target = 0.0
        self.vel = 0.0

    def block(self, n):
        dt = n / self.sr
        if self.rng.random() < dt * self.rate * 2:
            self.target = self.rng.uniform(-1, 1)
        # 2차 스무딩(가속도 제한) → 매끄러운 곡선
        k = 2 * math.pi * self.rate
        self.vel += (k * k * (self.target - self.v) - 2 * k * self.vel) * dt
        v_new = float(np.clip(self.v + self.vel * dt, -1.2, 1.2))
        out = np.linspace(self.v, v_new, n, endpoint=False)
        self.v = v_new
        return out


def _gain_curve(points_x, points_g, n):
    return np.interp(np.arange(n), points_x, points_g).astype(np.float32)


class _Dynamics:
    """하위 블록(약 0.7ms) 단위 엔벨로프 + 어택/릴리즈. 컴프레서·디에서 공용."""

    def __init__(self, sr, sub=32):
        self.sr = sr
        self.sub = sub
        self.env = 0.0      # 현재 게인 감소량 (dB, 0 이상)

    def run(self, level_db_fn, x, attack_ms, release_ms):
        """level_db_fn(sub_block) → 원하는 감소량 dB. 반환: 샘플별 게인 배열."""
        n = len(x)
        S = self.sub
        a_att = 1 - math.exp(-S / (self.sr * max(attack_ms, 0.05) / 1000))
        a_rel = 1 - math.exp(-S / (self.sr * max(release_ms, 1) / 1000))
        xs = [-1]
        gs = [_db2lin(-self.env)]
        for s in range(0, n, S):
            want = level_db_fn(x[s:s + S])
            a = a_att if want > self.env else a_rel
            self.env += (want - self.env) * a
            xs.append(min(n, s + S) - 1)
            gs.append(_db2lin(-self.env))
        return _gain_curve(xs, gs, n)


# ----------------------------------------------------------------------------
# PSOLA 피치 엔진 (피치 · 성별 변환 · 오토튠 · 하모니 · 로봇)
# ----------------------------------------------------------------------------
class _Psola:
    """실시간 TD-PSOLA.

    목소리를 '성대가 한 번 떨릴 때마다' 한 조각(그레인)씩 잘라 간격만 바꿔 다시 이어 붙입니다.
    음색(포먼트)은 그대로 두고 음 높이만 바꿀 수 있어 지연선 방식보다 훨씬 자연스럽고,
    조각을 늘이거나 줄이면 음색(목구멍 크기)만 따로 바꿀 수 있습니다.
    자음(무성음)은 그대로 통과시켜 발음이 뭉개지지 않습니다.
    지연: 약 36ms (48kHz 기준, 75Hz 낮은 목소리까지 처리하기 위한 최소값).
    """

    def __init__(self, sr, n_voices=1, fmin=75.0, fmax=1000.0, fast=False):
        self.sr = sr
        self.fast = fast                           # 말 시작을 더 빨리 잡기 (오토튠)
        self.Tmax = int(sr / fmin)
        self.Tmin = max(8, int(sr / fmax))
        self.U = max(32, int(0.005 * sr))          # 무성음 조각 간격 5ms
        self.L = int(2.6 * self.Tmax) + self.U     # 처리 지연(샘플)
        self.N = 2048 if sr <= 50000 else 4096     # 음 높이 검출 창
        self.cap = self.L + 6 * self.Tmax + self.N + 8192
        self.buf = np.zeros(self.cap)
        self.t = self.cap                          # 지금까지 받은 샘플 수(절대 위치)
        start = self.t - self.L - 2 * self.Tmax
        self.mpos = [start]
        self.mT = [self.U]
        self.mv = [False]
        self.T = 0.0
        self.raw = [0.0, 0.0, 0.0]
        self.f0 = None                              # 최근 검출 음 높이 (Hz)
        self.wins = {}
        self.voices = [{"ts": self.t - self.L, "acc": np.zeros(16384), "a0": self.t - self.L}
                       for _ in range(n_voices)]

    # -- 내부 ----------------------------------------------------------------
    def _get(self, a, b):
        o = self.cap - self.t
        return self.buf[a + o:b + o]

    def _win(self, n):
        w = self.wins.get(n)
        if w is None:
            w = np.hanning(n + 2)[1:-1]
            self.wins[n] = w
        return w

    def _track(self):
        fr = self.buf[-self.N:]
        T = 0.0
        if float(np.mean(fr[-self.N // 2:] ** 2)) > 1e-6:      # 약 -60 dBFS 이상
            f = _yin(fr, self.sr, self.sr / self.Tmax, self.sr / self.Tmin, 0.2)
            if f:
                T = self.sr / f
        onset = False
        if self.fast and self.T <= 0 and float(np.mean(fr[-512:] ** 2)) > 1e-6:
            # 말이 막 시작됨: 최근 짧은 구간만 보고 확실하면 바로 인정 (긴 창은 앞의 무음 때문에 늦음)
            f = _yin(fr[-self.N // 2:], self.sr, 2.2 * self.sr / (self.N // 2), 500.0, 0.12)
            if f:
                T, onset = self.sr / f, True
        self.raw = self.raw[1:] + [T]
        voiced = [v for v in self.raw if v > 0]
        if onset:
            self.T = T
            # 아직 소리로 나가지 않은 '무성음' 표시는 지우고 유성음으로 다시 잡음
            used = max(v["ts"] for v in self.voices) + self.U
            while len(self.mpos) > 1 and self.mpos[-1] > used and not self.mv[-1]:
                self.mpos.pop(), self.mT.pop(), self.mv.pop()
        elif len(voiced) >= 2 and T > 0:
            med = float(np.median(voiced))
            # 한 번 튀는 옥타브 오류는 무시
            T = med if abs(T / med - 1) > 0.3 else T
            self.T = T if self.T <= 0 else 0.5 * self.T + 0.5 * T
        else:
            self.T = 0.0
        self.f0 = self.sr / self.T if self.T > 0 else None

    def _extend_marks(self):
        limit = self.t - int(1.25 * self.Tmax) - self.U
        while True:
            lp, lv = self.mpos[-1], self.mv[-1]
            if self.T > 0:
                T = int(round(self.T))
                if lv:
                    pred = lp + T
                    if pred > limit:
                        break
                    r = max(2, T // 5)
                    h = T // 2
                    ref = self._get(lp - h, lp + h)
                    seg = self._get(pred - r - h, pred + r + h)
                    c = np.correlate(seg, ref, "valid")
                    pos = pred + int(np.argmax(c)) - r
                else:   # 유성음 시작: 첫 조각을 성대 펄스 꼭대기에 맞춤
                    s0 = lp + self.U // 2
                    if s0 + T > limit:
                        break
                    pos = s0 + int(np.argmax(np.abs(self._get(s0, s0 + T))))
                self.mpos.append(pos)
                self.mT.append(float(self.T))
                self.mv.append(True)
            else:
                pos = lp + self.U
                if pos > limit:
                    break
                self.mpos.append(pos)
                self.mT.append(self.U)
                self.mv.append(False)
        if len(self.mpos) > 600:
            keep = self.t - self.L - 6 * self.Tmax
            i = bisect.bisect_left(self.mpos, keep)
            if i > 0:
                del self.mpos[:i], self.mT[:i], self.mv[:i]

    # -- 공개 ----------------------------------------------------------------
    def process(self, x, specs):
        """specs: 목소리마다 (ratio_fn(f0 or None, T) → 비율, formant 비율).
        반환: 목소리별 출력 (self.L 샘플 지연)."""
        n = len(x)
        x = np.asarray(x, np.float64)
        if n >= self.cap:
            x = x[-self.cap + 1:]
        self.buf = np.roll(self.buf, -n) if n < self.cap else self.buf
        self.buf[-n:] = x
        self.t += n
        self._track()
        self._extend_marks()
        o_end = self.t - self.L
        outs = []
        for V, (rfn, form) in zip(self.voices, specs):
            acc = V["acc"]
            if n + 4 * self.Tmax + 4096 > len(acc):
                acc = np.concatenate((acc, np.zeros(n + 4 * self.Tmax + 4096)))
                V["acc"] = acc
            while V["ts"] <= o_end + self.Tmax:
                ts = V["ts"]
                k = bisect.bisect_left(self.mpos, ts)
                if k >= len(self.mpos):
                    k = len(self.mpos) - 1
                elif k > 0 and ts - self.mpos[k - 1] < self.mpos[k] - ts:
                    k -= 1
                pos, Tf, voiced = self.mpos[k], self.mT[k], self.mv[k]
                Ta = int(round(Tf))
                if voiced:
                    r = float(rfn(self.sr / Tf, Tf))
                    r = min(4.0, max(0.25, r))
                    Ts = Tf / r
                    # 음을 올릴 때는 조각을 새 주기에 맞춰 짧게 잘라야 원래 음이 섞여 '웅웅'거리지 않음
                    H = max(self.Tmin // 2, int(round(min(Ta, Ts * form))))
                    g = self._get(pos - H, pos + H) * self._win(2 * H)
                    amp = r ** -0.5
                    if form != 1.0:
                        m = max(8, int(round(2 * H / form)))
                        g = np.interp(np.linspace(0, 2 * H - 1, m), np.arange(2 * H), g)
                        amp *= math.sqrt(form)
                    g = g * (amp * math.sqrt(Ta / H))
                else:
                    g = self._get(pos - Ta, pos + Ta) * self._win(2 * Ta)
                    Ts = self.U
                c = ts - len(g) // 2 - V["a0"]
                s = int(math.floor(c))
                fr = c - s
                if fr > 1e-3:       # 소수점 위치까지 정확히 배치 (반올림 떨림 → 잡음 방지)
                    g = np.concatenate(([g[0] * (1 - fr)], g[1:] * (1 - fr) + g[:-1] * fr, [g[-1] * fr]))
                if s < 0:
                    g = g[-s:]
                    s = 0
                acc[s:s + len(g)] += g
                V["ts"] = ts + Ts
            outs.append(acc[:n].astype(np.float32))
            acc[:-n] = acc[n:]
            acc[-n:] = 0.0
            V["a0"] += n
        return outs


def _nearest_scale_note(m, key, steps, prev=None, hyst=0.15):
    """m(실수 MIDI 번호)에 가장 가까운 음계 음. prev 가 있으면 살짝 붙잡아(히스테리시스) 떨림 방지."""
    allowed = lambda q: (q - key) % 12 in steps   # noqa: E731
    base = int(math.floor(m))
    cands = [q for q in range(base - 12, base + 14) if allowed(q)]
    best = min(cands, key=lambda q: abs(q - m))
    if prev is not None and allowed(prev) and abs(m - prev) < abs(m - best) + hyst and (len(steps) < 7 or abs(m - prev) < 1.0):
        return prev
    return best


def _midi(f0):
    return 69.0 + 12.0 * math.log2(f0 / 440.0)

# ============================================================================
# 탭 1: 음질 정리
# ============================================================================
SLOPES = ["12 dB/oct (부드럽게)", "24 dB/oct (보통)", "48 dB/oct (날카롭게)"]


class HighPass(_SosFilter):
    key = "hpf"
    name = "하이패스 (저음 제거)"
    desc = "낮은 소리를 잘라 웅웅거림, 책상 진동, 입김 '펑' 소리를 줄이고 목소리를 또렷하게 합니다."
    params = [
        Param("cutoff", "차단 주파수 (Hz)", 40, 3000, 100, 10,
              "이보다 낮은 소리를 없앱니다. 남자 목소리 80~100, 여자 목소리 120~150 이 무난합니다. "
              "500 이상은 가늘고 얇은 목소리 효과."),
        Param("slope", "기울기", 0, 2, 1, choices=SLOPES,
              desc="얼마나 가파르게 자를지. 부드럽게 = 자연스러움, 날카롭게 = 저음이 확실히 사라짐."),
    ]

    def design(self):
        order = (2, 4, 8)[self.iv("slope")]
        return _butter(order, self.v("cutoff"), btype="highpass", fs=self.sr, output="sos")

    def process(self, x):
        return self.filt(x)


class NoiseReduction(Effect):
    key = "denoise"
    name = "노이즈 제거"
    desc = ("에어컨·컴퓨터 팬처럼 계속 나는 배경 잡음을 말하는 중에도 줄입니다. "
            "켠 뒤 1~2초 동안 조용히 있으면 잡음을 학습합니다. (지연 약 16ms 추가)")
    params = [
        Param("strength", "강도 (%)", 0, 100, 70, 1,
              "잡음을 얼마나 세게 뺄지. 너무 높으면 목소리가 물속처럼 '보글보글' 뭉개집니다."),
        Param("floor", "남길 잡음 (dB)", -40, -6, -25, 1,
              "잡음을 완전히 없애지 않고 이만큼 남깁니다. 낮을수록 조용하지만 부자연스러울 수 있습니다."),
    ]

    def reset(self):
        self.stft = _Stft()
        self.noise = None
        self.ps = None
        self.g = None
        self.rise = 10 ** (2.0 / 10 * self.stft.H / self.sr)  # 잡음 추정치는 초당 2dB 씩 올라감

    def _fn(self, X):
        P = (X.real ** 2 + X.imag ** 2)
        if self.noise is None:
            self.noise = P.copy()
            self.ps = P.copy()
            self.g = np.ones_like(P)
        self.ps = 0.7 * self.ps + 0.3 * P
        self.noise = np.minimum(self.noise * self.rise, self.ps)
        s = self.v("strength") / 100 * 2.5
        fl = 10 ** (self.v("floor") / 20)
        g = np.sqrt(np.clip(1 - s * self.noise / (self.ps + 1e-12), 0, 1))
        g = np.maximum(g, fl)
        self.g = 0.5 * self.g + 0.5 * g
        return X * self.g

    def process(self, x):
        return self.stft.process([x], self._fn)



class NoiseGate(Effect):
    key = "gate"
    name = "노이즈 게이트"
    desc = "말을 멈추면 소리를 완전히 닫아 키보드·숨소리 같은 잡음을 없앱니다."
    params = [
        Param("threshold", "임계값 (dB)", -80, -10, -50, 1,
              "이보다 작은 소리는 막습니다. 잡음이 계속 들리면 올리고(-40 쪽), 말 앞부분이 잘리면 내리세요."),
        Param("release", "릴리즈 (ms)", 20, 1000, 200, 10,
              "말이 끝난 뒤 소리가 닫히는 시간. 짧으면 말끝이 뚝 끊기고, 길면 자연스럽습니다."),
    ]

    def reset(self):
        self.g = 0.0

    def process(self, x):
        n = len(x)
        target = 1.0 if _block_db(x) > self.v("threshold") else 0.0
        tau = 0.003 if target > self.g else self.v("release") / 1000.0
        a = math.exp(-n / (self.sr * tau))
        g_new = target + (self.g - target) * a
        ramp = np.linspace(self.g, g_new, n, dtype=np.float32)
        self.g = g_new
        return x * ramp




class DeEsser(Effect):
    key = "deess"
    name = "디에서 (치찰음 제거)"
    desc = ("'스', '츠', '쉬' 처럼 귀를 찌르는 소리만 골라 줄입니다. 소리를 고음/저음 두 대역으로 나눠 "
            "치찰음이 날 때만 고음 대역을 순간적으로 낮추므로 평소 음색은 그대로입니다.")
    params = [
        Param("freq", "주파수 (Hz)", 3000, 10000, 5500, 100,
              "이보다 높은 소리를 치찰음 대역으로 봅니다. 남자 목소리 4500~6000, 여자 목소리 6000~8000."),
        Param("threshold", "감도 (dB)", -60, 0, -32, 1,
              "고음 대역이 이보다 크면 줄이기 시작합니다. 낮출수록 더 자주, 더 많이 줄입니다."),
        Param("amount", "최대 감소 (dB)", 0, 24, 12, 1,
              "한 번에 최대 얼마나 줄일지. 너무 크면 혀 짧은 소리(ㅅ→ㅌ)처럼 들립니다."),
    ]

    def reset(self):
        self._f = None
        self.dyn = _Dynamics(self.sr)
        self._design()

    def _design(self):
        f = min(self.v("freq"), self.sr * 0.42)
        lp = _butter(2, f, "lowpass", fs=self.sr, output="sos")
        hp = _butter(2, f, "highpass", fs=self.sr, output="sos")
        self.lp = np.vstack((lp, lp))          # 링크위츠-라일리 4차 (합치면 평탄)
        self.hp = np.vstack((hp, hp))
        self.zl = np.zeros((2, 2))
        self.zh = np.zeros((2, 2))
        self._f = self.v("freq")

    def process(self, x):
        if self._f != self.v("freq"):
            self._design()
        lo, self.zl = signal.sosfilt(self.lp, x, zi=self.zl)
        hi, self.zh = signal.sosfilt(self.hp, x, zi=self.zh)
        thr, mx = self.v("threshold"), self.v("amount")

        def want(seg):
            over = _block_db(seg) - thr
            return min(max(over, 0.0) * 0.8, mx)

        g = self.dyn.run(want, hi, 0.5, 60)
        return (lo + hi * g).astype(np.float32)


class Equalizer(_SosFilter):
    key = "eq"
    name = "EQ (음색 조절)"
    desc = "저음 · 중음 · 고음 · 공기감의 크기를 따로 조절합니다. 중음은 원하는 주파수를 골라 올리거나 내릴 수 있습니다."
    params = [
        Param("low", "저음 (dB)", -12, 12, 0, 0.5, "120Hz 아래. 올리면 묵직하고 따뜻하게, 내리면 가볍고 깔끔하게."),
        Param("mid", "중음 (dB)", -12, 12, 0, 0.5,
              "아래 '중음 주파수' 근처. 300~500Hz 를 내리면 답답함이 줄고, 2~3kHz 를 올리면 말이 또렷해집니다."),
        Param("midf", "중음 주파수 (Hz)", 200, 5000, 1500, 50, "중음 조절이 적용되는 중심 주파수."),
        Param("high", "고음 (dB)", -12, 12, 0, 0.5, "5kHz 위. 올리면 밝고 선명하게, 내리면 어둡고 차분하게."),
        Param("air", "공기감 (dB)", -12, 12, 0, 0.5, "12kHz 위. 살짝(+2~4) 올리면 고급 마이크처럼 시원하게 들립니다."),
    ]

    def design(self):
        top = self.sr * 0.42
        return np.array([
            _biquad_sos("lowshelf", self.sr, 120, self.v("low")),
            _biquad_sos("peak", self.sr, min(self.v("midf"), top), self.v("mid"), 1.0),
            _biquad_sos("highshelf", self.sr, min(5000, top), self.v("high")),
            _biquad_sos("highshelf", self.sr, min(12000, top), self.v("air")),
        ])

    def process(self, x):
        return self.filt(x)


class Compressor(Effect):
    key = "comp"
    name = "컴프레서"
    desc = ("큰 소리는 줄이고 작은 소리는 키워서 목소리 크기를 고르게 합니다. 방송 · 노래에 필수. "
            "0.7ms 단위로 반응하는 부드러운 무릎(soft knee) 방식입니다.")
    params = [
        Param("threshold", "임계값 (dB)", -50, 0, -24, 1, "이보다 큰 소리부터 줄이기 시작합니다. 낮출수록 많이 눌립니다."),
        Param("ratio", "비율 (:1)", 1, 20, 4, 0.5,
              "얼마나 강하게 누를지. 2~4 = 자연스럽게, 6~10 = 방송처럼 단단하게, 20 = 거의 일정한 크기."),
        Param("attack", "어택 (ms)", 0.5, 100, 8, 0.5,
              "소리가 커졌을 때 누르기 시작하는 속도. 짧으면 튀는 소리를 잘 잡고, 길면 말의 힘(펀치)이 살아납니다."),
        Param("release", "릴리즈 (ms)", 20, 1000, 150, 10, "소리가 작아졌을 때 원래대로 돌아오는 속도."),
        Param("makeup", "메이크업 (dB)", 0, 30, 6, 0.5, "눌러서 작아진 만큼 전체를 다시 키웁니다."),
    ]
    KNEE = 6.0

    def reset(self):
        self.dyn = _Dynamics(self.sr)

    def process(self, x):
        thr, ratio, k = self.v("threshold"), self.v("ratio"), self.KNEE
        slope = 1 - 1 / ratio

        def want(seg):
            lvl = 20 * math.log10(float(np.max(np.abs(seg))) + 1e-9)
            over = lvl - thr
            if over <= -k / 2:
                return 0.0
            if over < k / 2:
                return slope * (over + k / 2) ** 2 / (2 * k)
            return slope * over

        g = self.dyn.run(want, x, self.v("attack"), self.v("release"))
        return (x * g * _db2lin(self.v("makeup"))).astype(np.float32)


class Limiter(Effect):
    key = "limiter"
    name = "리미터"
    desc = ("소리를 질러도 정한 크기를 절대 넘지 않게 막아 소리 깨짐을 방지합니다. 1.3ms 앞을 미리 보고 "
            "부드럽게 줄이는 방식이라 찌그러짐이 거의 없습니다. 항상 맨 마지막에 켜 두면 안전합니다.")
    params = [
        Param("ceiling", "최대 크기 (dB)", -12, 0, -1, 0.5, "소리가 이 크기를 넘지 않게 합니다. 보통 -1."),
        Param("release", "회복 시간 (ms)", 20, 500, 100, 10, "줄였던 소리가 원래대로 돌아오는 시간. 짧으면 '펌핑'이 들릴 수 있습니다."),
    ]
    LA = 64     # 미리 보기 샘플
    SUB = 16

    def reset(self):
        self.pend = np.zeros(self.LA, np.float32)
        self.G = 1.0

    def process(self, x):
        n, LA, S = len(x), self.LA, self.SUB
        c = _db2lin(self.v("ceiling"))
        z = np.concatenate((self.pend, x))
        gt = np.minimum(1.0, c / (np.abs(z) + 1e-9))
        pts = np.arange(0, n + LA + 1, S)
        req = np.array([gt[max(0, p - S):min(len(z), p + S)].min() if p - S < len(z) else 1.0 for p in pts])
        q = LA // S
        T = req.copy()
        for i in range(1, q + 1):    # 미리 천천히 내려가기 (선형 램프)
            sh = np.concatenate((req[i:], np.ones(i)))
            T = np.minimum(T, sh + (1 - sh) * (i / q))
        a_rel = 1 - math.exp(-S / (self.sr * self.v("release") / 1000))
        m = int(math.ceil(n / S))
        G = np.empty(m + 1)
        g = self.G
        G[0] = g = min(g, T[0])
        for j in range(1, m + 1):
            g = min(T[j], g + (1 - g) * a_rel)
            G[j] = g
        xs = np.minimum(pts[:m + 1], n)
        gain = np.interp(np.arange(n), xs, G)
        self.G = float(np.interp(n, xs, G))
        out = z[:n] * gain
        self.pend = z[n:]
        return np.clip(out, -c, c).astype(np.float32)


# ============================================================================
# 탭 2: 노래
# ============================================================================
NOTE_NAMES = ["C (도)", "C#", "D (레)", "D#", "E (미)", "F (파)", "F#", "G (솔)", "G#",
              "A (라)", "A#", "B (시)"]
SCALES = ["메이저 (장조)", "마이너 (단조)", "반음 전체",
          "펜타토닉 메이저 (5음)", "펜타토닉 마이너 (5음)", "메이저 화음 (3음, 극적)", "마이너 화음 (3음, 극적)"]
_SCALE_STEPS = [(0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10), tuple(range(12)),
                (0, 2, 4, 7, 9), (0, 3, 5, 7, 10), (0, 4, 7), (0, 3, 7)]


class AutoTune(Effect):
    key = "autotune"
    name = "오토튠"
    desc = ("노래 음정을 정한 키의 음으로 자동 보정합니다. 성대 진동 단위(PSOLA)로 처리해 음색이 유지됩니다. "
            "보정 속도 0 = 'T-Pain' 같은 기계적인 오토튠, 40 이상 = 자연스러운 음정 보정. (지연 약 36ms)")
    params = [
        Param("key", "키", 0, 11, 0, desc="노래의 키(으뜸음). 모르면 음계를 '반음 전체'로 두세요.", choices=NOTE_NAMES),
        Param("scale", "음계", 0, 2, 2, choices=SCALES,
              desc="메이저/마이너: 그 키의 음으로만 맞춤. 반음 전체: 가장 가까운 반음으로 맞춤(키 상관없음). "
                   "5음·3음: 쓰는 음이 적어 음이 크게 뚝뚝 꺾이는 극적인 효과(보정 속도 0과 함께)."),
        Param("speed", "보정 속도 (ms)", 0, 200, 15, 5,
              "음정을 맞추는 데 걸리는 시간. 0 = 즉시(딱딱 꺾이는 기계음), 40~100 = 자연스러운 보정."),
        Param("amount", "보정 강도 (%)", 0, 100, 100, 1, "100 이면 정확히 맞추고, 50 이면 틀린 만큼의 절반만 고칩니다."),
        Param("mix", "믹스 (%)", 0, 100, 100, 1, "보정된 목소리의 비율. 100 이면 보정된 목소리만."),
        Param("expand", "억양 과장 (%)", 100, 400, 100, 10,
              "말의 높낮이를 키운 뒤 음에 맞춥니다. 짧게 말해도 음이 크게 꺾입니다. "
              "100 = 원래대로, 200~300 = 말할 때 추천. 노래할 때는 멜로디가 달라지니 100으로 두세요."),
    ]

    def reset(self):
        self.ps = _Psola(self.sr, fast=True)
        self.dry = _Delay(self.ps.L)
        self.center = None      # 평소 말하는 음 높이 (억양 과장의 기준)
        self.last_ts = -1e18
        self.note = None
        self.corr = 0.0
        self.detected = None

    def _ratio(self, f0, T):
        m = _midi(f0)
        steps = _SCALE_STEPS[self.iv("scale")]
        ts = self.ps.voices[0]["ts"]
        onset = ts - self.last_ts > 0.03 * self.sr      # 새 음절 시작
        self.last_ts = ts
        want = m
        if self.center is None:
            self.center = m
        far = abs(m - self.center) > 9      # 평소 음과 너무 멀면 (말끝 잔향·옥타브 오류) 기준을 천천히만 옮김
        self.center += (m - self.center) * (1 - math.exp(-(T / self.sr) / (6.0 if far else 1.0)))
        ex = self.v("expand") / 100
        if ex > 1 and not far:
            want = m + max(-12.0, min(12.0, (m - self.center) * (ex - 1)))
        self.note = _nearest_scale_note(want, self.iv("key"), steps, self.note)
        target = (self.note - m) * self.v("amount") / 100
        ms = self.v("speed")
        if onset and ms <= 30:      # 빠른 설정: 음절 첫소리부터 바로 맞춤 (느린 설정은 자연스럽게 따라감)
            ms = 0
        a = 1.0 if ms <= 0 else 1 - math.exp(-(T / self.sr) / (ms / 1000))
        self.corr += (target - self.corr) * a
        return 2 ** (self.corr / 12)

    def process(self, x):
        y = self.ps.process(x, [(self._ratio, 1.0)])[0]
        self.detected = self.ps.f0
        m = self.v("mix") / 100
        return y if m >= 1 else self.dry(x) * (1 - m) + y * m


HARMONIES = ["3도 위", "5도 위", "옥타브 위", "옥타브 아래", "3도 위 + 5도 위 (화음)",
             "3도 아래 + 5도 위", "옥타브 위 + 아래"]
# (음계 단계 수, 반음 수) — '음계 맞춤'이면 단계 수, '고정 간격'이면 반음 수 사용
_HARMONY_IV = [[(2, 4)], [(4, 7)], [(7, 12)], [(-7, -12)], [(2, 4), (4, 7)],
               [(-3, -5), (4, 7)], [(7, 12), (-7, -12)]]
HARM_MODES = ["고정 간격 (키 상관없음)", "메이저 음계에 맞춤", "마이너 음계에 맞춤"]


class Harmony(Effect):
    key = "harmony"
    name = "하모니 (화음)"
    desc = ("내 목소리에 다른 음의 목소리를 겹쳐 혼자서 화음을 만듭니다. 음색은 그대로 두고 음 높이만 바꾸는 "
            "PSOLA 방식이라 자연스럽습니다. '음계에 맞춤'을 고르면 노래 키에 맞는 화음이 자동으로 나옵니다. "
            "(지연 약 36ms)")
    params = [
        Param("chord", "화음 종류", 0, 6, 4, choices=HARMONIES, desc="원래 목소리에 더할 목소리."),
        Param("mode", "방식", 0, 2, 0, choices=HARM_MODES,
              desc="고정 간격: 항상 같은 반음 수(예: 3도=4반음). 음계에 맞춤: 노래 키의 음계 안에서 3도/5도를 골라 "
                   "어울리지 않는 음이 나오지 않습니다."),
        Param("key", "키", 0, 11, 0, choices=NOTE_NAMES, desc="'음계에 맞춤'일 때 노래의 키."),
        Param("level", "화음 크기 (%)", 0, 100, 55, 1, "더한 목소리의 크기. 40~60 이 자연스럽습니다."),
    ]

    def reset(self):
        self.ps = _Psola(self.sr, n_voices=2)
        self.dry = _Delay(self.ps.L)
        self.q = None
        self.det = [6.0, -7.0]           # 목소리마다 살짝 다른 음(센트) → 사람 같은 느낌
        self.dl = [_Delay(int(0.012 * self.sr)), _Delay(int(0.021 * self.sr))]

    def _ratio_fn(self, i):
        def fn(f0, T):
            ivs = _HARMONY_IV[self.iv("chord")]
            if i >= len(ivs):
                return 1.0
            stepn, semis = ivs[i]
            mode = self.iv("mode")
            if mode > 0:
                m = _midi(f0)
                steps = _SCALE_STEPS[0 if mode == 1 else 1]
                key = self.iv("key")
                if i == 0:
                    self.q = _nearest_scale_note(m, key, steps, self.q, 0.3)
                q = self.q if self.q is not None else round(m)
                notes = [k for k in range(q - 30, q + 31) if (k - key) % 12 in steps]
                j = notes.index(q) if q in notes else min(range(len(notes)), key=lambda a: abs(notes[a] - q))
                semis = notes[j + stepn] - q
            return 2 ** ((semis + self.det[i] / 100) / 12)
        return fn

    def process(self, x):
        n_v = len(_HARMONY_IV[self.iv("chord")])
        ys = self.ps.process(x, [(self._ratio_fn(0), 1.0), (self._ratio_fn(1), 1.0)])
        out = self.dry(x).astype(np.float32)
        lvl = self.v("level") / 100 * 0.9
        for i in range(2):
            y = self.dl[i](ys[i])
            if i < n_v:
                out = out + y * lvl
        return out


class Doubling(Effect):
    key = "double"
    name = "더블링"
    desc = ("같은 노래를 두 번 녹음해 겹친 것처럼 두껍게 만듭니다. 비틀즈 녹음실에서 쓰던 ADT 방식으로, "
            "살짝 늦고 음이 사람처럼 불규칙하게 흔들리는 목소리 2개를 겹칩니다.")
    params = [
        Param("amount", "두께 (%)", 0, 100, 50, 1, "겹친 목소리의 크기."),
        Param("detune", "음 흔들림 (cent)", 0, 30, 8, 1,
              "겹친 목소리의 음이 원래 목소리와 어긋나는 정도. 100 cent = 반음. 5~12 가 자연스럽습니다."),
        Param("delay", "시간 차이 (ms)", 8, 60, 22, 1, "겹친 목소리가 늦게 나오는 정도. 15~30 이 보통."),
    ]

    def reset(self):
        self.ring = Ring(self.sr)
        self.dr = [_Drift(self.sr, 0.7, 11), _Drift(self.sr, 0.55, 23)]
        self.lp = _butter(2, min(9000, self.sr * 0.4), "lowpass", fs=self.sr, output="sos")
        self.zi = np.zeros((1, 2))

    def process(self, x):
        n = len(x)
        self.ring.write(x)
        base = self.ring.t - n + np.arange(n)
        D = self.v("delay") * self.sr / 1000
        wet = np.zeros(n, np.float32)
        for i, (mult, dr) in enumerate(zip((1.0, 1.55), self.dr)):
            rate = dr.rate
            A = self.v("detune") / 1731.0 * self.sr / (2 * math.pi * rate)
            d = D * mult + A * dr.block(n)
            wet += _read_cubic(self.ring, base - np.maximum(d, 3))
        wet, self.zi = signal.sosfilt(self.lp, wet, zi=self.zi)
        return (x + wet * (self.v("amount") / 100 * 0.55)).astype(np.float32)


# ============================================================================
# 탭 3: 목소리 변조
# ============================================================================
class PitchShift(Effect):
    key = "pitch"
    name = "피치 (헬륨/괴물)"
    desc = ("목소리 높이를 바꿉니다. 성대 진동 단위로 자르고 붙이는 PSOLA 방식이라 울렁임이 적습니다. "
            "'음색 따라가기' 100 = 다람쥐 · 괴물 같은 만화 목소리, 0 = 같은 사람이 높게/낮게 말하는 소리. "
            "(지연 약 36ms)")
    params = [
        Param("semitones", "반음", -12, 12, 6, 1, "+ 는 높게, - 는 낮게. 12 반음 = 한 옥타브."),
        Param("follow", "음색 따라가기 (%)", 0, 100, 100, 5,
              "목구멍 크기(포먼트)도 같이 바꿀지. 100 = 만화 캐릭터(헬륨·괴물), 0 = 자연스러운 사람 목소리."),
        Param("mix", "믹스 (%)", 0, 100, 100, 1, "100 이면 바뀐 목소리만, 50 이면 원래 목소리와 반반(두 사람이 같이 말함)."),
    ]

    def reset(self):
        self.ps = _Psola(self.sr)
        self.dry = _Delay(self.ps.L)

    def process(self, x):
        r = 2 ** (self.v("semitones") / 12)
        f = r ** (self.v("follow") / 100)
        y = self.ps.process(x, [(lambda f0, T: r, f)])[0]
        m = self.v("mix") / 100
        return y if m >= 1 else self.dry(x) * (1 - m) + y * m


class GenderShift(Effect):
    key = "gender"
    name = "성별 변환"
    desc = ("목소리 높이와 음색(포먼트, 목구멍 크기)을 따로 바꿔 자연스러운 남↔여 목소리를 만듭니다. "
            "남→여: 높이 +5, 음색 +15 / 여→남: 높이 -5, 음색 -13 부터 시작해 보세요. (지연 약 36ms)")
    params = [
        Param("semitones", "목소리 높이 (반음)", -12, 12, 5, 0.5, "음 높이. 남→여 +4~+7, 여→남 -4~-7."),
        Param("formant", "음색 (포먼트 %)", -30, 30, 15, 1,
              "+ 는 작은 몸(여성·아이), - 는 큰 몸(남성·거인). 20 을 넘으면 만화 같아집니다."),
        Param("breath", "숨소리 (%)", 0, 100, 0, 1, "여성 목소리처럼 약간의 숨소리를 더합니다. 남→여 변환에 20~40."),
    ]

    def reset(self):
        self.ps = _Psola(self.sr)
        self.hp = _butter(2, min(3000, self.sr * 0.4), "highpass", fs=self.sr, output="sos")
        self.zi = np.zeros((1, 2))
        self.rng = np.random.default_rng(5)
        self.env = 0.0

    def process(self, x):
        r = 2 ** (self.v("semitones") / 12)
        f = 1 + self.v("formant") / 100
        y = self.ps.process(x, [(lambda f0, T: r, f)])[0]
        b = self.v("breath") / 100
        if b > 0:
            lvl = math.sqrt(float(np.mean(y * y)) + 1e-12)
            self.env += (lvl - self.env) * 0.3
            nz = self.rng.standard_normal(len(y)) * self.env * b * 0.5
            nz, self.zi = signal.sosfilt(self.hp, nz, zi=self.zi)
            y = y + nz.astype(np.float32)
        return y


ROBOT_MODES = ["모노톤 로봇 (일정한 음)", "금속 로봇", "링 모듈 (고전 SF)"]


class Robot(Effect):
    key = "robot"
    name = "로봇"
    desc = ("모노톤: 억양을 없애 한 음으로만 말하는 로봇(PSOLA, 지연 약 36ms). 금속: 모노톤 + 금속 울림. "
            "링 모듈: 목소리에 떨림을 곱하는 1960~70년대 SF 로봇(지연 없음).")
    params = [
        Param("mode", "방식", 0, 2, 0, choices=ROBOT_MODES, desc="로봇 소리의 종류."),
        Param("freq", "음 높이 (Hz)", 50, 400, 110, 1,
              "로봇 목소리의 음 높이(링 모듈은 떨림 주파수). 남자 90~130, 여자 180~250, 링 모듈 30~80."),
        Param("mix", "믹스 (%)", 0, 100, 100, 1, "원래 목소리와 섞는 비율."),
    ]

    def reset(self):
        self.ps = _Psola(self.sr)
        self.dry = _Delay(self.ps.L)
        self.phase = 0.0
        self.comb = Ring(self.sr // 10)

    def latency(self):
        return 0 if self.iv("mode") == 2 else self.ps.L

    def process(self, x):
        mode = self.iv("mode")
        fr = self.v("freq")
        n = len(x)
        if mode == 2:
            w = 2 * np.pi * fr / self.sr
            ph = self.phase + w * np.arange(n)
            self.phase = (self.phase + w * n) % (2 * np.pi)
            y = (x * np.sin(ph) * 1.4).astype(np.float32)
            dry = x
        else:
            y = self.ps.process(x, [(lambda f0, T: fr * T / self.sr, 1.0)])[0]
            dry = self.dry(x)
            if mode == 1:      # 금속 울림: 짧은 피드백 콤 필터 (로봇 음의 배음에 맞춤)
                D = max(8, int(self.sr / (fr * 3)))
                out = np.empty(n, np.float32)
                for s in range(0, n, D):
                    e = min(n, s + D)
                    d = self.comb.read_int(self.comb.t - D + np.arange(e - s))
                    seg = y[s:e] + 0.72 * d
                    self.comb.write(seg)
                    out[s:e] = seg
                y = out * 0.75
        m = self.v("mix") / 100
        return dry * (1 - m) + y * m


VOC_PITCH = ["고정 음", "목소리 따라가기", "따라가기 + 음정 보정"]
VOCODER_CHORDS = ["단음", "옥타브", "파워 코드 (5도)", "메이저 화음", "마이너 화음"]
_VOCODER_SEMI = [[0], [0, 12], [0, 7], [0, 4, 7], [0, 3, 7]]


class Vocoder(Effect):
    key = "vocoder"
    name = "보코더"
    desc = ("신디사이저가 내 말투로 말하는 소리(다프트 펑크 · 로봇 합창). 목소리를 18개 주파수 대역으로 나눠 "
            "각 대역의 크기로 신스 소리를 조절하는 정통 채널 보코더입니다. '목소리 따라가기'를 고르면 "
            "부르는 멜로디대로 신스 음이 따라갑니다.")
    params = [
        Param("pmode", "음 높이 방식", 0, 2, 0, choices=VOC_PITCH,
              desc="고정 음: 아래 '음 높이'로 고정. 따라가기: 내 목소리 음을 따라감. 음정 보정: 따라가되 반음에 딱딱 맞춤."),
        Param("freq", "음 높이 (Hz)", 55, 440, 110, 1, "'고정 음'일 때 신스 음 높이. 110 = 낮은 라, 220 = 한 옥타브 위."),
        Param("chord", "화음", 0, 4, 0, choices=VOCODER_CHORDS, desc="신스를 단음으로 낼지 화음으로 낼지."),
        Param("noise", "자음 또렷하게 (%)", 0, 100, 40, 1,
              "'ㅅ, ㅊ, ㅎ' 같은 자음이 잘 들리도록 원래 목소리의 고음과 잡음을 섞습니다."),
        Param("mix", "믹스 (%)", 0, 100, 100, 1, "원래 목소리와 섞는 비율."),
    ]
    BANDS = 18

    def reset(self):
        sr = self.sr
        top = min(7500.0, sr * 0.42)
        edges = np.geomspace(110.0, top, self.BANDS + 1)
        self.sos = [_butter(2, [edges[i], edges[i + 1]], "bandpass", fs=sr, output="sos")
                    for i in range(self.BANDS)]
        self.zb = [np.zeros((s.shape[0], 2, 2)) for s in self.sos]
        a = math.exp(-2 * math.pi * 35 / sr)            # 엔벨로프 추적 (약 5ms)
        self.eb, self.ea = [1 - a], [1, -a]
        self.ze = [np.zeros((2, 1)) for _ in self.sos]
        self.hp = _butter(4, min(5500, sr * 0.42), "highpass", fs=sr, output="sos")
        self.zhp = np.zeros((2, 2))
        self.phases = np.zeros(3)
        self.hist = np.zeros(2048)
        self.f = 110.0
        self.rng = np.random.default_rng(3)

    def _saw(self, n, f, i):
        inc = f / self.sr
        ph = (self.phases[i] + inc * np.arange(1, n + 1)) % 1.0
        self.phases[i] = ph[-1]
        y = 2 * ph - 1
        dt = inc
        m1 = ph < dt
        t1 = ph[m1] / dt
        y[m1] -= t1 + t1 - t1 * t1 - 1
        m2 = ph > 1 - dt
        t2 = (ph[m2] - 1) / dt
        y[m2] -= t2 * t2 + t2 + t2 + 1
        return y

    def process(self, x):
        n = len(x)
        pm = self.iv("pmode")
        if pm == 0:
            self.f = self.v("freq")
        else:
            self.hist = np.concatenate((self.hist[n:], x)) if n < 2048 else x[-2048:].astype(np.float64)
            if _block_db(self.hist[-1024:]) > -45:
                f0 = _yin(self.hist, self.sr, 70, 900, 0.2)
                if f0:
                    if pm == 2:
                        f0 = 440 * 2 ** (round(_midi(f0) - 69) / 12)
                    self.f = f0 if pm == 2 else self.f * 0.4 + f0 * 0.6
        car = np.zeros(n)
        for i, s in enumerate(_VOCODER_SEMI[self.iv("chord")]):
            car += self._saw(n, self.f * 2 ** (s / 12), i)
        nz = self.v("noise") / 100
        car += self.rng.standard_normal(n) * (0.03 + 0.22 * nz)
        out = np.zeros(n)
        mc = np.vstack((x, car))
        for b, sos in enumerate(self.sos):
            bb, self.zb[b] = signal.sosfilt(sos, mc, axis=-1, zi=self.zb[b])
            ee, self.ze[b] = signal.lfilter(self.eb, self.ea, np.abs(bb), axis=-1, zi=self.ze[b])
            out += bb[1] * (ee[0] / (ee[1] + 1e-3))
        hf, self.zhp = signal.sosfilt(self.hp, x, zi=self.zhp)
        y = (out * 1.5 + hf * nz * 1.6).astype(np.float32)
        m = self.v("mix") / 100
        return x * (1 - m) + y * m


class Whisper(Effect):
    key = "whisper"
    name = "속삭임"
    desc = ("성대의 울림을 없애 귓속말처럼 바꿉니다. 소리의 크기 모양은 두고 위상만 무작위로 섞는 "
            "'위스퍼라이제이션' 기법입니다. 유령 · 비밀 이야기 연출에 좋습니다. (지연 약 11ms)")
    params = [
        Param("mix", "믹스 (%)", 0, 100, 100, 1, "100 이면 완전한 속삭임, 낮추면 원래 목소리가 섞입니다."),
        Param("breath", "숨소리 톤 (dB)", 0, 12, 6, 0.5, "고음을 강조해 '스으-' 하는 숨소리를 진하게 합니다."),
        Param("gain", "크기 (dB)", -12, 12, 3, 0.5, "속삭임은 작게 들리므로 여기서 키웁니다."),
    ]

    def reset(self):
        N = 512 if self.sr <= 50000 else 1024
        self.stft = _Stft(N=N, H=N // 4)
        self.dry = _Delay(N)
        self.rng = np.random.default_rng(2)
        self._tilt = None

    def process(self, x):
        nb = self.stft.N // 2 + 1
        fr = np.linspace(0, self.sr / 2, nb)
        b = self.v("breath")
        if self._tilt is None or self._tilt[0] != b:
            t = np.clip((np.log2(np.maximum(fr, 50) / 1000)) / 3, -1, 1) * b  # 1kHz 기준 기울기
            t[fr < 250] -= 18                                                     # 속삭임엔 저음이 없음
            self._tilt = (b, 10 ** (t / 20))

        def wh(X):
            ph = self.rng.uniform(0, 2 * np.pi, len(X))
            return np.abs(X) * self._tilt[1] * np.exp(1j * ph)

        y = self.stft.process([x], wh) * (2.0 * _db2lin(self.v("gain")))
        m = self.v("mix") / 100
        return y if m >= 1 else self.dry(x) * (1 - m) + y * m


DIST_MODES = ["오버드라이브 (부드럽게)", "디스토션 (거칠게)", "퍼즈 (지글지글)"]


class Distortion(Effect):
    key = "dist"
    name = "디스토션"
    desc = ("소리를 일부러 찌그러뜨려 거칠고 공격적인 느낌을 냅니다. 2배 오버샘플링으로 처리해 "
            "디지털 잡음(에일리어싱)이 적고, 톤으로 거친 고음을 다듬을 수 있습니다.")
    params = [
        Param("mode", "방식", 0, 2, 0, choices=DIST_MODES,
              desc="오버드라이브: 진공관 앰프처럼 따뜻하게. 디스토션: 록 기타처럼. 퍼즈: 네모파처럼 지글지글."),
        Param("drive", "드라이브 (dB)", 0, 40, 18, 1, "찌그러짐 정도. 클수록 심해집니다."),
        Param("tone", "톤 (Hz)", 1000, 12000, 4500, 100, "높을수록 밝고 날카롭게, 낮을수록 어둡고 부드럽게."),
        Param("level", "출력 (dB)", -30, 6, -6, 1, "디스토션을 걸면 소리가 커지므로 여기서 맞춥니다."),
    ]

    def reset(self):
        self.h = signal.firwin(47, 0.45) * 1.0
        self.zu = np.zeros(len(self.h) - 1)
        self.zd = np.zeros(len(self.h) - 1)
        self.hp = _butter(1, 90, "highpass", fs=self.sr, output="sos")
        self.zhp = np.zeros((1, 2))
        self._tone = None

    def process(self, x):
        n = len(x)
        xh, self.zhp = signal.sosfilt(self.hp, x, zi=self.zhp)
        u = np.zeros(2 * n)
        u[::2] = xh * 2
        u, self.zu = signal.lfilter(self.h, 1, u, zi=self.zu)
        g = _db2lin(self.v("drive"))
        mode = self.iv("mode")
        v = u * g
        if mode == 0:
            bias = 0.25
            y = (np.tanh(v + bias) - math.tanh(bias)) / (1 + 0.1 * g ** 0.5)
        elif mode == 1:
            v = np.clip(v, -1.5, 1.5)
            y = v - v ** 3 / 6.75          # 1.5 에서 평평해지는 3차 클리퍼
        else:
            y = np.sign(v) * (1 - np.exp(-np.abs(v) * 4)) * 0.8
        y, self.zd = signal.lfilter(self.h, 1, y, zi=self.zd)
        y = y[::2]
        tone = min(self.v("tone"), self.sr * 0.45)
        if self._tone is None or self._tone[0] != tone:
            sos = _butter(2, tone, "lowpass", fs=self.sr, output="sos")
            self._tone = (tone, sos, np.zeros((1, 2)) if self._tone is None else self._tone[2])
        _, sos, zt = self._tone
        y, zt = signal.sosfilt(sos, y, zi=zt)
        self._tone = (tone, sos, zt)
        return (y * _db2lin(self.v("level")) * (0.5, 0.4, 0.33)[mode]).astype(np.float32)


class BitCrusher(Effect):
    key = "crush"
    name = "8비트 (비트크러셔)"
    desc = "샘플레이트와 비트 수를 일부러 낮춰 옛날 게임기 · 장난감처럼 지직거리는 디지털 소리를 만듭니다."
    params = [
        Param("rate", "샘플레이트 (Hz)", 1000, 24000, 8000, 100,
              "낮을수록 고음이 사라지고 금속성 잡음이 생깁니다. 8000 = 옛날 게임기, 4000 = 장난감."),
        Param("bits", "비트 수", 2, 16, 6, 1, "낮을수록 거칠고 지직거립니다. 8 = 8비트 게임, 4 이하 = 심하게 깨짐."),
        Param("mix", "믹스 (%)", 0, 100, 100, 1, "원래 소리와 섞는 비율."),
    ]

    def reset(self):
        self.ph = 0.0
        self.hold = 0.0

    def process(self, x):
        n = len(x)
        step = min(1.0, self.v("rate") / self.sr)
        ph = self.ph + step * np.arange(1, n + 1)
        k = np.floor(ph)
        new = np.diff(np.concatenate(([math.floor(self.ph)], k))) > 0
        idx = np.where(new, np.arange(n), -1)
        idx = np.maximum.accumulate(idx)
        held = np.where(idx >= 0, x[np.maximum(idx, 0)], self.hold)
        self.hold = float(held[-1])
        self.ph = float(ph[-1] - math.floor(ph[-1]))
        q = 2 ** (self.iv("bits") - 1)
        y = np.round(held * q) / q
        m = self.v("mix") / 100
        return (x * (1 - m) + y * m).astype(np.float32)


PHONE_MODES = ["전화", "무전기", "확성기 (메가폰)", "옛날 라디오"]


class Telephone(Effect):
    key = "phone"
    name = "전화 / 라디오"
    desc = ("전화기 · 무전기 · 확성기 · 옛날 라디오 소리를 흉내 냅니다. 무전기는 말이 끝날 때 '치익' 소리가 나고, "
            "라디오는 지직거림과 웅- 소리가 섞입니다.")
    params = [
        Param("mode", "방식", 0, 3, 0, choices=PHONE_MODES, desc="흉내 낼 기기."),
        Param("crunch", "찌그러짐 (%)", 0, 100, 40, 1, "스피커가 찢어지는 느낌의 정도."),
        Param("noise", "잡음 (%)", 0, 100, 30, 1, "기기 특유의 잡음 양 (쉬-, 지직, 웅-)."),
    ]
    _BANDS = [(300, 3400), (450, 2700), (400, 4500), (180, 4200)]

    def reset(self):
        self._mode = None
        self.rng = np.random.default_rng(7)
        self.comb = Ring(4096)
        self.talk = 0.0
        self.quiet = 0.0
        self.burst = 0
        self.t = 0

    def _design(self, mode):
        lo, hi = self._BANDS[mode]
        hi = min(hi, self.sr * 0.42)
        sos = _butter(3 if mode != 1 else 4, [lo, hi], "bandpass", fs=self.sr, output="sos")
        if mode == 2:   # 확성기 나팔 공진
            sos = np.vstack((sos, _biquad_sos("peak", self.sr, 1800, 9, 1.8)))
        self.sos = sos
        self.zi = np.zeros((sos.shape[0], 2))
        self.zn = np.zeros((sos.shape[0], 2))
        self._mode = mode

    def process(self, x):
        mode = self.iv("mode")
        if mode != self._mode:
            self._design(mode)
        n = len(x)
        c = self.v("crunch") / 100
        nz = self.v("noise") / 100
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        lvl = _block_db(x)
        talking = lvl > -45
        noise = np.zeros(n)
        if mode == 0:       # 전화: 8bit μ-law 코덱 느낌 + 약한 쉬-
            d = 1 + 6 * c
            y = np.tanh(y * d) / math.tanh(d)
            mu = 255.0
            e = np.sign(y) * np.log1p(mu * np.abs(y)) / math.log1p(mu)
            e = np.round(e * 127) / 127
            y = np.sign(e) * ((1 + mu) ** np.abs(e) - 1) / mu
            noise = self.rng.standard_normal(n) * 0.004 * nz
        elif mode == 1:     # 무전기: 강한 클리핑 + 말할 때만 지직 + 끝날 때 '치익'
            d = 3 + 25 * c
            y = np.clip(y * d, -1, 1) * 0.6
            dt = n / self.sr
            if talking:
                self.talk += dt
                self.quiet = 0.0
                noise = self.rng.standard_normal(n) * 0.05 * nz
            else:
                self.quiet += dt
                if self.talk > 0.3 and self.quiet > 0.12:
                    self.burst = int(0.18 * self.sr)
                if self.quiet > 0.12:
                    self.talk = 0.0
            if self.burst > 0:
                k = min(n, self.burst)
                env = np.linspace(1, 0.3, k) * (0.25 + 0.25 * nz)
                noise[:k] += self.rng.standard_normal(k) * env
                self.burst -= k
        elif mode == 2:     # 확성기: 강한 포화 + 나팔 울림
            d = 2 + 14 * c
            y = np.tanh(y * d) / math.tanh(d) * 0.7
            D = int(0.0009 * self.sr)
            out = np.empty(n)
            for s in range(0, n, D):
                e = min(n, s + D)
                dl = self.comb.read_int(self.comb.t - D + np.arange(e - s))
                seg = y[s:e] + 0.35 * dl
                self.comb.write(seg.astype(np.float32))
                out[s:e] = seg
            y = out * 0.8
            noise = self.rng.standard_normal(n) * 0.003 * nz
        else:               # 옛날 라디오: 진공관 비대칭 포화 + 험 + 지직
            d = 1 + 8 * c
            y = (np.tanh(y * d + 0.2) - math.tanh(0.2)) / math.tanh(d) * 0.9
            tt = (self.t + np.arange(n)) / self.sr
            hum = 0.006 * np.sin(2 * np.pi * 60 * tt) + 0.003 * np.sin(2 * np.pi * 180 * tt)
            crack = (self.rng.random(n) < 0.0015 * nz) * self.rng.standard_normal(n) * 0.25
            noise = (self.rng.standard_normal(n) * 0.008 + crack) * nz + hum * nz
        self.t += n
        if nz > 0 and np.any(noise):
            nf, self.zn = signal.sosfilt(self.sos, noise, zi=self.zn)
            y = y + nf * (1.0 if mode != 3 else 0.7)
        return y.astype(np.float32) * (0.38, 0.3, 0.4, 0.36)[mode]


class LowPass(Effect):
    key = "lpf"
    name = "로우패스 (먹먹하게)"
    desc = "높은 소리를 잘라 벽 너머 · 물속 · 이불 속에서 들리는 것처럼 먹먹하게 만듭니다."
    params = [
        Param("cutoff", "차단 주파수 (Hz)", 200, 8000, 1000, 50, "낮을수록 더 먹먹합니다. 400 근처 = 옆방, 200 = 물속."),
        Param("reso", "공명 (%)", 0, 100, 15, 1, "차단 주파수 근처를 강조해 '우웅' 하는 특징을 만듭니다. 0 = 자연스럽게."),
    ]

    def reset(self):
        self._k = None
        self.zi = np.zeros((2, 2))

    def process(self, x):
        k = (self.v("cutoff"), self.v("reso"))
        if k != self._k:
            fc = min(k[0], self.sr * 0.45)
            q = 0.707 + (k[1] / 100) ** 1.5 * 7
            b = _biquad_lp(self.sr, fc, q)
            b2 = _biquad_lp(self.sr, fc, 0.707)
            self.sos = np.array([b, b2])
            self._k = k
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        if k[1] > 30:
            y = y / (1 + (k[1] - 30) / 35)
        return y.astype(np.float32)


def _biquad_lp(fs, f, q):
    w0 = 2 * math.pi * f / fs
    cs, sn = math.cos(w0), math.sin(w0)
    al = sn / (2 * q)
    b = [(1 - cs) / 2, 1 - cs, (1 - cs) / 2]
    a = [1 + al, -2 * cs, 1 - al]
    return [b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]


# ============================================================================
# 탭 4: 공간 · 움직임
# ============================================================================
CHORUS_VOICES = ["2명", "3명", "4명"]


class Chorus(Effect):
    key = "chorus"
    name = "코러스"
    desc = ("살짝 늦고 음이 흔들리는 목소리 여러 개를 겹쳐 여러 명이 같이 부르는 듯 풍성하게 만듭니다. "
            "목소리마다 흔들림이 달라 기계적인 '울렁임'이 적습니다.")
    params = [
        Param("rate", "속도 (Hz)", 0.1, 5, 0.8, 0.1, "흔들림의 빠르기. 0.3~1 이 자연스럽습니다."),
        Param("depth", "깊이 (ms)", 0.5, 8, 2.5, 0.5, "흔들림의 크기. 크면 음이 출렁입니다."),
        Param("voices", "목소리 수", 0, 2, 1, choices=CHORUS_VOICES, desc="겹치는 목소리 개수."),
        Param("mix", "믹스 (%)", 0, 100, 45, 1, "겹치는 목소리의 양."),
    ]
    BASE = (12.0, 17.0, 22.0, 27.0)
    RATES = (1.0, 1.13, 0.87, 1.27)

    def reset(self):
        self.ring = Ring(self.sr)
        self.phase = np.array([0.0, 2.1, 4.2, 1.0])
        self.dr = [_Drift(self.sr, 0.4, 30 + i) for i in range(4)]

    def process(self, x):
        n = len(x)
        nv = self.iv("voices") + 2
        self.ring.write(x)
        k = np.arange(n)
        base = (self.ring.t - n + k).astype(np.float64)
        depth = self.v("depth")
        wet = np.zeros(n, np.float32)
        for i in range(nv):
            w = 2 * np.pi * self.v("rate") * self.RATES[i] / self.sr
            ph = self.phase[i] + w * k
            self.phase[i] = (self.phase[i] + w * n) % (2 * np.pi)
            d = (self.BASE[i] + depth * (0.5 + 0.5 * np.sin(ph)) + 0.3 * depth * self.dr[i].block(n))
            wet += _read_cubic(self.ring, base - np.maximum(d, 1) * self.sr / 1000)
        wet /= math.sqrt(nv)
        m = self.v("mix") / 100
        return (x * (1 - 0.35 * m) + wet * m * 0.8).astype(np.float32)


class Flanger(Effect):
    key = "flanger"
    name = "플랜저"
    desc = "'슈우웅~' 제트기가 지나가는 듯 휘몰아치는 소리. 아주 짧은 지연을 천천히 흔들어 만듭니다."
    params = [
        Param("rate", "속도 (Hz)", 0.05, 3, 0.25, 0.05, "휘몰아치는 빠르기."),
        Param("depth", "깊이 (ms)", 0.3, 6, 2.5, 0.1, "휘어지는 폭."),
        Param("feedback", "공명 (%)", -90, 90, 60, 1, "+ 는 쇳소리처럼 강하게, - 는 텅 빈 소리. 0 은 부드럽게."),
        Param("mix", "믹스 (%)", 0, 100, 50, 1, "효과의 양. 50 에서 가장 진합니다."),
    ]
    MIN_D = 0.6   # ms

    def reset(self):
        self.ring = Ring(self.sr // 5)
        self.phase = 0.0

    def process(self, x):
        n = len(x)
        w = 2 * np.pi * self.v("rate") / self.sr
        ph = self.phase + w * np.arange(n)
        self.phase = (self.phase + w * n) % (2 * np.pi)
        d = (self.MIN_D + self.v("depth") * (0.5 - 0.5 * np.cos(ph))) * self.sr / 1000
        fb = self.v("feedback") / 100
        m = self.v("mix") / 100
        out = np.empty(n, np.float32)
        chunk = max(4, int(self.MIN_D * self.sr / 1000) - 3)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            pos = (self.ring.t + np.arange(e - s)) - d[s:e]
            dl = _read_cubic(self.ring, pos)
            self.ring.write(x[s:e] + fb * dl)
            out[s:e] = x[s:e] * (1 - m) + dl * m
        return out * (1.4 / (1 + abs(fb) * 0.4))


PHASER_STAGES = ["4단", "6단", "8단", "12단"]


class Phaser(Effect):
    key = "phaser"
    name = "페이저"
    desc = ("소리가 우주적으로 '휘익휘익' 휘감기는 효과. 위상을 돌리는 올패스 필터 여러 단을 천천히 움직이고 "
            "원래 소리와 섞어 움직이는 홈(노치)을 만드는 정통 방식입니다.")
    params = [
        Param("rate", "속도 (Hz)", 0.05, 5, 0.4, 0.05, "휘감기는 빠르기."),
        Param("depth", "깊이 (%)", 0, 100, 80, 1, "휘감기는 폭."),
        Param("feedback", "공명 (%)", 0, 100, 50, 1, "클수록 홈이 날카로워져 '쥬우웅' 하는 특징이 진해집니다."),
        Param("stages", "단계", 0, 3, 1, choices=PHASER_STAGES, desc="단계가 많을수록 홈이 많아져 진하고 복잡해집니다."),
        Param("mix", "믹스 (%)", 0, 100, 100, 1, "효과의 양. 100 에서 홈이 가장 깊습니다."),
    ]
    SUB = 32
    SPREAD = (1.0, 1.9, 3.4, 5.6, 8.9, 13.0)    # 단마다 살짝 다른 주파수 → 홈이 고르게 퍼짐

    def reset(self):
        self.phase = 0.0
        self.zi = np.zeros((6, 2))

    def process(self, x):
        n = len(x)
        nb = (4, 6, 8, 12)[self.iv("stages")] // 2
        q = 0.4 + (self.v("feedback") / 100) ** 1.5 * 4.0
        depth = self.v("depth") / 100
        lo = 180.0
        span = 1 + 7 * depth
        w = 2 * np.pi * self.v("rate") / self.sr
        y = np.empty(n)
        xd = np.asarray(x, np.float64)
        sos = np.zeros((nb, 6))
        zi = self.zi[:nb]
        for s in range(0, n, self.SUB):
            e = min(n, s + self.SUB)
            lfo = 0.5 - 0.5 * math.cos(self.phase)
            self.phase = (self.phase + w * (e - s)) % (2 * np.pi)
            base = lo * span ** lfo
            for i in range(nb):
                fc = min(base * self.SPREAD[i], self.sr * 0.45)
                w0 = 2 * math.pi * fc / self.sr
                al = math.sin(w0) / (2 * q)
                c = -2 * math.cos(w0)
                a0 = 1 + al
                sos[i] = [(1 - al) / a0, c / a0, 1.0, 1.0, c / a0, (1 - al) / a0]
            y[s:e], zi = signal.sosfilt(sos, xd[s:e], zi=zi)
        self.zi[:nb] = zi
        m = self.v("mix") / 100
        return (x * (1 - 0.5 * m) + y * (0.5 * m)).astype(np.float32) * (1.0 + 0.25 * m)


TREM_SHAPES = ["사인 (부드럽게)", "삼각", "사각 (끊기듯)"]


class Tremolo(Effect):
    key = "trem"
    name = "트레몰로 (떨림)"
    desc = "소리 크기가 규칙적으로 출렁여 '부르르' 떨리는 소리를 만듭니다."
    params = [
        Param("rate", "속도 (Hz)", 1, 20, 6, 0.5, "초당 떨림 횟수."),
        Param("depth", "깊이 (%)", 0, 100, 70, 1, "100 이면 소리가 완전히 끊겼다 이어지기를 반복합니다."),
        Param("shape", "모양", 0, 2, 0, choices=TREM_SHAPES, desc="떨림의 모양. 사각은 헬리콥터처럼 뚝뚝 끊깁니다."),
    ]

    def reset(self):
        self.phase = 0.0

    def process(self, x):
        n = len(x)
        w = 2 * np.pi * self.v("rate") / self.sr
        ph = self.phase + w * np.arange(n)
        self.phase = (self.phase + w * n) % (2 * np.pi)
        sh = self.iv("shape")
        if sh == 0:
            l = 0.5 + 0.5 * np.sin(ph)
        elif sh == 1:
            l = np.abs(((ph / np.pi) % 2) - 1)
        else:
            l = 0.5 + 0.5 * np.tanh(6 * np.sin(ph)) / math.tanh(6)
        g = 1 - self.v("depth") / 100 * l
        return (x * g).astype(np.float32)


STUTTER_MODES = ["말 첫소리 반복 (D-D-Don't)", "박자 반복 (BPM)", "랜덤 글리치"]


class Stutter(Effect):
    key = "stutter"
    name = "스터터 / 글리치"
    desc = ("말 첫소리 반복: 말을 시작할 때 첫 조각을 '다-다-단' 반복한 뒤 이어서 말합니다(밀린 시간은 쉬는 동안 "
            "따라잡음). 박자 반복: 정해진 템포로 조각을 반복. 랜덤 글리치: 반복 · 뒤집기 · 빨리감기 · "
            "테이프 멈춤이 무작위로 튀어나옵니다.")
    params = [
        Param("mode", "방식", 0, 2, 0, choices=STUTTER_MODES, desc="반복이 일어나는 방식."),
        Param("length", "조각 길이 (ms)", 20, 300, 90, 5, "반복할 조각의 길이. 짧을수록 '드르르륵'."),
        Param("repeats", "반복 횟수", 2, 8, 3, 1, "같은 조각을 몇 번 들려줄지."),
        Param("bpm", "템포 (BPM)", 60, 200, 120, 1, "'박자 반복'에서 한 박자마다 반복이 시작됩니다."),
        Param("chance", "빈도 (%)", 0, 100, 60, 5, "반복 · 글리치가 일어날 확률."),
    ]
    MAX_LAG = 0.8   # 초

    def reset(self):
        self.ring = Ring(self.sr * 4)
        self.rng = np.random.default_rng()
        self.p = float(self.sr * 4)        # 읽는 위치(절대)
        self.ring.t = self.sr * 4
        self.queue = []                     # (시작, 길이, 속도, 뒤집기, 이어읽기)
        self.silent = 1.0
        self.voiced_t = 0.0
        self.onset_at = None
        self.beat_t = 0.0
        self.next_glitch = 1.0
        self.fade = max(8, int(0.002 * self.sr))

    def _seg(self, start, length, speed=1.0, rev=False):
        L = int(length)
        k = np.arange(L, dtype=np.float64)
        if rev:
            pos = start + (L - 1 - k) * speed
        elif isinstance(speed, np.ndarray):
            pos = start + np.concatenate(([0.0], np.cumsum(speed[:-1])))
        else:
            pos = start + k * speed
        y = self.ring.read(pos).astype(np.float32)
        f = min(self.fade, L // 2)
        if f > 0:
            r = np.linspace(0, 1, f, dtype=np.float32)
            y[:f] *= r
            y[-f:] *= r[::-1]
        return y

    def _trigger(self, now_read):
        L = int(self.v("length") * self.sr / 1000)
        reps = self.iv("repeats")
        mode = self.iv("mode")
        if mode == 2:
            kind = self.rng.integers(0, 4)
            if kind == 0:      # 짧은 반복
                L2 = max(L // 2, int(0.03 * self.sr))
                for _ in range(reps):
                    self.queue.append(self._seg(now_read, L2))
            elif kind == 1:    # 뒤집기
                self.queue.append(self._seg(now_read, L * 2, rev=True))
            elif kind == 2:    # 빨리감기 (음이 높아짐)
                self.queue.append(self._seg(now_read, L, speed=2.0))
            else:              # 테이프 멈춤 (점점 느려짐)
                M = int(L * 2.2)
                sp = np.linspace(1.0, 0.1, M)
                self.queue.append(self._seg(now_read, M, speed=sp))
            return
        for _ in range(reps - 1):
            self.queue.append(self._seg(now_read - L, L))

    def process(self, x):
        n = len(x)
        self.ring.write(x)
        dt = n / self.sr
        lvl = _block_db(x)
        mode = self.iv("mode")
        L = int(self.v("length") * self.sr / 1000)
        if lvl > -42:
            self.voiced_t += dt
            if self.silent > 0.15 and mode == 0 and self.rng.random() * 100 < self.v("chance"):
                self.onset_at = self.ring.t - n       # 말 시작 위치
            self.silent = 0.0
        else:
            self.silent += dt
            self.voiced_t = 0.0
        out = np.empty(n, np.float32)
        i = 0
        while i < n:
            if self.queue:
                seg = self.queue[0]
                k = min(n - i, len(seg))
                out[i:i + k] = seg[:k]
                if k < len(seg):
                    self.queue[0] = seg[k:]
                else:
                    self.queue.pop(0)
                i += k
                continue
            # 이어 읽기
            lag = self.ring.t - self.p
            if lag > n - i and self.silent > 0.08 or lag > self.MAX_LAG * self.sr:
                # 쉬는 동안(또는 너무 밀리면) 실시간으로 따라잡기
                self.p = float(self.ring.t - (n - i))
            k = n - i
            if self.onset_at is not None and self.p < self.onset_at + L <= self.p + k:
                k = int(self.onset_at + L - self.p)
                if k <= 0:
                    k = 1
            avail = int(self.ring.t - self.p)
            k = max(0, min(k, avail))
            if k == 0:
                out[i:] = 0
                break
            out[i:i + k] = self.ring.read_int(np.arange(int(self.p), int(self.p) + k))
            self.p += k
            i += k
            if self.onset_at is not None and self.p >= self.onset_at + L:
                self._trigger(self.onset_at + L)
                self.onset_at = None
            if mode == 1:
                self.beat_t += k / self.sr
                if self.beat_t >= 60.0 / self.v("bpm"):
                    self.beat_t = 0.0
                    if lvl > -42 and self.rng.random() * 100 < self.v("chance"):
                        self.queue.append(self._seg(self.p - L, L))
                        for _ in range(self.iv("repeats") - 2):
                            self.queue.append(self._seg(self.p - L, L))
                        self.p += L * (self.iv("repeats") - 1)      # 반복한 만큼 실시간 입력은 건너뜀
            elif mode == 2 and lvl > -42:
                self.next_glitch -= k / self.sr
                if self.next_glitch <= 0:
                    self.next_glitch = self.rng.uniform(0.3, 1.5) * (100 / max(5, self.v("chance")))
                    self._trigger(self.p)
        return out


class Echo(Effect):
    key = "echo"
    name = "에코 (딜레이)"
    desc = "목소리가 일정 간격으로 되풀이되며 작아지는 메아리. ('야호~ 야호~')"
    params = [
        Param("time", "간격 (ms)", 50, 1500, 350, 10, "되풀이되는 간격. 짧으면 겹친 느낌, 길면 산 메아리."),
        Param("feedback", "반복 (%)", 0, 90, 45, 1, "클수록 오래 반복됩니다. 0 이면 한 번만."),
        Param("mix", "크기 (%)", 0, 100, 50, 1, "메아리 소리의 크기."),
    ]

    def reset(self):
        self.ring = Ring(self.sr * 2)

    def process(self, x):
        n = len(x)
        D = max(int(self.v("time") * self.sr / 1000), n)
        pos = self.ring.t - D + np.arange(n)
        d = self.ring.read_int(pos)
        self.ring.write(x + d * (self.v("feedback") / 100.0))
        return x + d * (self.v("mix") / 100.0)




class Reverb(Effect):
    """Freeverb 구조(8 콤 + 4 올패스)를 블록 단위로 벡터화한 리버브."""
    key = "reverb"
    name = "리버브 (울림)"
    desc = "방·홀·성당·노래방 같은 공간의 울림을 더합니다. 노래에 약하게 걸면 훨씬 자연스럽습니다."
    params = [
        Param("room", "공간 크기 (%)", 0, 100, 70, 1, "클수록 울림이 오래 남습니다. (작은 방 → 큰 홀)"),
        Param("damp", "고음 흡수 (%)", 0, 100, 40, 1, "클수록 울림이 부드럽고 따뜻하고, 작을수록 밝고 쨍합니다."),
        Param("mix", "울림 양 (%)", 0, 100, 35, 1, "원래 목소리에 더하는 울림의 양. 노래는 15~30 추천."),
    ]
    COMBS = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617]
    APS = [556, 441, 341, 225]

    def reset(self):
        s = self.sr / 44100.0
        self.cd = [int(c * s) for c in self.COMBS]
        self.ad = [int(a * s) for a in self.APS]
        self.crings = [Ring(d + 4096) for d in self.cd]
        self.czi = [np.zeros(1) for _ in self.cd]
        self.arings = [Ring(d + 4096) for d in self.ad]
        self.chunk = min(self.ad) - 1

    def _chunk(self, x):
        n = len(x)
        k = np.arange(n)
        fb = 0.70 + 0.28 * self.v("room") / 100.0
        damp = 0.4 * self.v("damp") / 100.0
        b, a = [1 - damp], [1, -damp]
        inp = x * 0.015
        acc = np.zeros(n, np.float32)
        for i, (ring, d) in enumerate(zip(self.crings, self.cd)):
            out = ring.read_int(ring.t - d + k)
            fs, self.czi[i] = signal.lfilter(b, a, out, zi=self.czi[i])
            ring.write(inp + fs * fb)
            acc += out
        for ring, d in zip(self.arings, self.ad):
            bo = ring.read_int(ring.t - d + k)
            ring.write(acc + bo * 0.5)
            acc = bo - acc
        return acc

    def process(self, x):
        parts = [self._chunk(x[i:i + self.chunk]) for i in range(0, len(x), self.chunk)]
        wet = np.concatenate(parts) if len(parts) > 1 else parts[0]
        return x + wet * (3.0 * self.v("mix") / 100.0)



# ----------------------------------------------------------------------------
# 처리 순서 · 탭 구성 · 프리셋
# ----------------------------------------------------------------------------
# 효과 체인 순서 (위에서 아래로 적용)
EFFECT_CLASSES = [
    HighPass, NoiseReduction, NoiseGate, DeEsser, Equalizer, Compressor,
    AutoTune, PitchShift, GenderShift, Harmony, Doubling,
    Robot, Vocoder, Whisper, Distortion, BitCrusher, Telephone, LowPass,
    Chorus, Flanger, Phaser, Tremolo, Stutter, Echo, Reverb,
    Limiter,
]

# 화면 탭 (표시 순서 = 단축키 순서)
TABS = [
    ("음질 정리", ["hpf", "denoise", "gate", "deess", "eq", "comp", "limiter"]),
    ("노래", ["autotune", "harmony", "double"]),
    ("목소리 변조", ["pitch", "gender", "robot", "vocoder", "whisper", "dist", "crush", "phone", "lpf"]),
    ("공간 · 움직임", ["chorus", "flanger", "phaser", "trem", "stutter", "echo", "reverb"]),
]
TAB_DESC = {
    "음질 정리": "잡음을 줄이고 목소리를 또렷하고 고르게 다듬는 효과",
    "노래": "노래 녹음에 쓰는 음정 보정 · 화음 · 두께 효과",
    "목소리 변조": "다른 사람 · 캐릭터 · 기계 목소리로 바꾸는 효과",
    "공간 · 움직임": "울림 · 메아리 · 흔들림 · 반복 같은 공간과 움직임 효과",
}
DISPLAY_ORDER = [k for _, keys in TABS for k in keys]
HOTKEYS = list("1234567890QWERTYUIOPASDFGH")  # DISPLAY_ORDER 순서대로


def create_effects():
    return [cls() for cls in EFFECT_CLASSES]


# 빠른 프리셋: 이름 → (설명, {효과키: {파라미터: 값}})
# 목록에 있는 효과는 기본값에서 시작해 지정 값으로 바뀌고, 없는 효과는 꺼집니다.
PRESETS = {
    "방송 보이스": ("잡음 없이 또렷하고 고른 방송 · 유튜브용 목소리",
                {"hpf": {"cutoff": 90}, "denoise": {"strength": 60}, "gate": {"threshold": -55},
                 "deess": {}, "eq": {"low": 2, "mid": -2, "midf": 400, "high": 2, "air": 2},
                 "comp": {"threshold": -26, "ratio": 4, "attack": 8, "makeup": 8}, "limiter": {}}),
    "노래방": ("노래 녹음용: 음질 정리 + 두께 + 노래방 울림",
            {"hpf": {"cutoff": 100}, "denoise": {"strength": 50}, "deess": {},
             "comp": {"threshold": -24, "ratio": 3, "attack": 15, "makeup": 6},
             "double": {"amount": 30}, "echo": {"time": 300, "feedback": 20, "mix": 15},
             "reverb": {"room": 70, "damp": 40, "mix": 25}, "limiter": {}}),
    "음정 보정": ("자연스러운 오토튠 (음정만 살짝 맞춤) + 울림",
              {"hpf": {"cutoff": 100}, "autotune": {"speed": 60, "amount": 80},
               "comp": {"threshold": -24, "ratio": 3, "makeup": 6},
               "reverb": {"room": 60, "mix": 20}, "limiter": {}}),
    "T-Pain 오토튠": ("음이 딱딱 꺾이는 기계적인 힙합 오토튠",
                    {"hpf": {"cutoff": 100}, "autotune": {"speed": 0},
                     "double": {"amount": 25, "detune": 5},
                     "reverb": {"room": 50, "mix": 15}, "limiter": {}}),
    "극적 오토튠": ("세 음으로만 크게 꺾이는 과장된 오토튠 (노래에 맞춰 키를 바꾸세요)",
               {"hpf": {"cutoff": 150}, "comp": {"threshold": -24, "ratio": 4, "attack": 8, "makeup": 6},
                "autotune": {"key": 3, "scale": 5, "speed": 0}, "limiter": {}}),
    "말 오토튠": ("짧게 말해도 음이 크게 꺾이는 말하기용 오토튠",
              {"hpf": {"cutoff": 150}, "comp": {"threshold": -24, "ratio": 4, "attack": 8, "makeup": 6},
               "autotune": {"key": 3, "scale": 3, "speed": 0, "expand": 250}, "limiter": {}}),
    "혼자 화음": ("3도 · 5도 위 목소리가 같이 불러 주는 화음",
              {"hpf": {"cutoff": 100}, "harmony": {"chord": 4, "level": 50},
               "reverb": {"room": 70, "mix": 25}, "limiter": {}}),
    "여자 목소리": ("남자 → 여자 목소리 (높이와 음색을 따로 바꿈)",
               {"hpf": {"cutoff": 120}, "gender": {"semitones": 5, "formant": 15, "breath": 25},
                "eq": {"low": -2, "air": 3}, "limiter": {}}),
    "남자 목소리": ("여자 → 남자 목소리 (높이와 음색을 따로 바꿈)",
               {"gender": {"semitones": -5, "formant": -13}, "eq": {"low": 3}, "limiter": {}}),
    "헬륨 가스": ("풍선 가스 마신 다람쥐 목소리", {"pitch": {"semitones": 7, "follow": 100}, "limiter": {}}),
    "괴물": ("낮고 거친 괴물 목소리",
           {"pitch": {"semitones": -7, "follow": 100}, "dist": {"mode": 0, "drive": 10, "tone": 3000, "level": 0},
            "reverb": {"room": 50, "damp": 50, "mix": 20}, "limiter": {}}),
    "다스베이더": ("굵고 낮은 기계 호흡기 목소리",
              {"gender": {"semitones": -4, "formant": -18}, "comp": {"threshold": -30, "ratio": 6, "makeup": 14},
               "phone": {"mode": 2, "crunch": 15, "noise": 0},
               "flanger": {"rate": 0.1, "depth": 0.5, "feedback": 30, "mix": 25}, "limiter": {}}),
    "로봇": ("억양 없이 한 음으로 말하는 금속 로봇", {"robot": {"mode": 1, "freq": 110}, "limiter": {}}),
    "다프트 펑크": ("부르는 멜로디를 따라가는 신스 보코더",
               {"gate": {"threshold": -50}, "vocoder": {"pmode": 2, "chord": 1, "noise": 40},
                "chorus": {"rate": 0.6, "depth": 2, "mix": 35}, "limiter": {}}),
    "외계인": ("우주에서 온 이상한 목소리",
            {"pitch": {"semitones": 4, "follow": 40}, "robot": {"mode": 2, "freq": 70, "mix": 35},
             "flanger": {"rate": 0.4, "feedback": 60, "mix": 40}, "comp": {"threshold": -26, "makeup": 8}, "echo": {"time": 120, "feedback": 30, "mix": 20},
             "limiter": {}}),
    "유령": ("속삭이며 울리는 으스스한 목소리",
           {"whisper": {"mix": 85}, "pitch": {"semitones": -3, "follow": 0, "mix": 40},
            "trem": {"rate": 4, "depth": 25}, "reverb": {"room": 95, "damp": 30, "mix": 60}, "limiter": {}}),
    "무전기": ("치익- 거리는 무전기 (말 끝에 무전 소리)",
            {"gate": {"threshold": -45, "release": 150}, "phone": {"mode": 1, "crunch": 50, "noise": 50},
             "limiter": {}}),
    "옛날 라디오": ("지직거리는 1940년대 라디오", {"phone": {"mode": 3, "crunch": 40, "noise": 40}, "limiter": {}}),
    "8비트 게임": ("옛날 게임기 캐릭터 목소리",
               {"crush": {"rate": 6000, "bits": 5}, "pitch": {"semitones": 3, "follow": 100}, "limiter": {}}),
    "글리치": ("말이 '다다닥' 튀고 뒤집히는 디지털 오류",
            {"stutter": {"mode": 2, "length": 80, "repeats": 3, "chance": 60},
             "phaser": {"rate": 0.8, "mix": 60}, "limiter": {}}),
}
