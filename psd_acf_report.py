#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import math
import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf
from scipy.signal import get_window

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import librosa  # noqa: E402
import librosa.display  # noqa: E402


@dataclass(frozen=True)
class WavSummary:
    path: Path
    audio_samplerate: int
    channels: int
    audio_frames_analyzed: int
    audio_duration_s_analyzed: float
    format: str
    subtype: str
    peak: float
    rms: float
    mean: float
    stft_win_ms: float
    stft_hop_ms: float
    stft_n_fft: int
    stft_win_length: int
    stft_hop_length: int
    stft_n_frames: int
    mel_n_mels: int
    mel_fmin: float
    mel_fmax: float
    mel_scale: str
    acf_max_lag_ms: float
    acf_n_lags: int
    plot_meta: PlotMeta
    plot_png_base64: str


@dataclass(frozen=True)
class AudioInfo:
    samplerate: int
    channels: int
    frames: int
    format: str
    subtype: str


@dataclass(frozen=True)
class PlotMeta:
    t_start_s: float
    t_end_s: float
    mel_bbox: tuple[float, float, float, float]
    psd_bbox: tuple[float, float, float, float]
    acf_bbox: tuple[float, float, float, float]


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def load_audio_mono(path: Path, *, max_seconds: float | None) -> tuple[np.ndarray, AudioInfo]:
    sf_info = sf.info(path)
    info = AudioInfo(
        samplerate=int(sf_info.samplerate),
        channels=int(sf_info.channels),
        frames=int(sf_info.frames),
        format=str(sf_info.format),
        subtype=str(sf_info.subtype),
    )
    frames_to_read = info.frames
    if max_seconds is not None:
        frames_to_read = min(frames_to_read, int(math.ceil(max_seconds * info.samplerate)))

    x, _samplerate = sf.read(path, frames=frames_to_read, dtype="float32", always_2d=True)
    x_mono = x.mean(axis=1)
    return x_mono, info


def _stft_lengths(
    samplerate: int,
    *,
    win_ms: float,
    hop_ms: float,
    n_fft: int | None,
) -> tuple[int, int, int]:
    win_length = int(round(win_ms * samplerate / 1000.0))
    hop_length = int(round(hop_ms * samplerate / 1000.0))
    win_length = max(16, win_length)
    hop_length = max(1, hop_length)

    if n_fft is None or int(n_fft) <= 0:
        n_fft_eff = _next_pow2(win_length)
    else:
        n_fft_eff = int(n_fft)
    n_fft_eff = max(n_fft_eff, win_length)
    return win_length, hop_length, n_fft_eff


def _scale_power_for_plot(power: np.ndarray, *, scale: str) -> tuple[np.ndarray, str]:
    eps = np.finfo(np.float32).tiny
    power = power.astype(np.float32, copy=False)

    if scale == "db":
        return librosa.power_to_db(power, ref=np.max, amin=eps).astype(np.float32), "dB"
    if scale == "log10":
        return np.log10(power + eps).astype(np.float32), "log10(power)"
    if scale == "linear":
        return power.astype(np.float32, copy=False), "power"
    raise ValueError(f"Unknown scale: {scale!r}")


def compute_stft_and_mel(
    x: np.ndarray,
    samplerate: int,
    *,
    win_length: int,
    hop_length: int,
    n_fft: int,
    pad_mode: str,
    mel_n_mels: int,
    mel_fmin: float,
    mel_fmax: float,
    scale: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    if x.size == 0:
        stft_power = np.zeros((n_fft // 2 + 1, 1), dtype=np.float32)
    else:
        d = librosa.stft(
            y=x.astype(np.float32, copy=False),
            n_fft=int(n_fft),
            hop_length=int(hop_length),
            win_length=int(win_length),
            window="hann",
            center=True,
            pad_mode=pad_mode,
        )
        stft_power = (np.abs(d) ** 2).astype(np.float32)

    stft_vis, scale_label = _scale_power_for_plot(stft_power, scale=scale)

    mel_power = librosa.feature.melspectrogram(
        S=stft_power,
        sr=int(samplerate),
        n_fft=int(n_fft),
        n_mels=int(mel_n_mels),
        fmin=float(mel_fmin),
        fmax=float(mel_fmax),
        power=2.0,
    ).astype(np.float32)
    mel_vis, _ = _scale_power_for_plot(mel_power, scale=scale)
    return stft_power, stft_vis, mel_power, mel_vis, scale_label


def compute_windowed_acf_map(
    x: np.ndarray,
    samplerate: int,
    *,
    win_length: int,
    hop_length: int,
    pad_mode: str,
    max_lag_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    if x.size == 0:
        return np.array([0.0], dtype=np.float32), np.zeros((1, 1), dtype=np.float32)

    pad = win_length // 2
    x32 = x.astype(np.float32, copy=False)
    if pad > 0:
        x_pad = np.pad(x32, (pad, pad), mode=pad_mode)
    else:
        x_pad = x32

    frames = librosa.util.frame(x_pad, frame_length=int(win_length), hop_length=int(hop_length))
    window = get_window("hann", int(win_length), fftbins=True).astype(np.float32)
    frames = frames * window[:, None]

    frames0 = frames.astype(np.float64) - frames.mean(axis=0, keepdims=True)
    nfft = _next_pow2(2 * int(win_length) - 1)
    s = np.fft.rfft(frames0, n=int(nfft), axis=0)
    r = np.fft.irfft(s * np.conj(s), n=int(nfft), axis=0)

    max_lag = int(round(max_lag_s * samplerate))
    max_lag = max(0, min(max_lag, int(win_length) - 1))
    r = r[: max_lag + 1, :]

    denom = (int(win_length) - np.arange(max_lag + 1)).astype(np.float64)[:, None]
    r_unbiased = r / np.maximum(denom, 1.0)
    r0 = r_unbiased[0:1, :]
    acf = np.zeros_like(r_unbiased, dtype=np.float64)
    np.divide(r_unbiased, r0, out=acf, where=(r0 != 0))

    lags_s = (np.arange(max_lag + 1, dtype=np.float64) / float(samplerate)).astype(np.float32)
    return lags_s, acf.astype(np.float32)


def render_plot_png(
    *,
    title: str,
    samplerate: int,
    hop_length: int,
    plot_t0_s: float,
    plot_t1_s: float,
    stft_vis: np.ndarray,
    mel_vis: np.ndarray,
    mel_fmin: float,
    mel_fmax: float,
    scale_label: str,
    acf_lags_s: np.ndarray,
    acf_map: np.ndarray,
) -> tuple[bytes, PlotMeta]:
    fig, (ax_mel, ax_psd, ax_acf) = plt.subplots(3, 1, figsize=(11.5, 9), dpi=140)

    mel_img = librosa.display.specshow(
        mel_vis,
        x_axis="time",
        y_axis="mel",
        sr=int(samplerate),
        hop_length=int(hop_length),
        fmin=float(mel_fmin),
        fmax=float(mel_fmax),
        ax=ax_mel,
        cmap="magma",
    )
    ax_mel.set_title("Mel spectrogram")
    fig.colorbar(mel_img, ax=ax_mel, label=scale_label)

    psd_img = librosa.display.specshow(
        stft_vis,
        x_axis="time",
        y_axis="linear",
        sr=int(samplerate),
        hop_length=int(hop_length),
        ax=ax_psd,
        cmap="magma",
    )
    ax_psd.set_title("STFT power (PSD) spectrogram")
    fig.colorbar(psd_img, ax=ax_psd, label=scale_label)

    n_frames = int(acf_map.shape[1])
    x_end = float(n_frames * hop_length / samplerate) if samplerate else 0.0
    y_end = float(acf_lags_s[-1] * 1000.0) if acf_lags_s.size else 0.0
    acf_img = ax_acf.imshow(
        acf_map,
        aspect="auto",
        origin="lower",
        extent=(0.0, x_end, 0.0, y_end),
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
    )
    ax_acf.set_title("Windowed ACF (per STFT frame)")
    ax_acf.set_xlabel("Time (s)")
    ax_acf.set_ylabel("Lag (ms)")
    fig.colorbar(acf_img, ax=ax_acf, label="ACF")

    for ax in (ax_mel, ax_psd, ax_acf):
        ax.set_xlim(float(plot_t0_s), float(plot_t1_s))

    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    fig.canvas.draw()
    t0, t1 = ax_mel.get_xlim()
    mel_pos = ax_mel.get_position()
    psd_pos = ax_psd.get_position()
    acf_pos = ax_acf.get_position()
    plot_meta = PlotMeta(
        t_start_s=float(t0),
        t_end_s=float(t1),
        mel_bbox=(float(mel_pos.x0), float(mel_pos.y0), float(mel_pos.x1), float(mel_pos.y1)),
        psd_bbox=(float(psd_pos.x0), float(psd_pos.y0), float(psd_pos.x1), float(psd_pos.y1)),
        acf_bbox=(float(acf_pos.x0), float(acf_pos.y0), float(acf_pos.x1), float(acf_pos.y1)),
    )

    buf = BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue(), plot_meta


def safe_anchor_id(path: Path) -> str:
    # Keep stable, URL-friendly anchors.
    stem = path.name
    out = []
    for ch in stem:
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("-")
    return "f-" + "".join(out).strip("-")


def build_html(*, items: list[WavSummary], argv: list[str]) -> str:
    generated_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    toc = "\n".join(
        f'<li><a href="#{safe_anchor_id(it.path)}">{html.escape(it.path.name)}</a></li>' for it in items
    )

    sections = []
    for it in items:
        img_src = f"data:image/png;base64,{it.plot_png_base64}"
        audio_src = html.escape(it.path.as_posix())
        mel_bbox = ",".join(f"{v:.6f}" for v in it.plot_meta.mel_bbox)
        psd_bbox = ",".join(f"{v:.6f}" for v in it.plot_meta.psd_bbox)
        acf_bbox = ",".join(f"{v:.6f}" for v in it.plot_meta.acf_bbox)
        section = f"""
<section id="{safe_anchor_id(it.path)}" class="card">
  <h2>{html.escape(it.path.name)}</h2>
  <div class="player">
    <audio controls preload="metadata" src="{audio_src}"></audio>
    <a class="dl" href="{audio_src}" download>Download WAV</a>
  </div>
  <div class="meta">
    <div><span class="k">Audio sample rate</span> {it.audio_samplerate} Hz</div>
    <div><span class="k">Channels</span> {it.channels}</div>
    <div><span class="k">Audio frames analyzed</span> {it.audio_frames_analyzed}</div>
    <div><span class="k">Audio duration analyzed</span> {it.audio_duration_s_analyzed:.3f} s</div>
    <div><span class="k">STFT</span> win={it.stft_win_ms:g}ms hop={it.stft_hop_ms:g}ms n_fft={it.stft_n_fft}</div>
    <div><span class="k">STFT frames</span> {it.stft_n_frames}</div>
    <div><span class="k">Mel</span> n_mels={it.mel_n_mels} fmin={it.mel_fmin:g}Hz fmax={it.mel_fmax:g}Hz</div>
    <div><span class="k">Scale</span> {html.escape(it.mel_scale)}</div>
    <div><span class="k">ACF</span> max_lag={it.acf_max_lag_ms:g}ms lags={it.acf_n_lags}</div>
    <div><span class="k">Format</span> {html.escape(it.format)} / {html.escape(it.subtype)}</div>
    <div><span class="k">Peak</span> {it.peak:.6f}</div>
    <div><span class="k">RMS</span> {it.rms:.6f}</div>
    <div><span class="k">Mean</span> {it.mean:.6f}</div>
  </div>
  <div class="plot-wrap"
       data-t0="{it.plot_meta.t_start_s:.9f}"
       data-t1="{it.plot_meta.t_end_s:.9f}"
       data-mel-bbox="{mel_bbox}"
       data-psd-bbox="{psd_bbox}"
       data-acf-bbox="{acf_bbox}">
    <img class="plot" src="{img_src}" alt="Mel, PSD, and ACF plot for {html.escape(it.path.name)}" />
    <canvas class="overlay" aria-hidden="true"></canvas>
    <div class="cursor-label" aria-hidden="true"></div>
  </div>
</section>
"""
        sections.append(section)

    sections_html = "\n".join(sections)

    argv_html = html.escape(" ".join(argv))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PSD + ACF Report</title>
  <style>
    :root {{
      --bg: #0b0d12;
      --card: #111827;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --border: rgba(255,255,255,0.08);
      --link: #93c5fd;
    }}
    html, body {{ background: var(--bg); color: var(--text); font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, 'Apple Color Emoji', 'Segoe UI Emoji'; margin: 0; }}
    .wrap {{ max-width: 1100px; margin: 0 auto; padding: 28px 18px 60px; }}
    h1 {{ margin: 0 0 8px; font-size: 28px; letter-spacing: 0.2px; }}
    p {{ margin: 6px 0; color: var(--muted); }}
    a {{ color: var(--link); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    ul.toc {{ margin: 14px 0 26px; padding: 0 0 0 18px; color: var(--muted); }}
    ul.toc li {{ margin: 4px 0; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 16px 18px; margin: 14px 0; }}
    .card h2 {{ margin: 0 0 10px; font-size: 18px; }}
    .player {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin: 8px 0 12px; }}
    .player audio {{ width: min(520px, 100%); }}
    .player .dl {{ color: var(--link); font-size: 13px; }}
    .meta {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px 14px; margin-bottom: 12px; }}
    .meta .k {{ color: var(--muted); margin-right: 8px; }}
    .plot-wrap {{ position: relative; }}
    img.plot {{ width: 100%; height: auto; border-radius: 10px; border: 1px solid var(--border); background: #0b1220; }}
    canvas.overlay {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
    .cursor-label {{ position: absolute; left: 12px; top: 12px; padding: 4px 8px; border-radius: 10px; border: 1px solid var(--border); background: rgba(0,0,0,0.55); color: var(--text); font-size: 12px; display: none; pointer-events: none; }}
    .footer {{ margin-top: 26px; color: var(--muted); font-size: 12px; }}
    @media (max-width: 840px) {{
      .meta {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 520px) {{
      .meta {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>PSD + ACF Report</h1>
    <p>Generated: {generated_at}</p>
    <p>Command: <code>{argv_html}</code></p>
    <h3>Files</h3>
    <ul class="toc">
      {toc}
    </ul>
    {sections_html}
    <div class="footer">Notes: PSD is STFT window power; Mel spectrogram is mel-filtered power; ACF computed per STFT window on time-domain signal, normalized (lag 0 = 1).</div>
  </div>
  <script>
  (() => {{
    const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
    const parseBBox = (s) => {{
      const parts = (s || '').split(',').map((x) => parseFloat(x));
      if (parts.length !== 4 || parts.some((x) => !Number.isFinite(x))) return null;
      return {{ x0: parts[0], y0: parts[1], x1: parts[2], y1: parts[3] }};
    }};

    function initSection(section) {{
      const wrap = section.querySelector('.plot-wrap');
      const img = wrap?.querySelector('img.plot');
      const canvas = wrap?.querySelector('canvas.overlay');
      const label = wrap?.querySelector('.cursor-label');
      const audio = section.querySelector('audio');
      if (!wrap || !img || !canvas || !label || !audio) return;

      const meta = {{
        t0: parseFloat(wrap.dataset.t0 || '0'),
        t1: parseFloat(wrap.dataset.t1 || '0'),
        mel: parseBBox(wrap.dataset.melBbox),
        psd: parseBBox(wrap.dataset.psdBbox),
        acf: parseBBox(wrap.dataset.acfBbox),
      }};
      if (!Number.isFinite(meta.t0) || !Number.isFinite(meta.t1) || meta.t1 <= meta.t0) return;
      if (!meta.mel || !meta.psd || !meta.acf) return;

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      let hoverRatio = null;
      let playRatio = null;
      let playing = false;

      function resizeCanvas() {{
        const rect = img.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.max(1, Math.round(rect.width * dpr));
        canvas.height = Math.max(1, Math.round(rect.height * dpr));
        canvas.style.width = `${{rect.width}}px`;
        canvas.style.height = `${{rect.height}}px`;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }}

      function clearCursor() {{
        const rect = img.getBoundingClientRect();
        ctx.clearRect(0, 0, rect.width, rect.height);
        label.style.display = 'none';
      }}

      function drawCursor(ratio) {{
        const rect = img.getBoundingClientRect();
        ctx.clearRect(0, 0, rect.width, rect.height);

        const time = meta.t0 + ratio * (meta.t1 - meta.t0);
        label.textContent = `t = ${{time.toFixed(3)}} s`;
        label.style.display = 'block';

        ctx.lineWidth = 1.5;
        ctx.strokeStyle = 'rgba(255,255,255,0.85)';

        const bboxes = [meta.mel, meta.psd, meta.acf];
        ctx.beginPath();
        for (const bb of bboxes) {{
          const x = (bb.x0 + ratio * (bb.x1 - bb.x0)) * rect.width;
          const yTop = (1 - bb.y1) * rect.height;
          const yBot = (1 - bb.y0) * rect.height;
          ctx.moveTo(x, yTop);
          ctx.lineTo(x, yBot);
        }}
        ctx.stroke();
      }}

      function bboxAt(u, v) {{
        const bboxes = [meta.mel, meta.psd, meta.acf];
        for (const bb of bboxes) {{
          if (u >= bb.x0 && u <= bb.x1 && v >= bb.y0 && v <= bb.y1) return bb;
        }}
        return null;
      }}

      function ratioFromEvent(evt) {{
        const rect = img.getBoundingClientRect();
        const x = evt.clientX - rect.left;
        const y = evt.clientY - rect.top;
        if (x < 0 || y < 0 || x > rect.width || y > rect.height) return null;

        const u = x / rect.width;
        const v = 1 - (y / rect.height);
        const bb = bboxAt(u, v);
        if (!bb) return null;
        const denom = (bb.x1 - bb.x0);
        if (denom <= 0) return null;
        return clamp((u - bb.x0) / denom, 0, 1);
      }}

      function updateFromAudio() {{
        if (!Number.isFinite(audio.currentTime)) return;
        const ratio = clamp((audio.currentTime - meta.t0) / (meta.t1 - meta.t0), 0, 1);
        playRatio = ratio;
        if (hoverRatio === null) drawCursor(ratio);
      }}

      function redraw() {{
        if (hoverRatio !== null) {{
          drawCursor(hoverRatio);
        }} else if (playRatio !== null) {{
          drawCursor(playRatio);
        }} else {{
          clearCursor();
        }}
      }}

      wrap.addEventListener('mousemove', (evt) => {{
        const ratio = ratioFromEvent(evt);
        if (ratio === null) return;
        hoverRatio = ratio;
        drawCursor(ratio);
      }});
      wrap.addEventListener('mouseleave', () => {{
        hoverRatio = null;
        if (playing && playRatio !== null) {{
          drawCursor(playRatio);
        }} else if (playRatio !== null) {{
          drawCursor(playRatio);
        }} else {{
          clearCursor();
        }}
      }});
      wrap.addEventListener('click', (evt) => {{
        const ratio = ratioFromEvent(evt);
        if (ratio === null) return;
        const time = meta.t0 + ratio * (meta.t1 - meta.t0);
        audio.currentTime = clamp(time, 0, Number.isFinite(audio.duration) ? audio.duration : time);
        playRatio = clamp((audio.currentTime - meta.t0) / (meta.t1 - meta.t0), 0, 1);
        redraw();
        audio.play().catch(() => {{}});
      }});

      audio.addEventListener('play', () => {{ playing = true; }});
      audio.addEventListener('pause', () => {{ playing = false; }});
      audio.addEventListener('timeupdate', updateFromAudio);
      audio.addEventListener('seeked', updateFromAudio);

      img.addEventListener('load', () => {{
        resizeCanvas();
        redraw();
      }});
      window.addEventListener('resize', () => {{
        resizeCanvas();
        redraw();
      }});

      // Initial sizing (in case the image is already cached).
      resizeCanvas();
    }}

    window.addEventListener('DOMContentLoaded', () => {{
      document.querySelectorAll('section.card').forEach(initSection);
    }});
  }})();
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a PSD+ACF HTML report for WAV files.")
    parser.add_argument(
        "--input",
        default="examples/*.wav",
        help='Input glob (default: "examples/*.wav")',
    )
    parser.add_argument(
        "--output",
        default="psd_acf_report.html",
        help='Output HTML path (default: "psd_acf_report.html")',
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Only analyze the first N seconds of audio (default: analyze full file).",
    )
    parser.add_argument(
        "--stft-win-ms",
        type=float,
        default=25.0,
        help="STFT window length in milliseconds (default: 25).",
    )
    parser.add_argument(
        "--stft-hop-ms",
        type=float,
        default=10.0,
        help="STFT hop length in milliseconds (default: 10).",
    )
    parser.add_argument(
        "--stft-n-fft",
        type=int,
        default=None,
        help="STFT n_fft (default: next_pow2(win_length)).",
    )
    parser.add_argument(
        "--pad-mode",
        choices=["reflect", "constant"],
        default="reflect",
        help="Padding mode for centered STFT/framing (default: reflect).",
    )
    parser.add_argument(
        "--mel-n-mels",
        type=int,
        default=80,
        help="Number of mel bands (default: 80).",
    )
    parser.add_argument(
        "--mel-fmin",
        type=float,
        default=0.0,
        help="Mel filterbank fmin in Hz (default: 0).",
    )
    parser.add_argument(
        "--mel-fmax",
        type=float,
        default=None,
        help="Mel filterbank fmax in Hz (default: sr/2).",
    )
    parser.add_argument(
        "--mel-scale",
        choices=["db", "log10", "linear"],
        default="db",
        help="Scale for spectrogram values (default: db).",
    )
    parser.add_argument(
        "--acf-max-lag-seconds",
        type=float,
        default=None,
        help="Maximum ACF lag to plot in seconds (default: full STFT window).",
    )
    parser.add_argument(
        "--acf-max-lag-ms",
        type=float,
        default=None,
        help="Maximum ACF lag to plot in milliseconds (default: full STFT window).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    paths = sorted(Path().glob(args.input))
    if not paths:
        raise SystemExit(f"No files matched: {args.input!r}")

    items: list[WavSummary] = []
    for path in paths:
        x, info = load_audio_mono(path, max_seconds=args.max_seconds)
        audio_samplerate = int(info.samplerate)

        win_length, hop_length, n_fft = _stft_lengths(
            audio_samplerate, win_ms=args.stft_win_ms, hop_ms=args.stft_hop_ms, n_fft=args.stft_n_fft
        )

        mel_fmin = max(0.0, float(args.mel_fmin))
        mel_fmax = float(audio_samplerate / 2.0) if args.mel_fmax is None else float(args.mel_fmax)
        mel_fmax = min(mel_fmax, float(audio_samplerate / 2.0))
        mel_fmax = max(mel_fmax, mel_fmin)

        _stft_power, stft_vis, _mel_power, mel_vis, scale_label = compute_stft_and_mel(
            x,
            audio_samplerate,
            win_length=win_length,
            hop_length=hop_length,
            n_fft=n_fft,
            pad_mode=args.pad_mode,
            mel_n_mels=args.mel_n_mels,
            mel_fmin=mel_fmin,
            mel_fmax=mel_fmax,
            scale=args.mel_scale,
        )

        if args.acf_max_lag_ms is not None and args.acf_max_lag_seconds is not None:
            raise SystemExit("Use only one of --acf-max-lag-ms or --acf-max-lag-seconds.")
        if args.acf_max_lag_ms is not None:
            acf_max_lag_s = float(args.acf_max_lag_ms) / 1000.0
        elif args.acf_max_lag_seconds is not None:
            acf_max_lag_s = float(args.acf_max_lag_seconds)
        else:
            acf_max_lag_s = float(win_length / audio_samplerate) if audio_samplerate else 0.0

        acf_max_lag_s = max(0.0, acf_max_lag_s)
        max_possible_lag_s = float((win_length - 1) / audio_samplerate) if audio_samplerate else 0.0
        acf_max_lag_s = min(acf_max_lag_s, max_possible_lag_s)
        acf_lags_s, acf_map = compute_windowed_acf_map(
            x,
            audio_samplerate,
            win_length=win_length,
            hop_length=hop_length,
            pad_mode=args.pad_mode,
            max_lag_s=acf_max_lag_s,
        )

        n_frames = min(int(stft_vis.shape[1]), int(mel_vis.shape[1]), int(acf_map.shape[1]))
        stft_vis = stft_vis[:, :n_frames]
        mel_vis = mel_vis[:, :n_frames]
        acf_map = acf_map[:, :n_frames]

        if x.size:
            peak = float(np.max(np.abs(x)))
            rms = float(np.sqrt(np.mean(x**2)))
            mean = float(np.mean(x))
        else:
            peak = 0.0
            rms = 0.0
            mean = 0.0

        audio_dur_s = float(x.size / audio_samplerate) if audio_samplerate else 0.0
        plot_t1_s = float(n_frames * hop_length / audio_samplerate) if audio_samplerate else 0.0
        title = (
            f"{path.name}   sr={audio_samplerate} Hz   "
            f"win={args.stft_win_ms:g}ms hop={args.stft_hop_ms:g}ms n_fft={n_fft}   "
            f"mel={args.mel_n_mels} fmin={mel_fmin:g}Hz fmax={mel_fmax:g}Hz   "
            f"analyzed={audio_dur_s:.3f}s"
        )

        png_bytes, plot_meta = render_plot_png(
            title=title,
            samplerate=audio_samplerate,
            hop_length=hop_length,
            plot_t0_s=0.0,
            plot_t1_s=plot_t1_s,
            stft_vis=stft_vis,
            mel_vis=mel_vis,
            mel_fmin=mel_fmin,
            mel_fmax=mel_fmax,
            scale_label=scale_label,
            acf_lags_s=acf_lags_s,
            acf_map=acf_map,
        )

        items.append(
            WavSummary(
                path=path,
                audio_samplerate=audio_samplerate,
                channels=int(info.channels),
                audio_frames_analyzed=int(x.size),
                audio_duration_s_analyzed=audio_dur_s,
                format=str(info.format),
                subtype=str(info.subtype),
                peak=peak,
                rms=rms,
                mean=mean,
                stft_win_ms=float(args.stft_win_ms),
                stft_hop_ms=float(args.stft_hop_ms),
                stft_n_fft=int(n_fft),
                stft_win_length=int(win_length),
                stft_hop_length=int(hop_length),
                stft_n_frames=int(n_frames),
                mel_n_mels=int(args.mel_n_mels),
                mel_fmin=float(mel_fmin),
                mel_fmax=float(mel_fmax),
                mel_scale=str(args.mel_scale),
                acf_max_lag_ms=float(acf_max_lag_s * 1000.0),
                acf_n_lags=int(acf_map.shape[0]),
                plot_meta=plot_meta,
                plot_png_base64=base64.b64encode(png_bytes).decode("ascii"),
            )
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_html(items=items, argv=sys.argv), encoding="utf-8")
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
