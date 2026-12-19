"""Stage 1 repeatable 1080p 30Hz lossless synthetic stream benchmark on CaptureSession + GPU OCR.

Feeds deterministic, lossless in-memory 1920x1080 BGR frames (scroll, typing,
window move, tab switch) through the normal CaptureSession + SafeFrameManager +
OcrWorker path without touching UI windows, real screens, or external services.
"""

from __future__ import annotations

from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import fmean, median, quantiles
import sys
import tempfile
from threading import Event, Lock
from time import perf_counter, sleep
from typing import Sequence
from unittest.mock import patch

import cv2
import numpy as np
import psutil
from PIL import Image as PilImage, ImageDraw, ImageFont

import capture_session
from capture_session import CaptureRequest, CaptureSession, SessionView, SourceChoice
from config import OcrConfig, OcrDevice
from mask_eval import evaluate_safe_output
from masking import MaskPolicy
from ocr import Image
from regional import RegionalConfig, region_view
import safe_frame
from safe_frame import FrameState, SafeFrameManager, SafeMetrics, SafeOutput
from sensitive_rules import Category, Status, find_matches

WIDTH = 1920
HEIGHT = 1080
SIZE = (WIDTH, HEIGHT)
DEFAULT_HZ = 30.0
DEFAULT_SECONDS = 4.0
ALL_SCENARIOS = ("scroll", "typing", "window_move", "tab_switch")
FONTS_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

# Palette deliberately avoids pure (0, 0, 0) so black pixels only come from masking.
LIGHT_BG = (232, 237, 244)
LIGHT_SURFACE = (250, 251, 253)
LIGHT_INK = (24, 28, 36)
LIGHT_MUTED = (92, 102, 118)
DARK_BG = (24, 32, 44)
DARK_SURFACE = (36, 46, 62)
DARK_INK = (242, 245, 250)
DARK_MUTED = (162, 174, 192)
HEADER_BG = (48, 66, 92)
HEADER_INK = (248, 250, 252)
ACCENT_BG = (66, 98, 146)
BORDER_LIGHT = (196, 206, 220)
BORDER_DARK = (74, 88, 110)


@dataclass(frozen=True)
class SampleSpec:
    sample_id: str
    category: Category
    label: str
    value: str
    status: Status


@dataclass(frozen=True)
class LabeledGold:
    sample_id: str
    category: Category
    text: str
    status: Status
    boxes: tuple[tuple[int, int, int, int], ...]


@dataclass(frozen=True)
class SyntheticFrame:
    index: int
    distinct_id: int
    image: Image
    gold: tuple[LabeledGold, ...]
    ordinary_mask: np.ndarray


@dataclass(frozen=True)
class ScenarioStream:
    name: str
    description: str
    size: tuple[int, int]
    target_hz: float
    initial: SyntheticFrame
    frames: tuple[SyntheticFrame, ...]
    sample_catalog: tuple[dict, ...]


@dataclass(frozen=True)
class CaptureEvent:
    seq: int
    frame_index: int
    distinct_id: int
    emitted_at: float
    grab_started: float
    grab_done: float


@dataclass(frozen=True)
class ApprovedEvent:
    frame_id: int
    captured_at: float
    approved_at: float
    view_published_at: float
    metrics: SafeMetrics | None
    masks: tuple
    image: Image


@dataclass(frozen=True)
class InterimEvent:
    base_frame_id: int | None
    captured_at: float
    interim_published_at: float
    view_published_at: float
    image: Image


@dataclass(frozen=True)
class VisibleEvent:
    kind: str
    frame_id: int | None
    captured_at: float | None
    output_published_at: float | None
    view_published_at: float
    image: Image


def load_font(face: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = FONTS_DIR / face
    if path.is_file():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _clip_box(box: tuple[int, int, int, int], size: tuple[int, int] = SIZE) -> tuple[int, int, int, int] | None:
    x0, y0, x1, y1 = box
    width, height = size
    left, top = max(0, int(x0)), max(0, int(y0))
    right, bottom = min(width, int(x1)), min(height, int(y1))
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def _draw_text_ordinary(
    draw: ImageDraw.ImageDraw,
    normal_draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    draw.text(pos, text, font=font, fill=fill)
    normal_draw.text(pos, text, font=font, fill=1)


def _draw_field(
    draw: ImageDraw.ImageDraw,
    normal_draw: ImageDraw.ImageDraw,
    spec: SampleSpec,
    x: int,
    y: int,
    font: ImageFont.ImageFont,
    ink: tuple[int, int, int],
    size: tuple[int, int] = SIZE,
    *,
    value_offset: int | None = None,
) -> LabeledGold | None:
    _draw_text_ordinary(draw, normal_draw, (x, y), spec.label, font, ink)
    left = x + (value_offset if value_offset is not None else round(draw.textlength(spec.label, font=font)) + 6)
    draw.text((left, y), spec.value, font=font, fill=ink)
    box = _clip_box(draw.textbbox((left, y), spec.value, font=font), size)
    if box is None:
        return None
    return LabeledGold(spec.sample_id, spec.category, spec.value, spec.status, (box,))


def _to_bgr_readonly(rgb_image: PilImage.Image) -> Image:
    bgr = cv2.cvtColor(np.asarray(rgb_image), cv2.COLOR_RGB2BGR)
    bgr.setflags(write=False)
    return bgr


def _to_bool_mask(normal_image: PilImage.Image) -> np.ndarray:
    mask = np.asarray(normal_image, dtype=bool)
    mask.setflags(write=False)
    return mask


def _catalog_entry(spec: SampleSpec, frame_indices: Sequence[int]) -> dict:
    return {
        "sample_id": spec.sample_id,
        "category": str(spec.category),
        "status": str(spec.status),
        "synthetic_label_prefix": spec.label.strip(),
        "visible_frames": len(frame_indices),
        "first_frame": min(frame_indices) if frame_indices else None,
        "last_frame": max(frame_indices) if frame_indices else None,
    }


def build_scroll_scenario(frame_count: int = 120, target_hz: float = DEFAULT_HZ, step_y: int = 18) -> ScenarioStream:
    """1080p fixed chrome + continuous vertical scrolling document with synthetic PII."""
    header_h = 84
    sidebar_w = 270
    viewport_h = HEIGHT - header_h
    doc_w = WIDTH - sidebar_w
    doc_h = viewport_h + (frame_count + 2) * step_y + 160

    # Render static chrome (top bar + left sidebar) once.
    chrome_rgb = PilImage.new("RGB", SIZE, LIGHT_BG)
    chrome_norm = PilImage.new("1", SIZE, 0)
    cd = ImageDraw.Draw(chrome_rgb)
    cnd = ImageDraw.Draw(chrome_norm)
    font_title = load_font("segoeui.ttf", 24)
    font_ui = load_font("segoeui.ttf", 19)
    cd.rectangle((0, 0, WIDTH - 1, header_h - 1), fill=HEADER_BG)
    _draw_text_ordinary(cd, cnd, (28, 24), "SensitiveScreenGuard Sentetik Belge Akisi  |  1080p 30Hz Kaydirma", font_title, HEADER_INK)
    cd.rectangle((0, header_h, sidebar_w - 1, HEIGHT - 1), fill=(240, 243, 248))
    cd.line((sidebar_w - 1, header_h, sidebar_w - 1, HEIGHT - 1), fill=BORDER_LIGHT, width=2)
    for idx, label in enumerate(("Genel Ozet", "Kayitlar", "Denetim", "Raporlar", "Ayarlar", "Yardim")):
        _draw_text_ordinary(cd, cnd, (32, header_h + 36 + idx * 54), label, font_ui, LIGHT_MUTED)
    chrome_bgr = cv2.cvtColor(np.asarray(chrome_rgb), cv2.COLOR_RGB2BGR)
    chrome_mask = np.asarray(chrome_norm, dtype=bool)

    # Render tall lossless document canvas once.
    doc_rgb = PilImage.new("RGB", (doc_w, doc_h), LIGHT_SURFACE)
    doc_norm = PilImage.new("1", (doc_w, doc_h), 0)
    dd = ImageDraw.Draw(doc_rgb)
    dnd = ImageDraw.Draw(doc_norm)
    font_body = load_font("segoeui.ttf", 24)
    font_mono = load_font("consola.ttf", 23)

    specs = (
        SampleSpec("scroll-iban-01", Category.IBAN, "IBAN: ", "TR12 0000 00A1 2B34 56CD E789 01", Status.VERIFIED),
        SampleSpec("scroll-email-01", Category.EMAIL, "E-posta: ", "demo+scroll1@example.invalid", Status.CANDIDATE),
        SampleSpec("scroll-tckn-01", Category.TCKN, "TCKN: ", "123 456 789 50", Status.VERIFIED),
        SampleSpec("scroll-card-01", Category.CARD, "Card: ", "4242 4242 4242 4242", Status.VERIFIED),
        SampleSpec("scroll-phone-01", Category.PHONE, "Telefon: ", "0500 000 00 31", Status.CANDIDATE),
        SampleSpec("scroll-pass-01", Category.PASSWORD, "Parola: ", "SyntheticPass-S19!", Status.SUSPECTED),
        SampleSpec("scroll-api-01", Category.API_KEY, "API_KEY: ", "Synthetic-Local-Stage1-Key-A1", Status.SUSPECTED),
        SampleSpec("scroll-iban-02", Category.IBAN, "IBAN: ", "TR12 0000 00A1 2B34 56CD E789 01", Status.VERIFIED),
        SampleSpec("scroll-email-02", Category.EMAIL, "E-posta: ", "ops+scroll2@example.invalid", Status.CANDIDATE),
        SampleSpec("scroll-card-02", Category.CARD, "Card: ", "4242 4242 4242 4242", Status.VERIFIED),
        SampleSpec("scroll-api-02", Category.API_KEY, "API_KEY: ", "Synthetic-Local-Stage1-Key-B2", Status.SUSPECTED),
    )

    doc_golds: list[tuple[SampleSpec, LabeledGold]] = []
    row_pitch = 72
    spec_cursor = 0
    for row_idx, y in enumerate(range(40, doc_h - 60, row_pitch)):
        if row_idx % 4 == 1 and spec_cursor < len(specs):
            spec = specs[spec_cursor]
            spec_cursor += 1
            dd.rectangle((42, y - 10, doc_w - 60, y + 44), fill=(244, 247, 252), outline=BORDER_LIGHT)
            font = font_mono if spec.category in (Category.IBAN, Category.CARD, Category.API_KEY) else font_body
            gold = _draw_field(dd, dnd, spec, 64, y, font, LIGHT_INK, size=(doc_w, doc_h))
            if gold is not None:
                doc_golds.append((spec, gold))
        else:
            line = (
                f"Satir {row_idx:03d}  |  Sentetik sistem kaydi #{1000 + row_idx * 17}  "
                f"|  Bolum {(row_idx % 7) + 1}  |  Durum: Aktif kontrol"
            )
            _draw_text_ordinary(dd, dnd, (64, y), line, font_body, LIGHT_INK)

    doc_bgr = cv2.cvtColor(np.asarray(doc_rgb), cv2.COLOR_RGB2BGR)
    doc_mask = np.asarray(doc_norm, dtype=bool)

    visibility: dict[str, list[int]] = defaultdict(list)
    built: list[SyntheticFrame] = []
    for idx in range(frame_count + 1):
        scroll_y = idx * step_y
        frame_bgr = chrome_bgr.copy()
        frame_bgr[header_h:, sidebar_w:] = doc_bgr[scroll_y : scroll_y + viewport_h, :]
        frame_bgr.setflags(write=False)

        frame_mask = chrome_mask.copy()
        frame_mask[header_h:, sidebar_w:] = doc_mask[scroll_y : scroll_y + viewport_h, :]
        frame_mask.setflags(write=False)

        visible_gold: list[LabeledGold] = []
        for spec, gold in doc_golds:
            shifted_boxes = []
            fully_visible = True
            for gx, gy, gw, gh in gold.boxes:
                vy = header_h + gy - scroll_y
                vx = sidebar_w + gx
                if vy < header_h + 4 or vy + gh > HEIGHT - 4:
                    fully_visible = False
                    break
                shifted_boxes.append((vx, vy, gw, gh))
            if fully_visible and shifted_boxes:
                visible_gold.append(replace(gold, boxes=tuple(shifted_boxes)))
                if idx >= 1:
                    visibility[spec.sample_id].append(idx)

        built.append(SyntheticFrame(idx, idx, frame_bgr, tuple(visible_gold), frame_mask))

    catalog = tuple(_catalog_entry(spec, visibility[spec.sample_id]) for spec in specs[:spec_cursor])
    return ScenarioStream(
        name="scroll",
        description=f"1080p sabit ust/yan cubuk + surekli dikey kaydirma ({step_y} px/kare, 30Hz kayipsiz)",
        size=SIZE,
        target_hz=target_hz,
        initial=built[0],
        frames=tuple(built[1:]),
        sample_catalog=catalog,
    )


def build_typing_scenario(frame_count: int = 120, target_hz: float = DEFAULT_HZ) -> ScenarioStream:
    """1080p form with static sensitive fields + progressive 15Hz character typing + caret."""
    font_title = load_font("segoeui.ttf", 24)
    font_body = load_font("segoeui.ttf", 24)
    font_mono = load_font("consola.ttf", 24)

    static_specs = (
        SampleSpec("typing-iban-static", Category.IBAN, "IBAN: ", "TR12 0000 00A1 2B34 56CD E789 01", Status.VERIFIED),
        SampleSpec("typing-email-static", Category.EMAIL, "E-posta: ", "demo+typing@example.invalid", Status.CANDIDATE),
    )
    typed_secret_spec = SampleSpec(
        "typing-pass-live", Category.PASSWORD, "Parola: ", "SyntheticPass-T42!", Status.SUSPECTED
    )

    line1_full = "Not: Sentetik 1080p yazma akisi bolgesel OCR ile izleniyor."
    line2_prefix = typed_secret_spec.label
    line2_value_full = typed_secret_spec.value
    line3_full = "Durum: Klavye girdisi sabit form alanlarini etkilemiyor."

    # Build base static canvas once.
    base_rgb = PilImage.new("RGB", SIZE, LIGHT_BG)
    base_norm = PilImage.new("1", SIZE, 0)
    bd = ImageDraw.Draw(base_rgb)
    bnd = ImageDraw.Draw(base_norm)
    bd.rectangle((0, 0, WIDTH - 1, 82), fill=HEADER_BG)
    _draw_text_ordinary(bd, bnd, (32, 24), "SensitiveScreenGuard Sentetik Form  |  1080p 30Hz Yazma", font_title, HEADER_INK)
    bd.rectangle((100, 120, 1820, 360), fill=LIGHT_SURFACE, outline=BORDER_LIGHT, width=2)
    _draw_text_ordinary(bd, bnd, (136, 144), "Sabit Hesap Bilgileri (Degismeyen Alanlar)", font_title, LIGHT_MUTED)
    static_gold: list[LabeledGold] = []
    for idx, spec in enumerate(static_specs):
        font = font_mono if spec.category == Category.IBAN else font_body
        gold = _draw_field(bd, bnd, spec, 136, 206 + idx * 64, font, LIGHT_INK)
        if gold is not None:
            static_gold.append(gold)

    bd.rectangle((100, 400, 1820, 960), fill=LIGHT_SURFACE, outline=BORDER_LIGHT, width=2)
    _draw_text_ordinary(bd, bnd, (136, 428), "Canli Metin ve Parola Girisi", font_title, LIGHT_MUTED)
    for row_y in (500, 610, 720):
        bd.rectangle((136, row_y - 12, 1760, row_y + 46), fill=(246, 248, 252), outline=BORDER_LIGHT, width=2)

    visibility: dict[str, list[int]] = defaultdict(list)
    built: list[SyntheticFrame] = []
    last_state_key = None
    distinct_id = -1
    cached_frame: tuple[Image, tuple[LabeledGold, ...], np.ndarray] | None = None

    total_steps = max(3, frame_count // 2)
    phase1_end = max(1, total_steps // 3)
    phase2_end = max(phase1_end + 1, (2 * total_steps) // 3)

    for idx in range(frame_count + 1):
        # Update every 2 frames (15 distinct updates/sec) for realistic fast typing.
        step = idx // 2
        if idx == 0:
            l1_chars, l2_chars, l3_chars, active_line = 0, 0, 0, 1
        elif step <= phase1_end:
            frac = step / phase1_end
            l1_chars = min(len(line1_full), max(1, round(frac * len(line1_full))))
            l2_chars, l3_chars, active_line = 0, 0, 1
        elif step <= phase2_end:
            l1_chars = len(line1_full)
            frac = (step - phase1_end) / max(1, phase2_end - phase1_end)
            l2_chars = min(len(line2_value_full), max(1, round(frac * len(line2_value_full))))
            l3_chars, active_line = 0, 2
        else:
            l1_chars = len(line1_full)
            l2_chars = len(line2_value_full)
            frac = (step - phase2_end) / max(1, total_steps - phase2_end)
            l3_chars = min(len(line3_full), max(1, round(frac * len(line3_full))))
            active_line = 3
        caret_on = (idx // 8) % 2 == 0
        state_key = (l1_chars, l2_chars, l3_chars, active_line, caret_on)

        if state_key != last_state_key or cached_frame is None:
            last_state_key = state_key
            distinct_id += 1
            rgb = base_rgb.copy()
            norm = base_norm.copy()
            d = ImageDraw.Draw(rgb)
            nd = ImageDraw.Draw(norm)
            golds = list(static_gold)

            t1 = line1_full[:l1_chars]
            t2_val = line2_value_full[:l2_chars]
            t3 = line3_full[:l3_chars]

            if t1:
                _draw_text_ordinary(d, nd, (156, 504), t1, font_body, LIGHT_INK)
            _draw_text_ordinary(d, nd, (156, 614), line2_prefix, font_mono, LIGHT_INK)
            val_x = 156 + round(d.textlength(line2_prefix, font=font_mono)) + 6
            if t2_val:
                d.text((val_x, 614), t2_val, font=font_mono, fill=LIGHT_INK)
                full_line2 = f"{line2_prefix}{t2_val}"
                matches = [
                    m for m in find_matches(full_line2, {len(full_line2)})
                    if m.category == Category.PASSWORD and m.status != Status.INVALID
                ]
                if matches:
                    box = _clip_box(d.textbbox((val_x, 614), t2_val, font=font_mono))
                    if box is not None:
                        golds.append(LabeledGold(typed_secret_spec.sample_id, Category.PASSWORD, t2_val, Status.SUSPECTED, (box,)))
                else:
                    nd.text((val_x, 614), t2_val, font=font_mono, fill=1)
            if t3:
                _draw_text_ordinary(d, nd, (156, 724), t3, font_body, LIGHT_INK)

            if caret_on:
                if active_line == 1:
                    cx, cy = 156 + round(d.textlength(t1, font=font_body)) + 4, 502
                elif active_line == 2:
                    cx, cy = val_x + round(d.textlength(t2_val, font=font_mono)) + 4, 612
                else:
                    cx, cy = 156 + round(d.textlength(t3, font=font_body)) + 4, 722
                d.rectangle((cx, cy, cx + 2, cy + 32), fill=ACCENT_BG)

            cached_frame = (_to_bgr_readonly(rgb), tuple(golds), _to_bool_mask(norm))

        image, golds, mask = cached_frame
        if idx >= 1:
            for item in golds:
                visibility[item.sample_id].append(idx)
        built.append(SyntheticFrame(idx, distinct_id, image, golds, mask))

    catalog = tuple(_catalog_entry(spec, visibility[spec.sample_id]) for spec in (*static_specs, typed_secret_spec))
    return ScenarioStream(
        name="typing",
        description="1080p sabit hassas alanlar + kademeli klavye yazimi ve imlec (15 guncelleme/sn, 30Hz kayipsiz)",
        size=SIZE,
        target_hz=target_hz,
        initial=built[0],
        frames=tuple(built[1:]),
        sample_catalog=catalog,
    )


def build_window_move_scenario(frame_count: int = 120, target_hz: float = DEFAULT_HZ) -> ScenarioStream:
    """1080p desktop background + moving foreground app window (horizontal, vertical, diagonal)."""
    font_title = load_font("segoeui.ttf", 22)
    font_body = load_font("segoeui.ttf", 23)
    font_mono = load_font("consola.ttf", 22)

    # Static desktop backdrop.
    desk_rgb = PilImage.new("RGB", SIZE, (42, 56, 76))
    desk_norm = PilImage.new("1", SIZE, 0)
    dd = ImageDraw.Draw(desk_rgb)
    dnd = ImageDraw.Draw(desk_norm)
    for gx in range(0, WIDTH, 160):
        dd.line((gx, 0, gx, HEIGHT - 54), fill=(52, 68, 92), width=1)
    for gy in range(0, HEIGHT - 54, 160):
        dd.line((0, gy, WIDTH, gy), fill=(52, 68, 92), width=1)
    dd.rectangle((0, HEIGHT - 54, WIDTH - 1, HEIGHT - 1), fill=(30, 38, 52))
    _draw_text_ordinary(dd, dnd, (28, HEIGHT - 42), "Sentetik Masaustu  |  Pencere Hareketi Oturumu  |  1080p 30Hz", font_title, HEADER_INK)
    desk_bgr = cv2.cvtColor(np.asarray(desk_rgb), cv2.COLOR_RGB2BGR)
    desk_mask = np.asarray(desk_norm, dtype=bool)

    # Foreground window (rendered once, translated cleanly across frames).
    win_w, win_h = 1000, 560
    win_rgb = PilImage.new("RGB", (win_w, win_h), LIGHT_SURFACE)
    win_norm = PilImage.new("1", (win_w, win_h), 0)
    wd = ImageDraw.Draw(win_rgb)
    wnd = ImageDraw.Draw(win_norm)
    wd.rectangle((0, 0, win_w - 1, win_h - 1), fill=LIGHT_SURFACE, outline=HEADER_BG, width=3)
    wd.rectangle((0, 0, win_w - 1, 56), fill=HEADER_BG)
    _draw_text_ordinary(wd, wnd, (22, 14), "Musteri Paneli - Hareketli Pencere", font_title, HEADER_INK)
    _draw_text_ordinary(wd, wnd, (32, 82), "Oturum Durumu: Sentetik pencere surukleme testi", font_body, LIGHT_MUTED)

    specs = (
        SampleSpec("move-iban-01", Category.IBAN, "IBAN: ", "TR12 0000 00A1 2B34 56CD E789 01", Status.VERIFIED),
        SampleSpec("move-email-01", Category.EMAIL, "E-posta: ", "demo+move@example.invalid", Status.CANDIDATE),
        SampleSpec("move-card-01", Category.CARD, "Card: ", "4242 4242 4242 4242", Status.VERIFIED),
        SampleSpec("move-api-01", Category.API_KEY, "API_KEY: ", "Synthetic-Local-Stage1-Move-B2", Status.SUSPECTED),
    )
    local_gold: list[LabeledGold] = []
    for idx, spec in enumerate(specs):
        y = 148 + idx * 82
        wd.rectangle((28, y - 10, win_w - 32, y + 44), fill=(244, 247, 252), outline=BORDER_LIGHT)
        font = font_mono if spec.category in (Category.IBAN, Category.CARD, Category.API_KEY) else font_body
        gold = _draw_field(wd, wnd, spec, 44, y, font, LIGHT_INK, size=(win_w, win_h))
        if gold is not None:
            local_gold.append(gold)
    _draw_text_ordinary(wd, wnd, (32, 492), "Not: Yatay, dikey ve capraz pencere hareketi sira ile uygulanir.", font_body, LIGHT_MUTED)
    win_bgr = cv2.cvtColor(np.asarray(win_rgb), cv2.COLOR_RGB2BGR)
    win_mask = np.asarray(win_norm, dtype=bool)

    seg = max(1, frame_count // 3)
    wx, wy = 80, 60
    coords: list[tuple[int, int]] = [(wx, wy)]
    for idx in range(1, frame_count + 1):
        if idx <= seg:
            wx = min(WIDTH - win_w - 60, wx + 18)
        elif idx <= 2 * seg:
            wy = min(HEIGHT - win_h - 80, wy + 9)
        else:
            wx = max(80, wx - 16)
            wy = max(60, wy - 8)
        coords.append((wx, wy))

    visibility: dict[str, list[int]] = defaultdict(list)
    built: list[SyntheticFrame] = []
    for idx, (ox, oy) in enumerate(coords):
        frame_bgr = desk_bgr.copy()
        frame_bgr[oy : oy + win_h, ox : ox + win_w] = win_bgr
        frame_bgr.setflags(write=False)

        frame_mask = desk_mask.copy()
        frame_mask[oy : oy + win_h, ox : ox + win_w] = win_mask
        frame_mask.setflags(write=False)

        golds = tuple(
            replace(g, boxes=tuple((bx + ox, by + oy, bw, bh) for bx, by, bw, bh in g.boxes))
            for g in local_gold
        )
        if idx >= 1:
            for item in golds:
                visibility[item.sample_id].append(idx)
        built.append(SyntheticFrame(idx, idx, frame_bgr, golds, frame_mask))

    catalog = tuple(_catalog_entry(spec, visibility[spec.sample_id]) for spec in specs)
    return ScenarioStream(
        name="window_move",
        description="1080p masaustu uzerinde yatay, dikey ve capraz pencere hareketi (30Hz kayipsiz)",
        size=SIZE,
        target_hz=target_hz,
        initial=built[0],
        frames=tuple(built[1:]),
        sample_catalog=catalog,
    )


def build_tab_switch_scenario(frame_count: int = 120, target_hz: float = DEFAULT_HZ) -> ScenarioStream:
    """1080p multi-tab browser UI switching across sensitive, dark, and clean tabs."""
    font_title = load_font("segoeui.ttf", 22)
    font_heading = load_font("segoeui.ttf", 28)
    font_body = load_font("segoeui.ttf", 24)
    font_mono = load_font("consola.ttf", 24)

    tab_names = ("Hesap Ozeti", "API ve Guvenlik", "Genel Dokuman", "Odeme ve Iletisim")
    tab_specs: dict[int, tuple[SampleSpec, ...]] = {
        0: (
            SampleSpec("tab-iban-01", Category.IBAN, "IBAN: ", "TR12 0000 00A1 2B34 56CD E789 01", Status.VERIFIED),
            SampleSpec("tab-tckn-01", Category.TCKN, "TCKN: ", "123 456 789 50", Status.VERIFIED),
        ),
        1: (
            SampleSpec("tab-api-01", Category.API_KEY, "API_KEY: ", "Synthetic-Local-Stage1-Tab-C3", Status.SUSPECTED),
            SampleSpec("tab-pass-01", Category.PASSWORD, "Parola: ", "SyntheticPass-Tab9!", Status.SUSPECTED),
            SampleSpec("tab-email-01", Category.EMAIL, "E-posta: ", "sec+tab@example.invalid", Status.CANDIDATE),
        ),
        2: (),
        3: (
            SampleSpec("tab-card-01", Category.CARD, "Card: ", "4242 4242 4242 4242", Status.VERIFIED),
            SampleSpec("tab-phone-01", Category.PHONE, "Telefon: ", "0500 000 00 31", Status.CANDIDATE),
            SampleSpec("tab-email-02", Category.EMAIL, "E-posta: ", "billing+tab@example.invalid", Status.CANDIDATE),
        ),
    }

    rendered_tabs: dict[int, tuple[Image, tuple[LabeledGold, ...], np.ndarray]] = {}
    for tab_idx, title in enumerate(tab_names):
        dark = tab_idx == 1
        bg = DARK_BG if dark else LIGHT_BG
        surface = DARK_SURFACE if dark else LIGHT_SURFACE
        ink = DARK_INK if dark else LIGHT_INK
        muted = DARK_MUTED if dark else LIGHT_MUTED
        border = BORDER_DARK if dark else BORDER_LIGHT

        rgb = PilImage.new("RGB", SIZE, bg)
        norm = PilImage.new("1", SIZE, 0)
        d = ImageDraw.Draw(rgb)
        nd = ImageDraw.Draw(norm)

        # Browser tab strip.
        d.rectangle((0, 0, WIDTH - 1, 64), fill=(32, 42, 58))
        for i, name in enumerate(tab_names):
            tx0 = 24 + i * 280
            active = i == tab_idx
            fill = surface if active else (46, 58, 78)
            txt_fill = ink if active else HEADER_INK
            d.rectangle((tx0, 10, tx0 + 264, 63), fill=fill, outline=border)
            _draw_text_ordinary(d, nd, (tx0 + 18, 22), name, font_title, txt_fill)

        d.rectangle((0, 64, WIDTH - 1, 118), fill=surface, outline=border)
        _draw_text_ordinary(d, nd, (32, 78), f"https://sentetik.local/sekme/{tab_idx + 1}", font_title, muted)

        # Main tab body.
        d.rectangle((80, 156, WIDTH - 80, HEIGHT - 70), fill=surface, outline=border, width=2)
        _draw_text_ordinary(d, nd, (124, 190), f"Sekme {tab_idx + 1}: {title}", font_heading, ink)

        golds: list[LabeledGold] = []
        if tab_idx == 2:
            paragraphs = (
                "Bu sekme hicbir hassas alan icermeyen temiz belge sayfasidir.",
                "Sekme gecisinde onceki sekmedeki maskelerin guvenle kalkmasi olculur.",
                "Birim testi, performans olcumu ve tekrarlanabilirlik yerel ortamda calisir.",
                "Gercek kullanici verisi, aktif pencere veya ag aktarimi kullanilmaz.",
                "Tum pikseller bellek ici kayipsiz BGR dizileri olarak uretilir.",
            )
            for row_i, text in enumerate(paragraphs):
                _draw_text_ordinary(d, nd, (124, 276 + row_i * 68), text, font_body, ink)
        else:
            for row_i, spec in enumerate(tab_specs[tab_idx]):
                y = 280 + row_i * 108
                card_fill = (44, 56, 76) if dark else (243, 246, 252)
                d.rectangle((124, y - 14, WIDTH - 140, y + 52), fill=card_fill, outline=border, width=2)
                font = font_mono if spec.category in (Category.IBAN, Category.CARD, Category.API_KEY) else font_body
                gold = _draw_field(d, nd, spec, 150, y, font, ink)
                if gold is not None:
                    golds.append(gold)
            _draw_text_ordinary(
                d, nd, (124, 680),
                f"Ozet notu: Sekme {tab_idx + 1} sentetik tam ekran icerigi (1920x1080).",
                font_body, muted,
            )

        rendered_tabs[tab_idx] = (_to_bgr_readonly(rgb), tuple(golds), _to_bool_mask(norm))

    # Initial frame is tab 0; active stream switches every 15 frames (0.5s at 30Hz).
    schedule = (1, 2, 3, 0, 2, 1, 3, 2)
    dwell = max(1, frame_count // len(schedule))
    visibility: dict[str, list[int]] = defaultdict(list)

    init_img, init_golds, init_mask = rendered_tabs[0]
    initial = SyntheticFrame(0, 0, init_img, init_golds, init_mask)

    frames: list[SyntheticFrame] = []
    distinct_id = 0
    prev_tab = 0
    for idx in range(1, frame_count + 1):
        slot = min(len(schedule) - 1, (idx - 1) // dwell)
        tab_idx = schedule[slot]
        if tab_idx != prev_tab:
            distinct_id += 1
            prev_tab = tab_idx
        img, golds, mask = rendered_tabs[tab_idx]
        for item in golds:
            visibility[item.sample_id].append(idx)
        frames.append(SyntheticFrame(idx, distinct_id, img, golds, mask))

    all_specs = tuple(spec for specs in tab_specs.values() for spec in specs)
    catalog = tuple(_catalog_entry(spec, visibility[spec.sample_id]) for spec in all_specs)
    return ScenarioStream(
        name="tab_switch",
        description="1080p cok sekmeli arayuzde hassas/temiz/koyu sekmeler arasi gecis (0.5 sn/sekme, 30Hz kayipsiz)",
        size=SIZE,
        target_hz=target_hz,
        initial=initial,
        frames=tuple(frames),
        sample_catalog=catalog,
    )


SCENARIO_BUILDERS = {
    "scroll": build_scroll_scenario,
    "typing": build_typing_scenario,
    "window_move": build_window_move_scenario,
    "tab_switch": build_tab_switch_scenario,
}


class SyntheticClockFeed:
    """Lossless 30Hz frame timeline presented through the DxcamCapture contract."""

    def __init__(self, scenario: ScenarioStream):
        self.scenario = scenario
        self._lock = Lock()
        self._stream_start: float | None = None
        self._stream_end: float | None = None
        self._last_sent_key: tuple[int, int] | None = None
        self._seq = 0
        self.captures: list[CaptureEvent] = []
        self.received = False
        self.last_ticks = 0

    def start_stream(self) -> tuple[float, float]:
        with self._lock:
            now = perf_counter()
            duration = len(self.scenario.frames) / self.scenario.target_hz
            self._stream_start = now
            self._stream_end = now + duration
            self.captures.clear()
            return now, self._stream_end

    def matches_cached_monitor(self, _monitor) -> bool:
        return True

    def grab(self) -> Image | None:
        grab_started = perf_counter()
        with self._lock:
            start = self._stream_start
            end = self._stream_end
            if start is None:
                frame = self.scenario.initial
                key = (0, frame.distinct_id)
                if self._last_sent_key == key:
                    return None
                self._last_sent_key = key
                self.received = True
                self.last_ticks += 1
                return frame.image.copy()

            if grab_started >= end:
                frame = self.scenario.frames[-1]
                key = (frame.index, frame.distinct_id)
                if self._last_sent_key == key:
                    return None
                self._last_sent_key = key
                self.received = True
                self.last_ticks += 1
                return frame.image.copy()

            slot = min(len(self.scenario.frames) - 1, int((grab_started - start) * self.scenario.target_hz))
            frame = self.scenario.frames[slot]
            # Match DxcamCapture new-frame-only deduplication when pixels are unchanged.
            if self._last_sent_key is not None and self._last_sent_key[1] == frame.distinct_id:
                return None
            self._last_sent_key = (frame.index, frame.distinct_id)
            self.received = True
            self.last_ticks += 1
            out = frame.image.copy()
            grab_done = perf_counter()
            self._seq += 1
            emitted_at = start + slot / self.scenario.target_hz
            self.captures.append(
                CaptureEvent(self._seq, frame.index, frame.distinct_id, emitted_at, grab_started, grab_done)
            )
            return out

    def close(self) -> None:
        pass


def distribution(values: Sequence[float | None]) -> dict | None:
    data = sorted(float(v) for v in values if v is not None)
    if not data:
        return None
    p95 = quantiles(data, n=20, method="inclusive")[18] if len(data) > 1 else data[0]
    return {
        "n": len(data),
        "p50": round(median(data), 3),
        "p95": round(p95, 3),
        "max": round(data[-1], 3),
        "mean": round(fmean(data), 3),
    }


def match_capture_event(captured_at: float | None, captures: Sequence[CaptureEvent]) -> CaptureEvent | None:
    """Map SafeOutput.captured_at (loop `observed`) to the exact CaptureEvent that grabbed it."""
    if captured_at is None or not captures:
        return None
    starts = [event.grab_started for event in captures]
    idx = bisect_left(starts, captured_at)
    # Normal path: CaptureSession sets observed=started immediately before grab().
    if idx < len(captures) and captures[idx].grab_started - captured_at <= 0.15:
        return captures[idx]
    if idx > 0 and abs(captured_at - captures[idx - 1].grab_started) <= 0.05:
        return captures[idx - 1]
    return None


def _pixel_coverage_for_frame(image: Image, golds: Sequence[LabeledGold]) -> list[dict]:
    """Check actual published BGR pixels (pure black == masked) over each Gold box."""
    black = np.all(image == 0, axis=2)
    rows = []
    for item in golds:
        total_px = 0
        covered_px = 0
        for box in item.boxes:
            patch = region_view(black, box)
            total_px += patch.size
            covered_px += int(np.count_nonzero(patch))
        if total_px <= 0 or covered_px <= 0:
            status = "missed"
        elif covered_px == total_px:
            status = "full"
        else:
            status = "partial"
        rows.append({
            "sample_id": item.sample_id,
            "category": str(item.category),
            "status": status,
            "covered_pixels": covered_px,
            "total_pixels": total_px,
            "leaked_pixels": total_px - covered_px,
        })
    return rows


def _aggregate_pixel_coverage(frame_entries: Sequence[list[dict]]) -> dict:
    totals = Counter()
    by_category: dict[str, Counter] = defaultdict(Counter)
    by_sample: dict[str, Counter] = defaultdict(Counter)
    leaked_pixels = 0
    total_pixels = 0
    for entries in frame_entries:
        for item in entries:
            totals["instances"] += 1
            totals[item["status"]] += 1
            total_pixels += item["total_pixels"]
            leaked_pixels += item["leaked_pixels"]
            cat = by_category[item["category"]]
            cat["instances"] += 1
            cat[item["status"]] += 1
            cat["leaked_pixels"] += item["leaked_pixels"]
            sample = by_sample[item["sample_id"]]
            sample["instances"] += 1
            sample[item["status"]] += 1
            sample["leaked_pixels"] += item["leaked_pixels"]
    instances = totals["instances"]
    full = totals["full"]
    partial = totals["partial"]
    missed = totals["missed"]
    return {
        "frames_evaluated": len(frame_entries),
        "gold_instances": instances,
        "full": full,
        "partial": partial,
        "missed": missed,
        "leaked_instances": partial + missed,
        "full_coverage_rate": round(full / instances, 6) if instances else None,
        "pixel_coverage_rate": round((total_pixels - leaked_pixels) / total_pixels, 6) if total_pixels else None,
        "total_gold_pixels": total_pixels,
        "leaked_pixels": leaked_pixels,
        "by_category": {k: dict(v) for k, v in sorted(by_category.items())},
        "by_sample_id": {k: dict(v) for k, v in sorted(by_sample.items())},
    }


def _dedupe_by_pixels(events: Sequence, initial_image: Image | None = None) -> list:
    distinct = []
    prev = initial_image
    for event in events:
        if prev is None or not np.array_equal(prev, event.image):
            distinct.append(event)
            prev = event.image
    return distinct


def _longest_freeze_ms(start: float, end: float, publish_times: Sequence[float]) -> tuple[float, dict | None]:
    times = [start, *sorted(t for t in publish_times if start <= t <= end), end]
    gaps_ms = [(b - a) * 1000.0 for a, b in zip(times, times[1:])]
    return round(max(gaps_ms), 3), distribution(gaps_ms)


def _stage_breakdown(event: ApprovedEvent) -> dict[str, float | None]:
    metrics = event.metrics
    times = metrics.times if metrics is not None else None
    if metrics is None or times is None:
        return {}
    capture_ms = (times.capture_done - event.captured_at) * 1000.0 if times.capture_done is not None else None
    plan_ms = metrics.plan_ms
    plan_start = times.change_done - (plan_ms / 1000.0)
    queue_wait_ms = max(0.0, (plan_start - times.capture_done) * 1000.0) if times.capture_done is not None else None
    ipc_to_worker_ms = (times.ocr_started - times.change_done) * 1000.0 if times.ocr_started is not None else None
    worker_total_ms = (
        (times.ocr_done - times.ocr_started) * 1000.0
        if times.ocr_started is not None and times.ocr_done is not None
        else None
    )
    complete_start = times.approved - (metrics.production_ms / 1000.0)
    ipc_from_worker_ms = (complete_start - times.ocr_done) * 1000.0 if times.ocr_done is not None else None
    detection_and_coverage_ms = (
        (times.detection_done - complete_start) * 1000.0 if times.detection_done is not None else None
    )
    coverage_check_ms = (
        max(0.0, detection_and_coverage_ms - metrics.detection_ms - metrics.field_ms)
        if detection_and_coverage_ms is not None
        else None
    )
    mask_stage_ms = (
        (times.masking_done - times.detection_done) * 1000.0
        if times.masking_done is not None and times.detection_done is not None
        else None
    )
    seal_ms = (times.approved - times.masking_done) * 1000.0 if times.masking_done is not None else None
    publish_view_ms = max(0.0, (event.view_published_at - times.approved) * 1000.0)
    return {
        "capture_ms": capture_ms,
        "queue_wait_ms": queue_wait_ms,
        "plan_ms": plan_ms,
        "motion_ms": metrics.motion_ms,
        "ipc_to_worker_ms": ipc_to_worker_ms,
        "worker_total_ms": worker_total_ms,
        "ocr_ms": metrics.ocr_ms,
        "context_ocr_ms": metrics.context_ocr_ms,
        "visual_ms": metrics.visual_ms,
        "yolo_ms": metrics.yolo_ms,
        "ipc_from_worker_ms": ipc_from_worker_ms,
        "complete_ms": metrics.production_ms,
        "detection_and_coverage_ms": detection_and_coverage_ms,
        "detection_ms": metrics.detection_ms,
        "field_ms": metrics.field_ms,
        "coverage_check_ms": coverage_check_ms,
        "mask_ms": metrics.mask_ms,
        "mask_stage_ms": mask_stage_ms,
        "seal_ms": seal_ms,
        "publish_view_ms": publish_view_ms,
        "total_approved_ms": metrics.total_ms,
        "capture_to_view_publish_ms": (event.view_published_at - event.captured_at) * 1000.0,
    }


def _sample_process_tree() -> tuple[float, int]:
    proc = psutil.Process()
    cpu = 0.0
    rss = 0
    for p in (proc, *proc.children(recursive=True)):
        try:
            times = p.cpu_times()
            cpu += times.user + times.system
            rss += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return cpu, rss


def run_benchmark(
    *,
    scenarios: Sequence[str] = ALL_SCENARIOS,
    seconds: float = DEFAULT_SECONDS,
    target_hz: float = DEFAULT_HZ,
    ocr_device: OcrDevice = "gpu",
    ocr_scale: float = 1.0,
    visual: bool = False,
    yolo: bool = False,
    regional: bool = True,
    motion: bool = True,
    smart_fields: bool = False,
    warmup_timeout_s: float = 120.0,
) -> dict:
    frame_count = max(1, round(seconds * target_hz))
    policy = MaskPolicy()
    ocr_config = OcrConfig(device=ocr_device, scale=ocr_scale, visual=visual, yolo=yolo)
    regional_config = RegionalConfig(enabled=regional, motion=motion) if regional else RegionalConfig(enabled=False, motion=False)

    current_feed: list[SyntheticClockFeed | None] = [None]
    window_bounds: list[tuple[float, float] | None] = [None]
    phase_lock = Lock()
    initial_approved = Event()

    requests_log: list[tuple[float, CaptureRequest]] = []
    approved_events: list[ApprovedEvent] = []
    interim_events: list[InterimEvent] = []
    visible_events: list[VisibleEvent] = []
    interim_calls: list[tuple[float, float, bool]] = []
    complete_calls: list[dict] = []

    last_approved_id: list[int | None] = [None]
    last_interim_img_id: list[int | None] = [None]
    last_displayed_img_id: list[int | None] = [None]
    seen_visible_approved_ids: set[int] = set()
    initial_output_holder: list[SafeOutput | None] = [None]
    runtime_info: dict[str, object] = {}

    def on_request(req: CaptureRequest) -> None:
        now = perf_counter()
        with phase_lock:
            bounds = window_bounds[0]
            if bounds is not None and bounds[0] <= now < bounds[1]:
                requests_log.append((now, req))

    def on_publish(view: SessionView) -> None:
        now = perf_counter()
        with phase_lock:
            if view.gpu_name:
                runtime_info["gpu_name"] = view.gpu_name
            runtime_info["ocr_device"] = view.ocr_device
            runtime_info["ocr_fallback"] = view.ocr_fallback
            runtime_info["capture_backend"] = view.capture_backend
            runtime_info["capture_fallback"] = view.capture_fallback

            bounds = window_bounds[0]
            if bounds is None:
                if (
                    not initial_approved.is_set()
                    and view.status == "running"
                    and view.output is not None
                    and view.output.frame_id is not None
                ):
                    initial_output_holder[0] = view.output
                    last_approved_id[0] = view.output.frame_id
                    last_displayed_img_id[0] = id(view.output.image)
                    seen_visible_approved_ids.add(view.output.frame_id)
                    initial_approved.set()
                return

            start, end = bounds
            if not (start <= now < end):
                return

            out = view.output
            if (
                out is not None
                and out.frame_id is not None
                and out.frame_id != last_approved_id[0]
            ):
                last_approved_id[0] = out.frame_id
                approved_events.append(
                    ApprovedEvent(
                        frame_id=out.frame_id,
                        captured_at=out.captured_at if out.captured_at is not None else now,
                        approved_at=out.published_at if out.published_at is not None else now,
                        view_published_at=now,
                        metrics=out.metrics,
                        masks=out.masks,
                        image=out.image,
                    )
                )

            interim = view.interim
            if interim is not None and id(interim.image) != last_interim_img_id[0]:
                last_interim_img_id[0] = id(interim.image)
                interim_events.append(
                    InterimEvent(
                        base_frame_id=interim.frame_id,
                        captured_at=interim.captured_at if interim.captured_at is not None else now,
                        interim_published_at=interim.published_at if interim.published_at is not None else now,
                        view_published_at=now,
                        image=interim.image,
                    )
                )

            displayed = interim if interim is not None else out
            if displayed is not None and (interim is not None or displayed.frame_id is not None):
                img_id = id(displayed.image)
                if img_id != last_displayed_img_id[0]:
                    # Do not count falling back from an interim frame to an already-shown approved frame.
                    is_stale_fallback = interim is None and displayed.frame_id in seen_visible_approved_ids
                    last_displayed_img_id[0] = img_id
                    if not is_stale_fallback:
                        if interim is None and displayed.frame_id is not None:
                            seen_visible_approved_ids.add(displayed.frame_id)
                        visible_events.append(
                            VisibleEvent(
                                kind="interim" if interim is not None else "approved",
                                frame_id=displayed.frame_id,
                                captured_at=displayed.captured_at,
                                output_published_at=displayed.published_at,
                                view_published_at=now,
                                image=displayed.image,
                            )
                        )

    orig_interim = SafeFrameManager.interim_output
    orig_complete = SafeFrameManager.complete

    def wrapped_interim(self: SafeFrameManager, image: Image, captured_at: float, plan) -> SafeOutput | None:
        t0 = perf_counter()
        result = orig_interim(self, image, captured_at, plan)
        t1 = perf_counter()
        with phase_lock:
            bounds = window_bounds[0]
            if bounds is not None and bounds[0] <= t1 < bounds[1]:
                interim_calls.append((t1, (t1 - t0) * 1000.0, result is not None))
        return result

    def wrapped_complete(self: SafeFrameManager, scan) -> bool:
        accepted = orig_complete(self, scan)
        now = perf_counter()
        with phase_lock:
            bounds = window_bounds[0]
            if bounds is not None and bounds[0] <= now < bounds[1]:
                complete_calls.append({
                    "frame_id": scan.frame_id,
                    "regional": bool(scan.regional),
                    "accepted": bool(accepted),
                    "failure": None if accepted else self.output().failure,
                    "at": now,
                })
        return accepted

    def fake_resolve(choice: SourceChoice):
        geom = {"left": 0, "top": 0, "width": WIDTH, "height": HEIGHT, "unique_id": choice.monitor_id or "synthetic-1080p"}
        return geom, geom

    def fake_dxcam(*_args, **_kwargs):
        feed = current_feed[0]
        if feed is None:
            raise RuntimeError("Sentetik kaynak hazir degil.")
        return feed

    scenario_results: dict[str, dict] = {}
    cold_first_approved_ms: float | None = None

    with ExitStack() as stack:
        stack.enter_context(patch.object(capture_session, "resolve_source", fake_resolve))
        stack.enter_context(patch.object(capture_session, "share_overlaps", lambda *_: False))
        stack.enter_context(patch.object(capture_session, "DxcamCapture", fake_dxcam))
        stack.enter_context(patch.object(SafeFrameManager, "interim_output", wrapped_interim))
        stack.enter_context(patch.object(SafeFrameManager, "complete", wrapped_complete))

        session = CaptureSession(
            target_fps=round(target_hz),
            ocr=ocr_config,
            policy=policy,
            regional=regional_config,
            on_request=on_request,
            on_publish=on_publish,
        )
        try:
            session.set_capture_backend("dxcam")
            session.set_smart_fields(smart_fields)

            for idx_scen, name in enumerate(scenarios):
                if name not in SCENARIO_BUILDERS:
                    raise ValueError(f"Bilinmeyen senaryo: {name}")
                scenario = SCENARIO_BUILDERS[name](frame_count=frame_count, target_hz=target_hz)
                feed = SyntheticClockFeed(scenario)

                with phase_lock:
                    current_feed[0] = feed
                    window_bounds[0] = None
                    requests_log.clear()
                    approved_events.clear()
                    interim_events.clear()
                    visible_events.clear()
                    interim_calls.clear()
                    complete_calls.clear()
                    last_approved_id[0] = None
                    last_interim_img_id[0] = None
                    last_displayed_img_id[0] = None
                    seen_visible_approved_ids.clear()
                    initial_output_holder[0] = None
                    initial_approved.clear()

                warmup_started = perf_counter()
                session.configure(SourceChoice(1, f"synthetic-{name}"))
                if not initial_approved.wait(warmup_timeout_s):
                    view = session.snapshot()
                    raise RuntimeError(
                        f"Senaryo '{name}' ilk onayi {warmup_timeout_s}s icinde alinamadi "
                        f"(status={view.status}, error={view.last_error}, ocr={view.ocr_device})."
                    )
                warmup_ms = (perf_counter() - warmup_started) * 1000.0
                if idx_scen == 0:
                    cold_first_approved_ms = warmup_ms

                if ocr_device in ("gpu", "rapid") and runtime_info.get("ocr_fallback"):
                    raise RuntimeError("GPU OCR istendi ancak oturum CPU geri donusune gecti.")

                cpu_start, rss_start = _sample_process_tree()
                peak_rss = rss_start

                start_ts, end_ts = feed.start_stream()
                with phase_lock:
                    window_bounds[0] = (start_ts, end_ts)

                # Wait through the 30Hz timeline while sampling process RSS lightly.
                while True:
                    now = perf_counter()
                    if now >= end_ts:
                        break
                    _, rss_now = _sample_process_tree()
                    if rss_now > peak_rss:
                        peak_rss = rss_now
                    sleep(min(0.05, max(0.001, end_ts - now)))

                cpu_end, rss_end = _sample_process_tree()
                peak_rss = max(peak_rss, rss_end)

                with phase_lock:
                    window_bounds[0] = None
                    snap_captures = list(feed.captures)
                    snap_requests = list(requests_log)
                    snap_approved = list(approved_events)
                    snap_interim = list(interim_events)
                    snap_visible = list(visible_events)
                    snap_interim_calls = list(interim_calls)
                    snap_complete_calls = list(complete_calls)
                    init_output = initial_output_holder[0]

                session.configure(None)

                scenario_results[name] = _evaluate_scenario(
                    scenario=scenario,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    warmup_ms=warmup_ms,
                    initial_image=init_output.image if init_output is not None else None,
                    captures=snap_captures,
                    requests=snap_requests,
                    approved_events=snap_approved,
                    interim_events=snap_interim,
                    visible_events=snap_visible,
                    interim_calls=snap_interim_calls,
                    complete_calls=snap_complete_calls,
                    cpu_seconds=cpu_end - cpu_start,
                    peak_rss_mib=peak_rss / (1024 * 1024),
                )
        finally:
            session.shutdown()
            session.join()

    overall = _aggregate_overall(scenario_results)
    return {
        "disclaimer": (
            "YAPAY 1080P OTURUM: Bu olcum gercek canli masaustu, gercek kullanici penceresi, "
            "gercek DXGI/WGC ekran yakalama veya canli tarayici WebRTC akisi degildir. "
            "Kayipsiz bellek ici sentetik 1920x1080 BGR kareler normal CaptureSession + "
            "SafeFrameManager + GPU OCR yolundan 30Hz zaman cizelgesiyle gecirilmistir."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "resolution": list(SIZE),
            "target_hz": target_hz,
            "seconds_per_scenario": seconds,
            "frames_per_scenario": frame_count,
            "ocr_requested": ocr_device,
            "ocr_scale": ocr_scale,
            "ocr_active": runtime_info.get("ocr_device"),
            "ocr_fallback": runtime_info.get("ocr_fallback"),
            "gpu_name": runtime_info.get("gpu_name"),
            "capture_backend": runtime_info.get("capture_backend"),
            "capture_fallback": runtime_info.get("capture_fallback"),
            "regional_enabled": regional,
            "motion_enabled": motion,
            "visual_enabled": ocr_config.visual,
            "yolo_enabled": yolo,
            "smart_fields_enabled": smart_fields,
            "cold_first_approved_ms": round(cold_first_approved_ms, 3) if cold_first_approved_ms is not None else None,
        },
        "overall": overall,
        "scenarios": scenario_results,
    }


def _evaluate_scenario(
    *,
    scenario: ScenarioStream,
    start_ts: float,
    end_ts: float,
    warmup_ms: float,
    initial_image: Image | None,
    captures: Sequence[CaptureEvent],
    requests: Sequence[tuple[float, CaptureRequest]],
    approved_events: Sequence[ApprovedEvent],
    interim_events: Sequence[InterimEvent],
    visible_events: Sequence[VisibleEvent],
    interim_calls: Sequence[tuple[float, float, bool]],
    complete_calls: Sequence[dict],
    cpu_seconds: float,
    peak_rss_mib: float,
) -> dict:
    duration_s = max(1e-6, end_ts - start_ts)
    frames_by_index = {frame.index: frame for frame in scenario.frames}

    # Count distinct source frames emitted during the timed 30Hz stream.
    source_frames = len(scenario.frames)
    source_distinct_ids = []
    prev_distinct = scenario.initial.distinct_id
    for frame in scenario.frames:
        if frame.distinct_id != prev_distinct:
            source_distinct_ids.append(frame.distinct_id)
            prev_distinct = frame.distinct_id
    source_distinct_count = len(source_distinct_ids)

    captured_distinct_ids = {event.distinct_id for event in captures}
    captured_distinct_count = len(captured_distinct_ids)
    capture_dropped = max(0, source_distinct_count - captured_distinct_count)

    # Deduplicate published frames strictly by actual pixel difference.
    distinct_approved = _dedupe_by_pixels(approved_events, initial_image)
    distinct_interim = _dedupe_by_pixels(interim_events, initial_image)
    distinct_visible = _dedupe_by_pixels(visible_events, initial_image)

    visible_interim_count = sum(1 for ev in distinct_visible if ev.kind == "interim")
    visible_approved_count = sum(1 for ev in distinct_visible if ev.kind == "approved")

    # Map distinct visible and interim events to unique source distinct_ids so recompositions
    # of the same source frame (when manager.approved advances while latest stays the same)
    # do not inflate unique source-frame delivery FPS.
    visible_source_ids: set[int] = set()
    interim_source_ids: set[int] = set()
    approved_source_ids: set[int] = set()
    for ev in distinct_visible:
        cap = match_capture_event(ev.captured_at, captures)
        if cap is not None:
            visible_source_ids.add(cap.distinct_id)
    for ev in distinct_interim:
        cap = match_capture_event(ev.captured_at, captures)
        if cap is not None:
            interim_source_ids.add(cap.distinct_id)
    for ev in distinct_approved:
        cap = match_capture_event(ev.captured_at, captures)
        if cap is not None:
            approved_source_ids.add(cap.distinct_id)

    interim_recomposed_same_source = max(0, len(distinct_interim) - len(interim_source_ids))
    publish_dropped_effective = max(0, source_distinct_count - len(visible_source_ids))
    publish_dropped_approved = max(0, source_distinct_count - len(approved_source_ids))

    # Freezes.
    freeze_effective_ms, gap_effective = _longest_freeze_ms(
        start_ts, end_ts, [ev.view_published_at for ev in distinct_visible]
    )
    freeze_approved_ms, gap_approved = _longest_freeze_ms(
        start_ts, end_ts, [ev.view_published_at for ev in distinct_approved]
    )

    # Stage timing breakdown for distinct approved frames.
    stage_buckets: dict[str, list[float]] = defaultdict(list)
    approved_modes = Counter()
    approved_reasons = Counter()
    ocr_pixels_list: list[float] = []
    reused_pixels_list: list[float] = []
    mask_counts: list[float] = []
    guarded_counts: list[float] = []
    approved_emit_to_publish_ms: list[float] = []

    approved_pixel_cov_rows: list[list[dict]] = []
    approved_mask_origins = Counter()
    approved_mask_categories = Counter()
    ordinary_masked_px = 0
    ordinary_total_px = 0
    approved_mapped = 0

    for ev in distinct_approved:
        stages = _stage_breakdown(ev)
        for key, value in stages.items():
            if value is not None:
                stage_buckets[key].append(value)
        if ev.metrics is not None:
            approved_modes[ev.metrics.mode] += 1
            approved_reasons[ev.metrics.reason] += 1
            ocr_pixels_list.append(float(ev.metrics.ocr_pixels))
            reused_pixels_list.append(float(ev.metrics.reused_pixels))
            mask_counts.append(float(ev.metrics.mask_count))
            guarded_counts.append(float(ev.metrics.guarded_count))

        cap = match_capture_event(ev.captured_at, captures)
        if cap is not None:
            approved_mapped += 1
            approved_emit_to_publish_ms.append((ev.view_published_at - cap.emitted_at) * 1000.0)
            frame = frames_by_index[cap.frame_index]
            approved_pixel_cov_rows.append(_pixel_coverage_for_frame(ev.image, frame.gold))
            safe_out = SafeOutput(
                ev.image, FrameState.PROCESSED, ev.frame_id, metrics=ev.metrics,
                captured_at=ev.captured_at, published_at=ev.approved_at, masks=ev.masks,
            )
            geo = evaluate_safe_output(
                safe_out, SIZE, frame.gold, frame_id=ev.frame_id, approved=True,
                complete_labels=True, ordinary_pixels=frame.ordinary_mask,
            )
            approved_mask_origins.update(geo.get("masks_by_origin", {}))
            approved_mask_categories.update(geo.get("masks_by_category", {}))
            if geo.get("ordinary_pixels_masked") is not None:
                ordinary_masked_px += geo["ordinary_pixels_masked"]
                ordinary_total_px += int(np.count_nonzero(frame.ordinary_mask))

    # Interim timing and pixel mask coverage.
    interim_capture_to_publish_ms: list[float] = []
    interim_post_capture_ms: list[float] = []
    interim_emit_to_publish_ms: list[float] = []
    interim_pixel_cov_rows: list[list[dict]] = []
    interim_mapped = 0
    for ev in distinct_interim:
        interim_capture_to_publish_ms.append((ev.view_published_at - ev.captured_at) * 1000.0)
        cap = match_capture_event(ev.captured_at, captures)
        if cap is not None:
            interim_mapped += 1
            interim_post_capture_ms.append(max(0.0, (ev.view_published_at - cap.grab_done) * 1000.0))
            interim_emit_to_publish_ms.append((ev.view_published_at - cap.emitted_at) * 1000.0)
            frame = frames_by_index[cap.frame_index]
            interim_pixel_cov_rows.append(_pixel_coverage_for_frame(ev.image, frame.gold))

    effective_capture_to_publish_ms = [
        (ev.view_published_at - ev.captured_at) * 1000.0
        for ev in distinct_visible
        if ev.captured_at is not None
    ]

    rejected_calls = [call for call in complete_calls if not call["accepted"]]
    rejections_by_reason = Counter(call["failure"] or "stale_or_rejected" for call in rejected_calls)

    return {
        "name": scenario.name,
        "description": scenario.description,
        "duration_s": round(duration_s, 4),
        "warmup_first_approved_ms": round(warmup_ms, 3),
        "funnel": {
            "source_slots": source_frames,
            "source_distinct_frames": source_distinct_count,
            "captured_frames": len(captures),
            "captured_distinct_frames": captured_distinct_count,
            "capture_dropped_distinct_frames": capture_dropped,
            "capture_drop_rate": round(capture_dropped / source_distinct_count, 4) if source_distinct_count else 0.0,
            "ocr_submitted_frames": len(requests),
            "complete_attempts": len(complete_calls),
            "rejected_scans": len(rejected_calls),
            "rejections_by_reason": dict(sorted(rejections_by_reason.items())),
            "approved_distinct_frames": len(distinct_approved),
            "approved_unique_source_frames": len(approved_source_ids),
            "interim_distinct_frames": len(distinct_interim),
            "interim_unique_source_frames": len(interim_source_ids),
            "interim_recomposed_same_source": interim_recomposed_same_source,
            "effective_distinct_published_frames": len(distinct_visible),
            "effective_unique_source_frames": len(visible_source_ids),
            "effective_visible_approved_frames": visible_approved_count,
            "effective_visible_interim_frames": visible_interim_count,
            "effective_interim_share": round(visible_interim_count / len(distinct_visible), 4) if distinct_visible else 0.0,
            "publish_dropped_vs_effective": publish_dropped_effective,
            "publish_drop_rate_effective": round(publish_dropped_effective / source_distinct_count, 4) if source_distinct_count else 0.0,
            "publish_dropped_vs_approved": publish_dropped_approved,
            "publish_drop_rate_approved": round(publish_dropped_approved / source_distinct_count, 4) if source_distinct_count else 0.0,
        },
        "fps": {
            "source_hz": round(source_frames / duration_s, 2),
            "source_distinct_fps": round(source_distinct_count / duration_s, 2),
            "captured_distinct_fps": round(captured_distinct_count / duration_s, 2),
            "approved_distinct_fps": round(len(distinct_approved) / duration_s, 2),
            "interim_distinct_fps": round(len(distinct_interim) / duration_s, 2),
            "effective_distinct_published_fps": round(len(distinct_visible) / duration_s, 2),
            "effective_unique_source_fps": round(len(visible_source_ids) / duration_s, 2),
        },
        "frames_breakdown": {
            "approved_by_mode": dict(sorted(approved_modes.items())),
            "approved_by_reason": dict(sorted(approved_reasons.items())),
            "interim_compose_attempts": len(interim_calls),
            "interim_compose_accepted": sum(1 for _, _, ok in interim_calls if ok),
            "interim_compose_accept_rate": (
                round(sum(1 for _, _, ok in interim_calls if ok) / len(interim_calls), 4) if interim_calls else 0.0
            ),
            "interim_compose_ms": distribution([ms for _, ms, _ in interim_calls]),
            "ocr_input_pixels": distribution(ocr_pixels_list),
            "reused_pixels": distribution(reused_pixels_list),
            "mask_count": distribution(mask_counts),
            "guarded_count": distribution(guarded_counts),
        },
        "freeze": {
            "longest_freeze_effective_ms": freeze_effective_ms,
            "longest_freeze_approved_ms": freeze_approved_ms,
            "gap_effective_ms": gap_effective,
            "gap_approved_ms": gap_approved,
        },
        "latency_ms": {
            "capture_to_publish_effective": distribution(effective_capture_to_publish_ms),
            "capture_to_publish_approved": distribution(stage_buckets.get("capture_to_view_publish_ms", [])),
            "capture_to_publish_interim": distribution(interim_capture_to_publish_ms),
            "interim_post_capture": distribution(interim_post_capture_ms),
            "source_emit_to_publish_approved": distribution(approved_emit_to_publish_ms),
            "source_emit_to_publish_interim": distribution(interim_emit_to_publish_ms),
            "stages_approved": {
                key: distribution(stage_buckets.get(key, []))
                for key in (
                    "capture_ms",
                    "queue_wait_ms",
                    "plan_ms",
                    "motion_ms",
                    "ipc_to_worker_ms",
                    "worker_total_ms",
                    "ocr_ms",
                    "context_ocr_ms",
                    "visual_ms",
                    "yolo_ms",
                    "ipc_from_worker_ms",
                    "complete_ms",
                    "detection_and_coverage_ms",
                    "detection_ms",
                    "field_ms",
                    "coverage_check_ms",
                    "mask_ms",
                    "seal_ms",
                    "publish_view_ms",
                    "total_approved_ms",
                )
            },
        },
        "mask_coverage": {
            "approved_mapped_frames": approved_mapped,
            "approved_pixel_coverage": _aggregate_pixel_coverage(approved_pixel_cov_rows),
            "approved_masks_by_origin": dict(sorted(approved_mask_origins.items())),
            "approved_masks_by_category": dict(sorted(approved_mask_categories.items())),
            "approved_ordinary_ink_masked_rate": (
                round(ordinary_masked_px / ordinary_total_px, 6) if ordinary_total_px else None
            ),
            "interim_mapped_frames": interim_mapped,
            "interim_pixel_coverage": _aggregate_pixel_coverage(interim_pixel_cov_rows),
        },
        "sample_labels": list(scenario.sample_catalog),
        "resources": {
            "cpu_pct_one_core": round(100.0 * cpu_seconds / duration_s, 1),
            "peak_rss_mib": round(peak_rss_mib, 1),
        },
    }


def _aggregate_overall(scenarios: dict[str, dict]) -> dict:
    if not scenarios:
        return {}
    total_duration = sum(item["duration_s"] for item in scenarios.values())
    total_source_distinct = sum(item["funnel"]["source_distinct_frames"] for item in scenarios.values())
    total_captured_distinct = sum(item["funnel"]["captured_distinct_frames"] for item in scenarios.values())
    total_approved = sum(item["funnel"]["approved_distinct_frames"] for item in scenarios.values())
    total_interim = sum(item["funnel"]["interim_distinct_frames"] for item in scenarios.values())
    total_effective = sum(item["funnel"]["effective_distinct_published_frames"] for item in scenarios.values())
    total_effective_unique_source = sum(item["funnel"]["effective_unique_source_frames"] for item in scenarios.values())
    total_rejected = sum(item["funnel"]["rejected_scans"] for item in scenarios.values())

    def sum_cov(key: str) -> dict:
        instances = sum(item["mask_coverage"][key]["gold_instances"] for item in scenarios.values())
        full = sum(item["mask_coverage"][key]["full"] for item in scenarios.values())
        partial = sum(item["mask_coverage"][key]["partial"] for item in scenarios.values())
        missed = sum(item["mask_coverage"][key]["missed"] for item in scenarios.values())
        leaked_px = sum(item["mask_coverage"][key]["leaked_pixels"] for item in scenarios.values())
        total_px = sum(item["mask_coverage"][key]["total_gold_pixels"] for item in scenarios.values())
        return {
            "gold_instances": instances,
            "full": full,
            "partial": partial,
            "missed": missed,
            "leaked_instances": partial + missed,
            "full_coverage_rate": round(full / instances, 6) if instances else None,
            "pixel_coverage_rate": round((total_px - leaked_px) / total_px, 6) if total_px else None,
            "leaked_pixels": leaked_px,
        }

    return {
        "total_duration_s": round(total_duration, 3),
        "source_distinct_frames": total_source_distinct,
        "captured_distinct_frames": total_captured_distinct,
        "capture_drop_rate": round(max(0, total_source_distinct - total_captured_distinct) / total_source_distinct, 4) if total_source_distinct else 0.0,
        "approved_distinct_frames": total_approved,
        "interim_distinct_frames": total_interim,
        "effective_distinct_published_frames": total_effective,
        "effective_unique_source_frames": total_effective_unique_source,
        "approved_distinct_fps": round(total_approved / total_duration, 2) if total_duration else 0.0,
        "effective_distinct_published_fps": round(total_effective / total_duration, 2) if total_duration else 0.0,
        "effective_unique_source_fps": round(total_effective_unique_source / total_duration, 2) if total_duration else 0.0,
        "rejected_scans": total_rejected,
        "worst_freeze_effective_ms": max(item["freeze"]["longest_freeze_effective_ms"] for item in scenarios.values()),
        "worst_freeze_approved_ms": max(item["freeze"]["longest_freeze_approved_ms"] for item in scenarios.values()),
        "approved_pixel_coverage": sum_cov("approved_pixel_coverage"),
        "interim_pixel_coverage": sum_cov("interim_pixel_coverage"),
    }


def _fmt_dist(dist: dict | None) -> str:
    if not dist:
        return "—"
    return f"{dist['p50']:.1f} / {dist['p95']:.1f} (max {dist['max']:.1f}, n={dist['n']})"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"%{value * 100:.1f}"


def render_markdown_report(results: dict, *, json_path: Path | None = None) -> str:
    env = results["environment"]
    overall = results["overall"]
    lines = [
        "# SensitiveScreenGuard Aşama 1 — 1080p 30Hz Sentetik Akış Ölçüm Raporu",
        "",
        f"> **Önemli Kapsam Notu:** {results['disclaimer']}",
        "",
        "## 1. Çalışma Ortamı ve Yapılandırma",
        "",
        f"- **Tarih (UTC):** `{results['generated_at_utc']}`",
        f"- **Çözünürlük ve Hız:** `{env['resolution'][0]}x{env['resolution'][1]}`, `{env['target_hz']} Hz`, senaryo başına `{env['seconds_per_scenario']} sn` (`{env['frames_per_scenario']}` kayıpsız BGR kare)",
        f"- **OCR Yolu:** istenen=`{env['ocr_requested']}`, etkin=`{env['ocr_active']}`, fallback=`{env['ocr_fallback']}`, GPU=`{env['gpu_name']}`",
        f"- **Yakalama & Plan:** backend=`{env['capture_backend']}` (sentetik DXcam sözleşmesi), regional=`{env['regional_enabled']}`, motion=`{env['motion_enabled']}`, visual=`{env['visual_enabled']}`, smart_fields=`{env['smart_fields_enabled']}`",
        f"- **Soğuk İlk Onay (GPU hazırlık + ilk 1080p kare):** `{env['cold_first_approved_ms']} ms`",
    ]
    if json_path is not None:
        lines.append(f"- **Ham JSON Çıktı:** `{json_path}`")

    lines.extend([
        "",
        "## 2. Mevcut Zamanlama Alanları Özeti (Kod İncelemesi)",
        "",
        "- `flow_benchmark.py`: Yalnızca `regional.scroll_preview` fonksiyonunu tek başına sentetik 1080p döngüde zamanlar; `CaptureSession`, `SafeFrameManager` ve `OcrWorker`/GPU OCR yolunu çalıştırmaz.",
        "- `stage15_evaluation.py`: Çevrimdışı 720p sahne doğruluğu (`OcrWorker` + `SafeFrameManager`) ölçer; 30Hz akış zamanlaması ve donma/kayıp metrikleri üretmez.",
        "- `stage15_summary.py`: Canlı JSONL akış günlüklerinden `input_distinct_fps`, `approved_distinct_fps`, `freeze_s`, `ocr_ms`, `worker_elapsed_ms`, `worker_delivery_ms` ve `mask_boxes` özetler.",
        "- `capture_session.py`: `CaptureRequest` (`captured_at`, `capture_done_at`), `SessionView` (`output`, `interim`, `capture_fps`, `distinct_fps`, `approved_fps`) ve `Rehearsal` zamanlarını taşır. Aşama 1 için üretim davranışını değiştirmeyen isteğe bağlı `on_publish` gözlem kancası eklendi.",
        "- `ocr_worker.py`: `Scan` (`started_at`, `finished_at`, `result.elapsed_ms`, `evidence_ms`, `visual.elapsed_ms`) ile işçi içi zamanları parent sürece QPC tabanlı `perf_counter` ile döndürür.",
        "- `safe_frame.py`: `PipelineTimes` (`capture_done`, `change_done`, `ocr_started`, `ocr_done`, `detection_done`, `masking_done`, `approved`) ve `SafeMetrics` (`total_ms`, `production_ms`, `ocr_ms`, `detection_ms`, `mask_ms`, `motion_ms`, `field_ms`, `context_ocr_ms`, `visual_ms`) alanlarını tutar. Kuyruk beklemesi ile planlama süresini ayırmak için `Plan.plan_ms` ve `SafeMetrics.plan_ms` eklendi.",
        "",
        "## 3. Senaryo Özeti (Kayıp, Farklı Yayın FPS, Ara/Tam Kare ve Donma)",
        "",
        "| Senaryo | Farklı Kaynak | Yakalama Kaybı | Farklı Yayın FPS (Benzersiz Kaynak / Etkin Çıktı / Tam / Ara) | Ara / Tam Kare | En Uzun Donma (Etkin / Tam) | Yakalama→Yayın p50/p95 (Etkin) | Yakalama→Yayın p50/p95 (Tam) | Reddedilen Tarama |",
        "| --- | ---: | ---: | --- | --- | --- | --- | --- | ---: |",
    ])

    for name, s in results["scenarios"].items():
        f = s["funnel"]
        fps = s["fps"]
        fr = s["freeze"]
        lat = s["latency_ms"]
        lines.append(
            f"| `{name}` | {f['source_distinct_frames']} ({fps['source_distinct_fps']} FPS) | "
            f"{f['capture_dropped_distinct_frames']} ({_fmt_pct(f['capture_drop_rate'])}) | "
            f"**{fps['effective_unique_source_fps']}** ({fps['effective_distinct_published_fps']}) / {fps['approved_distinct_fps']} / {fps['interim_distinct_fps']} | "
            f"{f['effective_visible_interim_frames']} ara (aynı kaynak yeniden bileşim={f['interim_recomposed_same_source']}) / "
            f"{f['effective_visible_approved_frames']} tam (toplam tam onay={f['approved_distinct_frames']}) | "
            f"**{fr['longest_freeze_effective_ms']:.0f} ms** / {fr['longest_freeze_approved_ms']:.0f} ms | "
            f"{_fmt_dist(lat['capture_to_publish_effective'])} | "
            f"{_fmt_dist(lat['capture_to_publish_approved'])} | "
            f"{f['rejected_scans']} |"
        )

    lines.extend([
        "",
        f"**Genel Toplam ({overall.get('total_duration_s')} sn):** "
        f"farklı kaynak={overall.get('source_distinct_frames')}, "
        f"yakalanan farklı={overall.get('captured_distinct_frames')} (kayıp {_fmt_pct(overall.get('capture_drop_rate'))}), "
        f"benzersiz kaynak yayın={overall.get('effective_unique_source_frames')} (**{overall.get('effective_unique_source_fps')} FPS**), "
        f"etkin farklı çıktı={overall.get('effective_distinct_published_frames')} ({overall.get('effective_distinct_published_fps')} FPS), "
        f"tam onaylı farklı={overall.get('approved_distinct_frames')} (**{overall.get('approved_distinct_fps')} FPS**), "
        f"ara kare={overall.get('interim_distinct_frames')}, "
        f"en uzun donma etkin=`{overall.get('worst_freeze_effective_ms')} ms` / tam=`{overall.get('worst_freeze_approved_ms')} ms`, "
        f"ret={overall.get('rejected_scans')}.",
        "",
        "## 4. Aşama Bazlı Gecikme Dağılımı — Tam Onaylı Kareler (ms, p50 / p95)",
        "",
        "| Senaryo | Yakalama | Kuyruk Bekleme | Plan (`motion`) | IPC→İşçi | İşçi (`OCR`) | IPC←İşçi | Onay/Maske (`tespit`/`kapsam`/`maske`) | Yayın | Ara Kare Üretimi (`scroll_preview`) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])

    for name, s in results["scenarios"].items():
        st = s["latency_ms"]["stages_approved"]
        fb = s["frames_breakdown"]
        lines.append(
            f"| `{name}` | "
            f"{_fmt_dist(st['capture_ms'])} | "
            f"{_fmt_dist(st['queue_wait_ms'])} | "
            f"{_fmt_dist(st['plan_ms'])} (motion: {_fmt_dist(st['motion_ms'])}) | "
            f"{_fmt_dist(st['ipc_to_worker_ms'])} | "
            f"{_fmt_dist(st['worker_total_ms'])} (OCR: {_fmt_dist(st['ocr_ms'])}) | "
            f"{_fmt_dist(st['ipc_from_worker_ms'])} | "
            f"{_fmt_dist(st['complete_ms'])} (d={st['detection_ms']['p50'] if st['detection_ms'] else '—'} / c={st['coverage_check_ms']['p50'] if st['coverage_check_ms'] else '—'} / m={st['mask_ms']['p50'] if st['mask_ms'] else '—'}) | "
            f"{_fmt_dist(st['publish_view_ms'])} | "
            f"{_fmt_dist(fb['interim_compose_ms'])} (kabul {fb['interim_compose_accepted']}/{fb['interim_compose_attempts']}) |"
        )

    lines.extend([
        "",
        "## 5. Planlama Modu, OCR Girdi Pikseli ve Kaynak Kullanımı",
        "",
        "| Senaryo | Onay Modları | Plan Nedenleri | OCR Girdi Pikseli (p50/p95) | CPU (tek çekirdek %) | Tepe RSS (MiB) |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ])
    for name, s in results["scenarios"].items():
        fb = s["frames_breakdown"]
        res = s["resources"]
        lines.append(
            f"| `{name}` | `{fb['approved_by_mode']}` | `{fb['approved_by_reason']}` | "
            f"{_fmt_dist(fb['ocr_input_pixels'])} | {res['cpu_pct_one_core']}% | {res['peak_rss_mib']} |"
        )

    lines.extend([
        "",
        "## 6. Mask Coverage (Piksel ve Geometri) & Örnek Etiketleri",
        "",
        "| Senaryo | Tam Kare Kapsama (Tam / Kısmi / Kaçan) | Tam Kare Piksel Kapsama | Ara Kare Kapsama (Tam / Kısmi / Kaçan) | Ara Kare Piksel Kapsama | Normal Metin Maske Oranı | Maske Kaynakları |",
        "| --- | --- | ---: | --- | ---: | ---: | --- |",
    ])
    for name, s in results["scenarios"].items():
        mc = s["mask_coverage"]
        ap = mc["approved_pixel_coverage"]
        ip = mc["interim_pixel_coverage"]
        lines.append(
            f"| `{name}` | {ap['full']} / {ap['partial']} / {ap['missed']} (n={ap['gold_instances']}, sızan px={ap['leaked_pixels']}) | "
            f"{_fmt_pct(ap['pixel_coverage_rate'])} | "
            f"{ip['full']} / {ip['partial']} / {ip['missed']} (n={ip['gold_instances']}, sızan px={ip['leaked_pixels']}) | "
            f"{_fmt_pct(ip['pixel_coverage_rate'])} | "
            f"{_fmt_pct(mc['approved_ordinary_ink_masked_rate'])} | "
            f"`{mc['approved_masks_by_origin']}` |"
        )

    lines.extend(["", "### Örnek Etiket Kataloğu (Sentetik, Gerçek Veri İçermez)", ""])
    for name, s in results["scenarios"].items():
        lines.append(f"#### `{name}` — {s['description']}")
        lines.append("")
        lines.append("| Örnek Etiketi (`sample_id`) | Kategori | Durum | Önek | Görünür Kare Sayısı | Kare Aralığı |")
        lines.append("| --- | --- | --- | --- | ---: | --- |")
        for item in s["sample_labels"]:
            span = f"{item['first_frame']}..{item['last_frame']}" if item["first_frame"] is not None else "—"
            lines.append(
                f"| `{item['sample_id']}` | `{item['category']}` | `{item['status']}` | "
                f"`{item['synthetic_label_prefix']}` | {item['visible_frames']} | {span} |"
            )
        lines.append("")

    sc = results["scenarios"]
    scroll_s = sc.get("scroll")
    typing_s = sc.get("typing")
    move_s = sc.get("window_move")
    tab_s = sc.get("tab_switch")

    def _p50(dist: dict | None) -> str:
        return f"{dist['p50']:.1f} ms" if dist else "—"

    def _p95(dist: dict | None) -> str:
        return f"{dist['p95']:.1f} ms" if dist else "—"

    scroll_interim = scroll_s["frames_breakdown"]["interim_compose_ms"] if scroll_s else None
    move_interim = move_s["frames_breakdown"]["interim_compose_ms"] if move_s else None
    scroll_pub = scroll_s["latency_ms"]["stages_approved"]["publish_view_ms"] if scroll_s else None
    typing_pub = typing_s["latency_ms"]["stages_approved"]["publish_view_ms"] if typing_s else None
    typing_recomp = typing_s["funnel"]["interim_recomposed_same_source"] if typing_s else 0
    scroll_ocr = scroll_s["latency_ms"]["stages_approved"]["ocr_ms"] if scroll_s else None
    typing_ocr = typing_s["latency_ms"]["stages_approved"]["ocr_ms"] if typing_s else None
    tab_ocr = tab_s["latency_ms"]["stages_approved"]["ocr_ms"] if tab_s else None
    move_cov = move_s["latency_ms"]["stages_approved"]["coverage_check_ms"] if move_s else None
    scroll_drop = _fmt_pct(scroll_s["funnel"]["capture_drop_rate"]) if scroll_s else "—"
    move_drop = _fmt_pct(move_s["funnel"]["capture_drop_rate"]) if move_s else "—"

    lines.extend([
        "## 7. Darboğaz Özeti ve İlk Optimizasyon Önerisi",
        "",
        f"- **Ana Darboğaz 1 — Yakalama Döngüsünde Senkron `scroll_preview` Maliyeti:** "
        f"`SafeFrameManager.interim_output` (`regional.scroll_preview`) yakalama iş parçacığında senkron çalışır. "
        f"`scroll` içinde p50={_p50(scroll_interim)} / p95={_p95(scroll_interim)}, "
        f"`window_move` içinde p50={_p50(move_interim)} / p95={_p95(move_interim)} sürmekte; "
        f"bu maliyet 33,3 ms'lik 30Hz çerçeve bütçesini aşarak yakalama kaybına (`scroll` {scroll_drop}, `window_move` {move_drop}) "
        f"ve yeni onaylı karelerin yayınında ek gecikmeye (`scroll` Yayın p50={_p50(scroll_pub)}, `typing` Yayın p50={_p50(typing_pub)}, "
        f"aynı kaynak yeniden bileşim={typing_recomp}) yol açmaktadır.",
        f"- **Ana Darboğaz 2 — Tam 1080p OCR ve Hareket/Kapsam Maliyeti:** "
        f"Tam 1080p GPU OCR `tab_switch` içinde p50={_p50(tab_ocr)}, `scroll` içinde p50={_p50(scroll_ocr)} iken "
        f"bölgesel OCR (`typing`) p50={_p50(typing_ocr)} düzeyindedir. "
        f"`window_move` senaryosunda kapsam/koruma doğrulaması (`coverage_check_ms`) p50={_p50(move_cov)} oluşturmuştur.",
        "- **İlk Önerilen Optimizasyon (Aşama 2 Adayı — Onay Kuralları Değişmeden):** "
        "1) `CaptureSession._run()` içinde yeni onaylı kareyi `interim_output` çağrısından önce yayınlayıp `latest` değişmediğinde "
        "aynı kaynak kare için gereksiz `scroll_preview` yeniden bileşimini kaldırmak. "
        "2) `scroll_preview` bileşimini yakalama/poll döngüsünü kilitlemeyecek şekilde ayırmak veya 1080p `pixel_changes` + 33x33 erozyon "
        "yolunu güvenlik değişmezlerini koruyarak hızlandırmak; böylece yakalama kaybı ve IPC dönüş gecikmesi düşerek hareketli kaydırmada "
        "bölgesel `motion` planının devreye girmesi kolaylaşacaktır.",
        "",
    ])

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", choices=ALL_SCENARIOS, default=list(ALL_SCENARIOS))
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument("--hz", type=float, default=DEFAULT_HZ)
    parser.add_argument("--device", choices=("gpu", "cpu", "rapid"), default="gpu")
    parser.add_argument("--yolo", action="store_true")
    parser.add_argument("--ocr-scale", type=float, default=1.0)
    parser.add_argument("--no-regional", action="store_true")
    parser.add_argument("--no-motion", action="store_true")
    parser.add_argument("--smart-fields", action="store_true")
    default_temp = Path(tempfile.gettempdir())
    parser.add_argument("--json", type=Path, default=default_temp / "sgi_stage1_1080p_results.json")
    parser.add_argument("--report", type=Path, default=default_temp / "sgi_stage1_1080p_report.md")
    args = parser.parse_args(argv)

    results = run_benchmark(
        scenarios=args.scenarios,
        seconds=args.seconds,
        target_hz=args.hz,
        ocr_device=args.device,
        ocr_scale=args.ocr_scale,
        visual=False,
        yolo=args.yolo,
        regional=not args.no_regional,
        motion=not args.no_motion,
        smart_fields=args.smart_fields,
    )

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = render_markdown_report(results, json_path=args.json)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")

    print(f"JSON: {args.json}")
    print(f"Report: {args.report}")
    print(json.dumps(results["overall"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
