"""End-to-end two-phase and single-phase batch orchestration with idempotency."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

from change_voice.config import PipelineConfig, resolve_project_path
from change_voice.media import (
    MediaError,
    extract_audio,
    mux_copy_video,
    mux_with_content_freeze,
    probe_media,
)
from change_voice.mix import assemble_voice_track, mix_tracks
from change_voice.normalize import TextNormalizer, load_normalizer
from change_voice.paths import (
    VideoPaths,
    WorkspaceLayout,
    load_state,
    save_state,
    sha256_file,
    sha256_json,
)
from change_voice.report import CueReport, VideoReport, load_report, write_dub_srt, write_report
from change_voice.segment import read_srt, segment_words, write_srt
from change_voice.separate import separate_stems
from change_voice.stretch import time_stretch_clip
from change_voice.synth import Synthesizer
from change_voice.timing import plan_timeline
from change_voice.transcribe import Transcriber, save_words

RunMode = Literal["transcribe", "dub", "run"]


def _transcribe_signature(video_hash: str, cfg: PipelineConfig) -> str:
    return sha256_json(
        {
            "video_hash": video_hash,
            "asr": asdict(cfg.asr),
            "segment": asdict(cfg.segment),
            "keep_bg": cfg.keep_bg,
            "separate": asdict(cfg.separate),
        }
    )


def _dub_signature(
    video_hash: str,
    srt_hash: str,
    dict_hash: str,
    ref_hash: str | None,
    cfg: PipelineConfig,
) -> str:
    return sha256_json(
        {
            "video_hash": video_hash,
            "srt_hash": srt_hash,
            "dict_hash": dict_hash,
            "ref_hash": ref_hash,
            "tts": asdict(cfg.tts),
            "timing": asdict(cfg.timing),
            "mix": asdict(cfg.mix),
            "video": asdict(cfg.video),
            "keep_bg": cfg.keep_bg,
        }
    )


def transcribe_video(
    vpaths: VideoPaths,
    cfg: PipelineConfig,
    transcriber: Transcriber,
    force: bool = False,
) -> VideoReport:
    """Phase 1: extract audio, optionally separate background, run ASR, write transcript.srt."""
    vpaths.ensure_dirs()
    timings: dict[str, float] = {}
    state = load_state(vpaths.state_json)

    info = probe_media(vpaths.video_path)
    if not info.has_audio:
        raise MediaError(f"Video has no audio stream: {vpaths.video_path.name}")

    video_hash = sha256_file(vpaths.video_path)
    sig = _transcribe_signature(video_hash, cfg)
    if (
        not force
        and state.get("transcribe_sig") == sig
        and vpaths.transcript_srt.exists()
        and (not cfg.keep_bg or vpaths.no_vocals_wav.exists())
    ):
        cues = read_srt(vpaths.transcript_srt)
        return VideoReport(
            stem=vpaths.stem,
            status="transcribed",
            voice=cfg.tts.voice,
            n_cues=len(cues),
            duration_in=round(info.duration_s, 3),
            skipped=True,
        )

    t0 = time.perf_counter()
    extract_audio(vpaths.video_path, vpaths.audio_16k, vpaths.audio_48k)
    timings["extract"] = round(time.perf_counter() - t0, 2)

    asr_input = vpaths.audio_16k
    if cfg.keep_bg:
        t_sep = time.perf_counter()
        separate_stems(
            vpaths.audio_48k,
            vpaths.vocals_wav,
            vpaths.no_vocals_wav,
            cfg.separate,
            device=cfg.device,
        )
        timings["separate"] = round(time.perf_counter() - t_sep, 2)
        if cfg.asr.asr_on_vocals and vpaths.vocals_wav.exists():
            asr_input = vpaths.vocals_wav

    t_asr = time.perf_counter()
    words = transcriber.transcribe(asr_input)
    save_words(words, vpaths.words_json)
    cues = segment_words(words, cfg.segment)
    write_srt(cues, vpaths.transcript_srt)
    timings["asr"] = round(time.perf_counter() - t_asr, 2)

    state["video_hash"] = video_hash
    state["transcribe_sig"] = sig
    state["duration_in"] = round(info.duration_s, 4)
    save_state(vpaths.state_json, state)

    return VideoReport(
        stem=vpaths.stem,
        status="transcribed",
        voice=cfg.tts.voice,
        n_cues=len(cues),
        duration_in=round(info.duration_s, 3),
        timings_s=timings,
    )


def dub_video(
    vpaths: VideoPaths,
    cfg: PipelineConfig,
    synthesizer: Synthesizer,
    normalizer: TextNormalizer,
    dict_hash: str,
    ref_audio: Path | None = None,
    force: bool = False,
) -> VideoReport:
    """Phase 2: normalize SRT, synthesize cached clips, align, stretch, mix, mux, report."""
    vpaths.ensure_dirs()
    if not vpaths.transcript_srt.exists():
        raise FileNotFoundError(
            f"Missing transcript.srt for '{vpaths.stem}'. Run 'change-voice transcribe' first."
        )

    timings: dict[str, float] = {}
    state = load_state(vpaths.state_json)
    info = probe_media(vpaths.video_path)
    video_hash = state.get("video_hash") or sha256_file(vpaths.video_path)
    srt_hash = sha256_file(vpaths.transcript_srt)
    ref_hash = sha256_file(ref_audio) if ref_audio is not None and ref_audio.exists() else None
    dub_sig = _dub_signature(video_hash, srt_hash, dict_hash, ref_hash, cfg)

    if (
        not force
        and state.get("dub_sig") == dub_sig
        and vpaths.output_video.exists()
        and vpaths.output_report.exists()
    ):
        existing = load_report(vpaths.output_report)
        if existing is not None:
            existing.skipped = True
            return existing

    if cfg.keep_bg and not vpaths.no_vocals_wav.exists():
        if not vpaths.audio_48k.exists():
            extract_audio(vpaths.video_path, vpaths.audio_16k, vpaths.audio_48k)
        t_sep = time.perf_counter()
        separate_stems(
            vpaths.audio_48k,
            vpaths.vocals_wav,
            vpaths.no_vocals_wav,
            cfg.separate,
            device=cfg.device,
        )
        timings["separate"] = round(time.perf_counter() - t_sep, 2)

    cues = read_srt(vpaths.transcript_srt)
    if not cues:
        raise ValueError(f"Transcript SRT has no cues: {vpaths.transcript_srt}")

    tts_texts = [normalizer.normalize(c.text) for c in cues]
    vpaths.tts_text_json.write_text(
        json.dumps(
            [
                {"i": c.index, "orig": c.text, "tts": t}
                for c, t in zip(cues, tts_texts, strict=True)
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    t_tts = time.perf_counter()
    clip_results = synthesizer.synthesize_cues(
        cues=cues,
        tts_texts=tts_texts,
        vpaths=vpaths,
        ref_audio=ref_audio,
        force=force,
    )
    timings["tts"] = round(time.perf_counter() - t_tts, 2)

    sr = clip_results[0].sample_rate if clip_results else cfg.mix.sample_rate
    raw_durations = [c.audio.size / float(sr) for c in clip_results]
    plan = plan_timeline(cues, raw_durations, info.duration_s, cfg.timing)

    t_mix = time.perf_counter()
    stretched_clips: list[np.ndarray] = []
    for clip_res, pl in zip(clip_results, plan.placements, strict=True):
        if pl.ratio > 1.001:
            stretched_clips.append(time_stretch_clip(clip_res.audio, sr, pl.ratio))
        else:
            stretched_clips.append(clip_res.audio)

    voice_track = assemble_voice_track(
        stretched_clips, plan.placements, sr, min_duration_s=info.duration_s
    )
    sf.write(str(vpaths.voice_track_wav), voice_track, sr, subtype="PCM_16")

    actual_voice_end = max(
        (
            pl.placed_start + clip.size / float(sr)
            for pl, clip in zip(plan.placements, stretched_clips, strict=True)
        ),
        default=0.0,
    )
    overflow_s = max(0.0, actual_voice_end - info.duration_s)

    voice_label = ref_audio.stem if ref_audio is not None else cfg.tts.voice
    cue_reports = [
        CueReport(
            i=c.index,
            start=c.start,
            end=c.end,
            placed=pl.placed_start,
            placed_end=pl.placed_end,
            raw_dur=pl.raw_duration,
            ratio=pl.ratio,
            shift_s=pl.shift_s,
            cached=cr.cached,
            retries=cr.retries,
            text=c.text,
            tts_text=t,
        )
        for c, pl, cr, t in zip(cues, plan.placements, clip_results, tts_texts, strict=True)
    ]
    total_retries = sum(cr.retries for cr in clip_results)

    if overflow_s > cfg.video.freeze_max_s:
        report = VideoReport(
            stem=vpaths.stem,
            status="error_overflow",
            voice=voice_label,
            n_cues=len(cues),
            duration_in=round(info.duration_s, 3),
            duration_out=round(info.duration_s, 3),
            stretched=plan.stretched_count,
            max_ratio=plan.max_ratio,
            shifted=plan.shifted_count,
            max_shift_s=plan.max_shift_s,
            freeze_s=0.0,
            retries=total_retries,
            error=(
                f"Voice overflows video by {overflow_s:.2f}s, exceeding "
                f"freeze_max_s={cfg.video.freeze_max_s:.2f}s."
            ),
            cues=cue_reports,
            timings_s=timings,
        )
        write_report(report, vpaths.output_report)
        return report

    no_vocals = vpaths.no_vocals_wav if cfg.keep_bg and vpaths.no_vocals_wav.exists() else None
    mixed = mix_tracks(voice_track, plan.placements, sr, cfg.mix, no_vocals_path=no_vocals)
    sf.write(str(vpaths.mixed_wav), mixed, sr, subtype="PCM_16")
    timings["mix"] = round(time.perf_counter() - t_mix, 2)

    t_mux = time.perf_counter()
    freeze_s = 0.0
    if overflow_s > 0.02:
        freeze_s = round(overflow_s, 3)
        freeze_at_s = cues[-1].end
        mux_with_content_freeze(
            video_path=vpaths.video_path,
            audio_path=vpaths.mixed_wav,
            output_path=vpaths.output_video,
            freeze_at_s=freeze_at_s,
            freeze_duration_s=freeze_s,
            video_duration_s=info.duration_s,
            cfg=cfg.video,
        )
    else:
        mux_copy_video(vpaths.video_path, vpaths.mixed_wav, vpaths.output_video, cfg.video)
    timings["mux"] = round(time.perf_counter() - t_mux, 2)

    needs_review = plan.needs_review or freeze_s > 0.0
    status = "needs_review" if needs_review else "ok"
    report = VideoReport(
        stem=vpaths.stem,
        status=status,
        voice=voice_label,
        n_cues=len(cues),
        duration_in=round(info.duration_s, 3),
        duration_out=round(info.duration_s + freeze_s, 3),
        stretched=plan.stretched_count,
        max_ratio=plan.max_ratio,
        shifted=plan.shifted_count,
        max_shift_s=plan.max_shift_s,
        freeze_s=freeze_s,
        retries=total_retries,
        cues=cue_reports,
        timings_s=timings,
    )
    write_dub_srt(cues, plan.placements, vpaths.output_dub_srt)
    write_report(report, vpaths.output_report)

    state["video_hash"] = video_hash
    state["dub_sig"] = dub_sig
    save_state(vpaths.state_json, state)
    return report


def run_batch(
    layout: WorkspaceLayout,
    cfg: PipelineConfig,
    mode: RunMode = "run",
    only: str | None = None,
    force: bool = False,
) -> list[VideoReport]:
    """Process all videos in layout.input_dir without aborting the batch on single-video errors."""
    layout.ensure_dirs()
    videos = layout.list_videos(only=only)
    if not videos:
        return []

    transcriber = Transcriber(cfg.asr, device=cfg.device) if mode in ("transcribe", "run") else None
    synthesizer = Synthesizer(cfg.tts, device=cfg.device) if mode in ("dub", "run") else None

    dict_path = resolve_project_path(cfg.normalize.dict_path, base_dir=layout.root)
    normalizer = load_normalizer(dict_path)
    dict_hash = sha256_file(dict_path) if dict_path.exists() else "empty"

    ref_audio: Path | None = None
    if cfg.tts.ref_audio:
        candidate = Path(cfg.tts.ref_audio)
        ref_audio = candidate if candidate.is_absolute() else (layout.root / candidate)

    reports: list[VideoReport] = []
    try:
        for video_path in videos:
            vpaths = layout.video_paths(video_path)
            try:
                if mode == "transcribe":
                    assert transcriber is not None
                    rep = transcribe_video(vpaths, cfg, transcriber, force=force)
                elif mode == "dub":
                    assert synthesizer is not None
                    rep = dub_video(
                        vpaths,
                        cfg,
                        synthesizer,
                        normalizer,
                        dict_hash,
                        ref_audio=ref_audio,
                        force=force,
                    )
                else:
                    assert transcriber is not None and synthesizer is not None
                    transcribe_video(vpaths, cfg, transcriber, force=force)
                    rep = dub_video(
                        vpaths,
                        cfg,
                        synthesizer,
                        normalizer,
                        dict_hash,
                        ref_audio=ref_audio,
                        force=force,
                    )
            except Exception as exc:  # noqa: BLE001
                rep = VideoReport(
                    stem=vpaths.stem,
                    status="error",
                    voice=cfg.tts.voice,
                    error=f"{type(exc).__name__}: {exc}",
                )
                write_report(rep, vpaths.output_report)
            reports.append(rep)
    finally:
        if synthesizer is not None:
            synthesizer.close()

    return reports
