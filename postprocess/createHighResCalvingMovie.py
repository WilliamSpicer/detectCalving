#!/usr/bin/env python3
"""
High-resolution glacier calving timelapse generator with chunked drawbox markers and accurate ASS timestamps.
Squares for calving events are overlaid on event frames and BEFORE/AFTER frames.
Every frame gets the exact timestamp text from the original ASS file.
"""

import csv
import subprocess
from pathlib import Path
from typing import List, Dict, Optional
from PIL import Image
import re

# ===============================
CSV_FILE = Path("../manualReview/output_manualReview/calving_event_summary_reviewed.csv")
FILELIST_FILE = Path("../preprocess/output/filelist_clean.txt")
ORIGINAL_ASS = Path("../preprocess/timestamps.ass")
IMAGES_ROOT = Path("../../") ## UPDATE THIS BEFORE RUNNING!!!!!!!
OUTPUT_DIR = Path("./output")
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_FILE = Path("./output/calving_events_highres.mp4")

FPS = 3
BEFORE = 1
AFTER = 2
ENCODER = "h264_videotoolbox"
BITRATE = "20M"
SQUARE_SIZE = 25
CHUNK_SIZE = 500
# ===============================

def load_events(csv_file: Path) -> List[Dict]:
    events = []
    with open(csv_file, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['calving_style'] != 'false_positive':
                row['frame'] = int(row['frame'])
                try:
                    row['refined_x'] = float(row.get('refined_x', ''))
                    row['refined_y'] = float(row.get('refined_y', ''))
                except (ValueError, TypeError):
                    row['refined_x'] = None
                    row['refined_y'] = None
                events.append(row)
    return events

def load_filelist(filelist_file: Path) -> List[str]:
    with open(filelist_file) as f:
        return [line.strip() for line in f if line.strip()]

def collect_context_indices(indices: List[int], before: int, after: int, total: int) -> List[int]:
    seq = []
    for idx in indices:
        start = max(0, idx - before)
        end = min(total - 1, idx + after)
        seq.extend(range(start, end + 1))
    return seq

def deduplicate(seq: List[int]) -> List[int]:
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def write_ffmpeg_manifest(image_paths: List[Path], manifest_file: Path) -> None:
    with open(manifest_file, 'w') as mf:
        for p in image_paths:
            mf.write(f"file '{p.as_posix()}'\n")

# ----------------------------
# ASS timestamp helpers
# ----------------------------
def ass_time_to_seconds(ass_time: str) -> float:
    """Convert ASS timestamp 'H:MM:SS.cs' to seconds."""
    try:
        h, m, s = ass_time.split(':')
        return int(h) * 3600 + int(m) * 60 + float(s)
    except Exception as e:
        print(f"Error parsing timestamp '{ass_time}': {e}")
        return 0.0

def parse_ass_dialogues_with_times(ass_file: Path) -> List[Dict]:
    dialogues = []
    with open(ass_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip().startswith('Dialogue:'):
                parts = line.strip().split(',', 9)
                if len(parts) == 10:
                    start = ass_time_to_seconds(parts[1])
                    end = ass_time_to_seconds(parts[2])
                    text = parts[9]
                    dialogues.append({'start': start, 'end': end, 'text': text})
    return dialogues

# ----------------------------
# Drawbox / overlay filters
# ----------------------------
def build_drawbox_filter(events, frame_indices, fps, image_paths, before=1, after=2, square_size=30):
    filters = []
    for i, frame_idx in enumerate(frame_indices):
        frame_events = [ev for ev in events if ev.get('refined_x') is not None and ev.get('refined_y') is not None
                        and ev['frame'] - before <= frame_idx <= ev['frame'] + after]
        if not frame_events:
            continue

        img_path = image_paths[i]
        with Image.open(img_path) as img:
            iw, ih = img.size
        scale = min(1920 / iw, 1080 / ih)
        iw_scaled = iw * scale
        ih_scaled = ih * scale
        pad_x = (1920 - iw_scaled) / 2
        pad_y = (1080 - ih_scaled) / 2

        start_time = i / fps
        end_time = (i + 1) / fps

        for ev in frame_events:
            orig_x = (ev['refined_x'] - pad_x) / scale
            orig_y = (ev['refined_y'] - pad_y) / scale
            filters.append(
                f"drawbox=x={orig_x-square_size/2}:y={orig_y-square_size/2}:w={square_size}:h={square_size}:"
                f"color=red@0.7:t=3:enable='between(t,{start_time},{end_time})'"
            )
    return ','.join(filters) if filters else None

# ----------------------------
# Chunk processing
# ----------------------------
def process_chunk(chunk_idx, chunk_frame_indices, image_paths_chunk, events, fps, encoder, bitrate, output_prefix, ass_file: Optional[Path], global_start_idx: int):
    manifest_file = Path(f"{output_prefix}_chunk_{chunk_idx}.txt")
    chunk_output = Path(f"{output_prefix}_chunk_{chunk_idx}.mp4")
    write_ffmpeg_manifest(image_paths_chunk, manifest_file)

    # Drawboxes
    filter_str = build_drawbox_filter(events, chunk_frame_indices, fps, image_paths_chunk, BEFORE, AFTER, SQUARE_SIZE)

    # Generate ASS subtitles for this chunk
    chunk_ass_file = None
    if ass_file:
        dialogues = parse_ass_dialogues_with_times(ass_file)
        header = []
        with open(ass_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip().startswith('Dialogue:'):
                    header.append(line)
        chunk_ass_lines = []
        for i, frame_idx in enumerate(chunk_frame_indices):
            text = dialogues[frame_idx]['text'] if frame_idx < len(dialogues) else ''
            # KEY FIX: Use local chunk time instead of global time
            start_sec = i / fps  # Start from 0 for each chunk
            end_sec = (i + 1) / fps
            start_time = f"{int(start_sec//3600)}:{int((start_sec%3600)//60):02d}:{start_sec%60:05.2f}"
            end_time = f"{int(end_sec//3600)}:{int((end_sec%3600)//60):02d}:{end_sec%60:05.2f}"
            chunk_ass_lines.append(f"Dialogue: 0,{start_time},{end_time},Default,,0,0,0,,{text}\n")
        chunk_ass_file = Path(f"{output_prefix}_chunk_{chunk_idx}.ass")
        with open(chunk_ass_file, 'w', encoding='utf-8') as f:
            f.writelines(header)
            f.writelines(chunk_ass_lines)

        if filter_str:
            filter_str = f"subtitles={chunk_ass_file},{filter_str}"
        else:
            filter_str = f"subtitles={chunk_ass_file}"

    # Build ffmpeg command
    cmd = [
        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-safe', '0',
        '-f', 'concat', '-r', str(fps), '-i', str(manifest_file),
    ]
    if encoder == 'h264_videotoolbox':
        cmd += ['-c:v', 'h264_videotoolbox', '-b:v', bitrate, '-allow_sw', '1', '-pix_fmt', 'nv12']
    elif encoder == 'libx264':
        cmd += ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '23', '-pix_fmt', 'yuv420p']
    elif encoder == 'prores_ks':
        cmd += ['-c:v', 'prores_ks', '-profile:v', '3']

    if filter_str:
        cmd += ['-vf', filter_str]

    cmd += ['-movflags', '+faststart', str(chunk_output)]
    subprocess.run(cmd, check=True)
    manifest_file.unlink()
    
    # Clean up chunk ASS file
    if chunk_ass_file and chunk_ass_file.exists():
        chunk_ass_file.unlink()
    
    return chunk_output

# ----------------------------
# Main
# ----------------------------
def main():
    print("Loading events...")
    events = load_events(CSV_FILE)

    print("Loading filelist...")
    filelist = load_filelist(FILELIST_FILE)
    total = len(filelist)

    event_indices = [e['frame'] for e in events]
    seq_indices = collect_context_indices(event_indices, BEFORE, AFTER, total)
    seq_indices = deduplicate(seq_indices)

    print(f"Total frames to process: {len(seq_indices)}")
    image_paths = [IMAGES_ROOT / filelist[i] for i in seq_indices]

    # Split into chunks
    chunks = [seq_indices[i:i + CHUNK_SIZE] for i in range(0, len(seq_indices), CHUNK_SIZE)]
    chunk_image_paths = [image_paths[i:i + CHUNK_SIZE] for i in range(0, len(image_paths), CHUNK_SIZE)]

    chunk_files = []
    global_idx = 0  # Track global frame index for timestamps

    for idx, (chunk_frames, chunk_paths) in enumerate(zip(chunks, chunk_image_paths)):
        chunk_file = process_chunk(
            chunk_idx=idx,
            chunk_frame_indices=chunk_frames,
            image_paths_chunk=chunk_paths,
            events=events,
            fps=FPS,
            encoder=ENCODER,
            bitrate=BITRATE,
            output_prefix='chunk',
            ass_file=ORIGINAL_ASS,
            global_start_idx=global_idx
        )
        chunk_files.append(chunk_file)
        global_idx += len(chunk_frames)

    # Concatenate chunk videos
    concat_manifest = Path('chunks_concat.txt')
    with open(concat_manifest, 'w') as f:
        for cf in chunk_files:
            f.write(f"file '{cf.as_posix()}'\n")

    print("Concatenating chunk videos into final output...")
    cmd_concat = [
        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-safe', '0',
        '-f', 'concat', '-i', str(concat_manifest), '-c', 'copy', str(OUTPUT_FILE)
    ]
    subprocess.run(cmd_concat, check=True)

    # Clean up temporary chunk files and manifest
    for cf in chunk_files:
        if cf.exists():
            cf.unlink()
    concat_manifest.unlink()

    print("Done! Timelapse saved to", OUTPUT_FILE)


if __name__ == '__main__':
    main()
