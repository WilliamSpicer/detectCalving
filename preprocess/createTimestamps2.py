#!/usr/bin/env python3
# Script to generate timestamps and create a timelapse animation from ./downscaledImages
# Timestamp! This file takes the DateTimeOriginal timestamp (local time UTC+2) and then subtracts 1 hour (UTC+1) - for some reason?
# To check original file timestamp: exiftool -DateTimeOriginal IMG_4950.JPG

import sys
import shlex
import subprocess
from pathlib import Path
from datetime import datetime, timedelta

FILELIST = "./output/filelist.txt"         # original list of all image paths
ASS_OUT = "./output/timestamps.ass"        # final ASS subtitle file
TXT_OUT = "./output/timestamps.txt"
VIDEO_OUT = "./output/timelapse_with_timestamps.mp4"
DOWNSCALED_DIR = Path("../../downscaledImages")  # check against downscaleImages.sh
FPS = 10                          # frames per second
BATCH = 3000                      # number of images per exiftool call
VIDEO_HEIGHT = 1080
FONT_SIZE = VIDEO_HEIGHT // 20
MARGIN_V = VIDEO_HEIGHT // 20

def ass_time(t: timedelta) -> str:
    total_ms = int(t.total_seconds() * 1000)
    h = total_ms // 3600000
    m = (total_ms % 3600000) // 60000
    s = (total_ms % 60000) // 1000
    cs = (total_ms % 1000) // 10
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

def main():
    if not Path(FILELIST).exists():
        print(f"ERROR {FILELIST} not found", file=sys.stderr)
        sys.exit(1)
    # Only keep real, non-empty, non-hidden downscaled frames.
    # Zero-byte files (failed/corrupted conversions) are skipped here.
    all_downscaled = sorted(
        f for f in DOWNSCALED_DIR.glob("*.jpg")
        if not f.name.startswith("._")
    )
    downscaled = [f for f in all_downscaled if f.stat().st_size > 0]
    skipped = [f for f in all_downscaled if f.stat().st_size == 0]

    if skipped:
        print(f"Skipping {len(skipped)} zero-byte/corrupted frame(s):")
        for f in skipped:
            print(f"  {f.name}")

    n_frames = len(downscaled)
    print(f"Found {n_frames} usable downscaled frames (of {len(all_downscaled)} present).")

    with open(FILELIST, "r") as f:
        all_files = [line.strip() for line in f if line.strip()]

    # Frame numbers were assigned as 1-indexed line numbers into filelist.txt
    # (see downscaleImages.sh). Map each surviving frame back to its raw source
    # file so exif is only pulled for frames that actually exist in the video.
    raw_files_for_frames = []
    for f in downscaled:
        frame_num = int(f.stem)  # e.g. "000042" -> 42
        idx = frame_num - 1      # convert to 0-indexed position in filelist.txt
        if idx < 0 or idx >= len(all_files):
            print(f"ERROR: frame {f.name} has no matching entry in {FILELIST}", file=sys.stderr)
            sys.exit(1)
        raw_files_for_frames.append(all_files[idx])

    timestamps = []
    for i in range(0, len(raw_files_for_frames), BATCH):
        batch = raw_files_for_frames[i:i+BATCH]
        with open("batch.lst", "w") as bf:
            bf.write("\n".join(batch))
        cmd = [
            "exiftool",
            "-@", "batch.lst",
            "-d", "%Y-%m-%d %H:%M:%S",
            "-DateTimeOriginal",
            "-CreateDate",
            "-FileModifyDate",
            "-T"
        ]
        print(f"Processing files {i}–{i+len(batch)-1}...")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        for line in proc.stdout:
            parts = line.strip().split("\t")
            ts_str = next((p for p in parts if p and p != "-"), None)
            if ts_str:
                dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                dt_corrected = dt - timedelta(hours=1)  # subtract 1 hour
                timestamps.append(dt_corrected.strftime("%Y-%m-%d %H:%M:%S"))
            else:
                timestamps.append("unknown")
        proc.wait()

    if len(timestamps) != n_frames:
        print(f"ERROR? mismatch: {len(timestamps)} timestamps vs {n_frames} frames")
        n = min(len(timestamps), n_frames)
        timestamps = timestamps[:n]

    # --- Write plain text timestamps ---
    Path(TXT_OUT).write_text("\n".join(timestamps), encoding="utf-8")
    print(f"DONE :) Wrote {TXT_OUT} with {len(timestamps)} entries.")

    # --- Write ASS subtitle file ---
    header = f"""[Script Info]
        ScriptType: v4.00+
        PlayResX: 1920
        PlayResY: 1080
        ScaledBorderAndShadow: yes

        [V4+ Styles]
        Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
        Style: Default,Arial,{FONT_SIZE},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,0,3,10,20,{MARGIN_V},1

        [Events]
        Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
        """
    events = []
    for idx, ts in enumerate(timestamps, start=1):
        start = ass_time(timedelta(seconds=(idx-1)/FPS))
        end = ass_time(timedelta(seconds=idx/FPS))
        ts_safe = ts.replace(",", "\\,")
        events.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{ts_safe}")

    Path(ASS_OUT).write_text(header + "\n".join(events), encoding="utf-8")
    print(f"Done ;) Wrote {ASS_OUT} with {len(events)} entries.")

    # --- Create timelapse video using ffmpeg ---
    # Use glob input instead of %06d sequential matching: glob picks up every
    # .jpg present in sorted order and doesn't stop dead at the first gap left by skipped/corrupted frames.
    ffmpeg_cmd = (
        f'ffmpeg -y -framerate {FPS} -pattern_type glob -i "{DOWNSCALED_DIR}/*.jpg" '
        f'-vf "subtitles={ASS_OUT}:force_style=\'Alignment=2,Fontsize={FONT_SIZE},MarginV={MARGIN_V}\'" '
        f'-c:v h264_videotoolbox -profile:v high -b:v 10M -pix_fmt yuv420p '
        f'-frames:v {n_frames} -movflags +faststart {VIDEO_OUT}'
    )
    print(f"Running: {ffmpeg_cmd}")
    subprocess.run(shlex.split(ffmpeg_cmd), check=True)
    print(f"Timelapse video created: {VIDEO_OUT}")

if __name__ == "__main__":
    main()
