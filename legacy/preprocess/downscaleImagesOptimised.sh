#!/bin/bash
# Downscale all images from ../1*CANON folders to 1920x1080
# Save images in ../downscaledImages
# Save generated filelists in ./output

input_dir="../../raw-images/"
downscaled_dir="../../downscaledImages"
output_dir="./output"

mkdir -p "$downscaled_dir"
mkdir -p "$output_dir"

find "$(realpath "$input_dir")" -maxdepth 1 -type d -name "1*CANON" \
    -exec find {} -type f \( -iname "*.jpg" -o -iname "*.jpeg" \) \; \
    | sort > "$output_dir/filelist.txt"

grep -v '/\._' "$output_dir/filelist.txt" | grep -Ei '\.(jpg|jpeg)$' > "$output_dir/filelist_clean.txt"
mv "$output_dir/filelist_clean.txt" "$output_dir/filelist.txt"

# Precompute zero-padded numbers alongside each file, tab-separated
nl -w6 -nrz -s $'\t' "$output_dir/filelist.txt" > "$output_dir/filelist_numbered.txt"

# Worker function, exported so parallel subshells can use it
process_one() {
    local num="$1"
    local file="$2"
    local out="$downscaled_dir/${num}.jpg"

    # Skip files already processed (lets you safely resume)
    [ -f "$out" ] && { echo "Skipping $num (exists)"; return 0; }

    if ffmpeg -hide_banner -loglevel error -y -nostdin -threads 1 \
        -i "$file" \
        -vf "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black" \
        -q:v 2 "$out"
    then
        echo "Processed $num from $file"
    else
        echo "FAILED $file" >> "$output_dir/failed.txt"
    fi
}
export -f process_one
export downscaled_dir output_dir

# Run in parallel across all cores
ncpu="$(sysctl -n hw.ncpu 2>/dev/null || nproc)"
xargs -P "$ncpu" -L 1 bash -c 'process_one "$1" "$2"' _ < "$output_dir/filelist_numbered.txt"

# Report counts for check
wc -l "$output_dir/filelist.txt"
ls "$downscaled_dir" | wc -l