#!/bin/bash
# Downscale all images from ../../raw-images/1*CANON folders to 1920x1080
# Save images in ../../downscaledImages
# Save generated filelists in ./output

# Directories
input_dir="../../raw-images/"
downscaled_dir="../../downscaledImages"
output_dir="./output"

mkdir -p "$downscaled_dir"
mkdir -p "$output_dir"

# Create a list of all images in the ./output folder 
#find "$input_dir" -maxdepth 1 -type d -name "1*CANON" -exec find {} -type f \( -iname "*.jpg" -o -iname "*.jpeg" \) \; \
#    | sort > "$output_dir/filelist.txt"

find "$(realpath "$input_dir")" -maxdepth 1 -type d -name "1*CANON" \
    -exec find {} -type f \( -iname "*.jpg" -o -iname "*.jpeg" \) \; \
    | sort > "$output_dir/filelist.txt"

# Clean list and remove confusing macOS files 
grep -v '/\._' "$output_dir/filelist.txt" | grep -Ei '\.(jpg|jpeg)$' > "$output_dir/filelist_clean.txt"

# Ensure both lists are cleaned 
mv "$output_dir/filelist_clean.txt" "$output_dir/filelist.txt"

# Running downscale command
i=1
while IFS= read -r file <&3; do
    printf -v num "%06d" "$i"
    if ffmpeg -hide_banner -loglevel error -y -nostdin \
        -i "$file" \
        -vf "scale=1920:1080:force_original_aspect_ratio=decrease,\
pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black" \
        -q:v 2 "$downscaled_dir/${num}.jpg"
    then
        echo "Processed $num from $file"
        i=$((i+1))
    else
        echo "FAILED $file"
    fi
done 3< "$output_dir/filelist.txt"

# Report counts for check
wc -l "$output_dir/filelist.txt"
ls "$downscaled_dir" | wc -l

