#! /bin/bash
python3 snowfall_video.py --data /var/www/cpi/data --seconds 120 --jobs 64 \
    --size 1080x1350 --density 60 --crf 14 --size-range 80 210 \
    --classes capped,plate,dendrite,rosette,sideplane,needle,aggregate,graupel \
    --text-y 0.60 \
    --text-seconds 3 \
    --title "Not drawn. Not AI." \
    --subtitle "Real snowflakes imaged inside clouds" \
    --seed 7 \
    --sizes ordered \
    --speed 1.4 --flutter-rate 1.3 \
    --hats 130 \
    --hats-after 0 \
    --out /tmp/snowfall_instagram_linked.mp4

# Only if you're not adding music in the Instagram app (e.g. a business account):
# ffmpeg -y -i /tmp/snowfall_instagram.mp4 -i /tmp/your_music.mp3 \
#     -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k -shortest /tmp/snowfall_instagram_music.mp4

