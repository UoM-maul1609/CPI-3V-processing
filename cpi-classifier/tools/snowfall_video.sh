#! /bin/bash
python3 snowfall_video.py --data /var/www/cpi/data --seconds 106 --jobs 64 \
    --size 1080x1350 --density 35 --crf 14 --to-scale --zoom 0.5 \
    --classes dendrite,plate,rosette,column,capped,bullet,sideplane \
    --title "Season's Greetings" \
    --subtitle "Real ice crystals imaged inside clouds · 25 years of aircraft and mountain-top measurements · University of Manchester" \
    --out /tmp/snowfall_linkedin.mp4

ffmpeg -y -i /tmp/snowfall_linkedin.mp4 -i /tmp/Dance_of_the_Sugar_Plum_Fairies_\(ISRC_USUAN1100270\).mp3     -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k     -shortest     /tmp/snowfall_linkedin_music.mp4

