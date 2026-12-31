# The music

Everything here is computed by two short programs: no samples, no recordings, no existing melody, and no music prompt.

- **Key and pace:** E-flat Lydian, slow 4/4, eight seconds to a bar.
- **Sound:** an organ built from sine waves, a soft detuned pad, a plain low sine, a few bell tones, and a computed reverb.
- **Signature:** five notes, B flat, F, A, D and C.

| File | Length | Made by | Used for |
|---|---|---|---|
| voyager-theme-sample.mp3 | 46 s | make_music.py | under every video |
| voyager-signature-5-notes.mp3 | 6 s | make_music.py | the intro of a long video |
| voyager-outro-20s.mp3 | 20 s | make_music_long.py | the outro of a long video |
| voyager-background-loop-40s.flac | 40 s, loops | make_music_long.py | long stretches |

To make them again:

```
mkdir out
python3 make_music.py out
python3 make_music_long.py out make_music.py
ffmpeg -i out/theme.wav -af volume=1.24dB -b:a 192k voyager-theme-sample.mp3
ffmpeg -i out/signature.wav -af volume=-1.26dB -b:a 192k voyager-signature-5-notes.mp3
ffmpeg -i out/outro.wav -af volume=-1.26dB -b:a 192k voyager-outro-20s.mp3
ffmpeg -i out/bed.wav -af volume=-8dB voyager-background-loop-40s.flac
```

The random numbers start from a fixed seed (302), so the notes and the sound come out the same each time.
