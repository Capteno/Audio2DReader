# Sillon

Plays a printed sonogram from a video. Film a sonogram by moving a phone over it, open the video, and the sound under the cursor is rebuilt as the video plays, forward or backward.

![Screenshot](docs/screenshot.png)

This is a C++ rewrite of a Python prototype made during an internship on reading 2D representations of sound with a phone.

## How it works

1. **Find the sonogram.** Threshold, morphological closing, then the largest contour, grown outwards until it meets the paper, since loud notes are light grey. Each side is the line that most of its points agree on, so a notch or a spur is ignored, then it is moved to the edge of the print with sub-pixel accuracy. A side cut by the frame follows the perspective of the other sides, checked against the strokes of the sonogram, which must stand upright.
2. **Flatten it.** A homography turns it into an image of 256 mel bands, low frequencies on top. The paper around it tells what white is (or its loudest point, if you choose so in Listen), and the local black level is subtracted to remove glare and washed-out ink.
3. **Read a column.** The column under the centre of the frame goes from grey levels to decibels, then from mel bands to STFT bins. Between two frames, the columns the cursor crossed are read too.
4. **Rebuild the phase.** A sonogram only holds magnitudes. The phase is recovered in real time with [RT-PGHI](https://ltfat.org/notes/ltfatnote043.pdf), then an inverse STFT gives the sound.

The sound is generated continuously from the current column, so its pitch does not depend on the scanning speed or direction.

## Three shapes

The same sonogram can be laid out in three ways. Everything after step 2 is shared.

- **Strip**: a rectangle, read by sliding the phone along it.
- **Disc**: a ring, like a record. Time runs clockwise from a white notch, low frequencies are near the hole, and a needle at the top reads it as the sheet or the phone turns. Its rim is found as an ellipse, the hole gives the perspective, and the notch gives the start. If the phone flips its picture by a quarter of a turn, the needle follows. A disc holds up to 32 seconds, and must be entirely in view.
- **Engraving**: a strip made of 94 black lines on bare paper, one per range of notes. The louder, the thicker. The first and last lines have a fixed thickness: they tell where the engraving lies and how black the ink is. Notes are a little less precise than on a strip.

`strip.cpp`, `disc.cpp` and `engraving.cpp` hold what is specific to each shape, `sonogram.cpp` what they share.

## Build

Needs Windows, Visual Studio 2022 or later, CMake 3.24+ and [OpenCV 4](https://opencv.org/releases/) extracted to `C:\opencv` (otherwise pass `-DOpenCV_DIR=...`). GLFW, Dear ImGui and miniaudio are downloaded by CMake.

```
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release
build\Release\Sillon.exe
```

## Three steps

The tabs follow the path of a sound. Each one keeps its work while you use another, and hands its result to the next. A file dropped on the window opens in the right tab.

1. **Draw** turns a WAV, MP3 or FLAC file, or a part of it, into a sonogram to print. Play the sound to find the part, and select it with the mouse. Choose a strip, a disc or an engraving. The PNG image has the format the reader needs, on a white border of the size you choose. One second of a strip is 86 pixels wide, so short parts work best. Keep the proportions when printing.
2. **Film** makes a video of a sonogram as if a phone moved over it. It starts with a scan, or a turn of the disc, at the original tempo. To change the motion, pick a time on the timeline and frame the view: position, zoom, rotation and tilt are stored together as a key, and the camera moves smoothly between keys. Shake, blur, motion blur, noise and shadow make the whole video look filmed by hand.
3. **Listen** plays the video of a sonogram, from a real phone or straight from the previous step, without exporting it. The side panel sets the speed, the volume and the shape. Its Advanced section shows the detection steps and holds the detection and noise settings, which rarely need a change. The sound of the whole video can be exported as a WAV file. It also plays live from a webcam, or from a phone used as one through a webcam app; the sound stops when the phone does. The shape is recognised by itself, even when it changes along the way. After an engraving, a strip is only recognised once some blank paper has been in view. You can also pick the shape by hand.

Exports are saved next to the source and never overwrite a file.

| Key in Listen | Action |
|-----|--------|
| Space | Play / pause |
| B | Play backward |
| Left / Right | Previous / next frame |
| Home / End | Start / end |

## Limits

- The sonogram must be black, on white paper. A coloured or wooden table around the paper is fine, a black one is not.
- A strip must be roughly upright: turned by more than 45°, it is read along the wrong axis.
- Film with the normal lens. A wide angle (0.5x) bends the perspective that the detection expects.
- Expected format: mel sonogram, 22 050 Hz, 1024-point FFT, hop of 256, low frequencies on top.
- Every frame is kept in memory, so it suits videos of a few minutes at most.
