# ByteTrack or BoT-SORT?

A tracker gives every object in a video a number, and should keep that number. This app runs two well known trackers on the same video, shows them side by side and, if there are labels, counts who makes fewer mistakes.

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8705 and press **Try the moving camera**. The first video downloads the model (about 20 MB).

![The page](screenshots/page.png)

## The two trackers

Both work with boxes from a detector. For each object they guess where its box will be in the next frame, and then match the guesses with the new boxes.

| | ByteTrack | BoT-SORT |
|---|---|---|
| Uses weak boxes to keep a track alive | yes, this was its new idea | yes, taken from ByteTrack |
| Moving camera | does not know about it | compares two frames, works out how the camera moved, and corrects its guesses |
| Uses the look of an object | no | can do it, but it is switched off in the normal settings that I use here |
| Work per frame | very little | more, because it has to look at the picture |

So the question of this project is: **when is the extra work of BoT-SORT worth it?**

## How I made the comparison fair

- **The same boxes for both.** The YOLO model runs once per frame, and both trackers get exactly the same boxes. A difference in the result can only come from the tracker.
- **The same animals with a fixed and with a moving camera.** The test videos come from fixed cameras. `moving_camera.py` makes a second version: only a part of the picture is shown, and that part moves as if somebody held the camera. The movement is known exactly, so the labels stay exactly right.
- **The normal settings** of Ultralytics for both. I changed nothing after I saw results.

## The three scores

| Score | What it says |
|---|---|
| Number changes | how often a real object suddenly got another number |
| IDF1 | how much of the time each object was together with its one best number |
| MOTA | missed objects, false boxes and number changes together. It mostly shows how good the *detector* is, so it is nearly the same for both trackers. |

`scores.py` calculates them in about 80 lines. The tests check them with small cases that can be worked out by hand.

## Files

| File | What it does |
|---|---|
| `main.py` | starts the app and answers the page |
| `trackers.py` | the model and the two trackers |
| `scores.py` | reads labels, calculates the scores |
| `video.py` | reads frames, draws the result video |
| `moving_camera.py` | makes the version with a moving camera |
| `uploads.py` | reads uploaded files and refuses bad ones |
| `tests/` | tests for the rules, the web part and the model |

## Results

Test data: the videos with 2, 3 and 4 birds from the [I-MuPPET tracking benchmark](https://doi.org/10.5281/zenodo.7038391) (Waldmann, Naik and Nagy, CC BY 4.0), 5 seconds of each. It shows pigeons that walk in a barn, and people marked every pigeon in every frame.

| Camera | Tracker | Real birds | Number changes | IDF1 | MOTA | Time per frame |
|---|---|---|---|---|---|---|
| Fixed | ByteTrack | 63 | 4 | 0.958 | 0.914 | 0.9 ms |
| Fixed | BoT-SORT | 63 | 6 | 0.952 | 0.921 | 8.0 ms |
| Moving | ByteTrack | 67 | 247 | 0.569 | 0.789 | 0.9 ms |
| Moving | BoT-SORT | 67 | 33 | 0.903 | 0.875 | 8.0 ms |

The answer: with a fixed camera the extra work is not worth it. With a moving camera it is, because the numbers changed 247 times with ByteTrack and 33 times with BoT-SORT. The time per frame is the average of both cameras and does not include the detector.

## Limits

- **One kind of scene.** Pigeons in a barn are not people in a station. I looked for a well known dataset with people, but MOT17 and MOT20 do not allow commercial use, so I left them out.
- The moving camera is made by a computer. A real one also turns, blurs the picture and changes the size of things.
- Without the look of an object (ReID), both trackers lose an object that was hidden for more than about one second.
- Scores need labels. For your own video without labels, the app can only show the number and the length of the tracks.

## API

`POST /api/compare` with `file`, `kind` (`people`, `vehicles`, `birds`, `other animals`) and, if you have it, `truth`: a text file with one line per object and frame, `frame,object,left,top,width,height`.

## Model, data and licences

- Model: `yolo26s.pt` and both trackers from [Ultralytics](https://docs.ultralytics.com/modes/track/), AGPL-3.0.
- Samples: one video from the I-MuPPET tracking benchmark, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cut to 8 seconds and made smaller. The second sample is the same video with the made camera movement.
