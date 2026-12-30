# Small objects in big photos

Count vehicles in photos taken by a drone or a plane. A big photo is searched twice, as one picture and cut into tiles, so you can see what the tiles change.

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8702 and press **Try sample 1**. The first search downloads the model (about 20 MB).

![The page](screenshots/page.png)

## The problem

A YOLO model does not see the photo that you upload. It sees a copy of 1024 × 1024 pixels. A drone photo is 3840 pixels wide, so everything becomes almost four times smaller. A motorcycle that is 35 pixels long in the photo has only 9 pixels left, and nobody can find it with 9 pixels, not even a model.

## How it works

1. **Cut the photo into tiles** of 1024 pixels. Now nothing is made smaller. A 4K photo gives 15 tiles.
2. **Let the tiles overlap by 20%.** A car on a border is cut in half in one tile, but whole in the next one.
3. **Search every tile** and move the boxes back to their place in the photo.
4. **Remove doubles.** A car in the overlap is found twice. Boxes that share half of the smaller box are the same car. Whole boxes win over cut boxes, and after that the higher score wins.

Two details that took some thought:

- **Not IoU.** The usual IoU divides the shared area by both areas together. Half a car on a whole car has an IoU of only 0.5, so it could stay as a second car. I divide by the *smaller* box: then it is 1.
- **Turned boxes.** Cars that park side by side at an angle have upright boxes that overlap a lot, and one car would disappear. The model gives turned boxes, and the app compares these.

`tiles.py` has about 60 lines of plain Python. Ready libraries such as [SAHI](https://github.com/obss/sahi) (MIT) do the same with more options. I wrote it myself to understand and test each step.

## Tile size

The table on the page shows how long a vehicle is *when the model sees it*. That number explains the results better than the size of the photo. Smaller tiles are not always better: every tile costs time, and a bus can be larger than the overlap.

## Files

| File | What it does |
|---|---|
| `main.py` | starts the app and answers the page |
| `tiles.py` | cuts the photo into tiles and joins the boxes |
| `model.py` | loads the YOLO model and searches one picture |
| `uploads.py` | reads uploaded files and refuses bad ones |
| `tests/` | tests for the rules, the web part and the model |

## API

`POST /api/search` with `file`, `tile` (0 for no tiles, 512, 1024 or 2048) and `confidence`.

## Results

Test data: 30 photos from the test part of [Songdo Vision](https://doi.org/10.5281/zenodo.21728430) (Fonod and others, CC BY 4.0). They are 4K photos from drones at about 150 metres above a city in South Korea, with a box around every vehicle. The model never saw this dataset. The tile size of 1024 and the score of 0.25 were fixed before the test.

A vehicle is found when a box covers it with IoU 0.5 or more.

| Search | Cars found | Buses and trucks found | Motorcycles found | Right answers | Seconds per photo (GPU) | Seconds per photo (no GPU) |
|---|---|---|---|---|---|---|
| As one picture | 1,225 of 1,389 (88.2%) | 78 of 139 (56.1%) | 1 of 16 | 95.5% | 0.07 | 0.4 |
| Tiles of 2048 | 1,307 (94.1%) | 88 (63.3%) | 1 | 95.8% | 0.27 | 2.8 |
| Tiles of 1024 | 1,156 (83.2%) | 66 (47.5%) | 2 | 95.6% | 0.57 | 6.3 |

The smallest tiles did not win. In one picture a vehicle is about 24 pixels long for the model, in tiles of 2048 it is 45, and in tiles of 1024 it is 91. More pixels stop helping at some point. For these photos, tiles of 2048 were the best choice. Motorcycles were almost never found in any way.

## Limits

- **Slower.** With tiles of 1024, a 4K photo needs about 15 times the work of one picture.
- **Very long vehicles.** A truck longer than the overlap can be cut in every tile and counted twice.
- The model knows vehicles seen from straight above. It is weak on photos taken from a low angle.
- It has only the classes "small vehicle" and "large vehicle". It never learned motorcycles.

## Model, data and licences

- Model: `yolo26s-obb.pt` by [Ultralytics](https://docs.ultralytics.com/tasks/obb/), AGPL-3.0. Ultralytics trained it on the DOTA dataset, whose photos are for academic use only. This project does not use or contain DOTA photos.
- Samples: two test photos from Songdo Vision by R. Fonod, H. Cho, H. Yeo and N. Geroliminis, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Saved again as JPG, not changed otherwise.
