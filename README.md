# Image understanding projects

Five small web apps that look at pictures and videos. All of them run on your own computer, and no picture leaves it.

| Project | What it does | What is interesting about it |
|---|---|---|
| [background-removal](background-removal) | Cuts the main thing out of a photo and puts in a colour, a blur or nothing | Takes the old background colour out of soft edges such as hair |
| [small-objects](small-objects) | Counts vehicles in photos from a drone | Cuts a big photo into tiles, and shows how much that changes |
| [similar-images](similar-images) | Searches your photos with words or with another photo, and finds doubles | One model puts photos and texts into the same numbers (CLIP) |
| [plant-disease](plant-disease) | Names the disease of a leaf, or says "not sure" | I trained the model, and tested it in the lab *and* in the field |
| [tracker-comparison](tracker-comparison) | Follows objects in a video with ByteTrack and with BoT-SORT | A fair test: the same boxes, with a fixed and with a moving camera |

## Run an app

You need Python 3.10 or newer. A GPU is not needed.

```
git clone https://github.com/adi3003/image-understanding-projects.git
cd image-understanding-projects
pip install -r requirements.txt
cd background-removal
python main.py
```

Your browser opens by itself. Every project has samples, so you can try it at once. The first run downloads the model of the project. After that it works without the internet.

| Project | Address | Model | Size | Model licence |
|---|---|---|---|---|
| background-removal | http://127.0.0.1:8701 | U²-Net small, or BiRefNet lite | 5 MB, or 224 MB | Apache-2.0, MIT |
| small-objects | http://127.0.0.1:8702 | YOLO26s with turned boxes | about 20 MB | AGPL-3.0 |
| similar-images | http://127.0.0.1:8703 | CLIP ViT-B/32 by LAION | 605 MB | MIT |
| plant-disease | http://127.0.0.1:8704 | YOLO26s classification, trained by me | part of the repository | AGPL-3.0 |
| tracker-comparison | http://127.0.0.1:8705 | YOLO26s | about 20 MB | AGPL-3.0 |

Every app accepts `--port 9000` to use another port and `--no-browser` to not open the browser.

## How a project is built

Every project has the same structure:

```
small-objects/
  main.py          starts the app and answers the page
  tiles.py         the logic of this project, without any model
  model.py         loads the model and asks it
  uploads.py       reads uploaded files and refuses bad ones
  static/          the page: HTML, CSS and JavaScript
  tests/           tests for the logic, the web part and the model
  samples/         test pictures to try the app
  screenshots/     how the page looks
```

`plant-disease` also has `train.py`, `training_data.py` and `weights/`.

## Results

Measured on 30 December 2026 on a free Kaggle machine.

| Project | Test data | Main result |
|---|---|---|
| background-removal | 200 photos of cats and dogs with marked pixels | middle IoU 0.97 for the quick model, but 23 of 200 went wrong (IoU below 0.5) |
| small-objects | 30 drone photos with a box around every vehicle | 84.5% of 1,544 vehicles found in one picture, 90.4% with tiles of 2048 |
| similar-images | 990 photos of 99 kinds of things, 297 questions | first photo right for 88.9% of the photo questions and 97% of the word questions |
| plant-disease | 10,709 lab photos and 236 field photos | 98.7% right in the lab, 66.1% in the field |
| tracker-comparison | 21 videos with 2 to 4 birds, each with two cameras | fixed camera: no real difference. Moving camera: IDF1 0.90 for BoT-SORT, 0.57 for ByteTrack |

No model was trained on its test photos, and no setting was changed after I saw a test result. Each project README says how its number was measured and what it does not show.

## Test it yourself

The fast tests need no GPU and download nothing. A stand-in takes the place of the model.

```
pip install -r requirements-test.txt
python run_tests.py
```

To repeat the training and all numbers in a free Kaggle notebook (GPU T4, internet on):

```
python kaggle/train_on_kaggle.py
python kaggle/run_on_kaggle.py --skip-install
```

The first command trains the leaf model of `plant-disease`, about 30 minutes. The second one sends the test data through all five apps, about 20 minutes. It prints every wrong answer, saves the numbers in `kaggle_output/`, and puts a picture of every page into the `screenshots/` folder of its project. No login or key is needed.

## Good to know

- Uploads are limited to 15 MB and stay on your computer.
- I checked the licence of every model and dataset at its source. Models and datasets that do not allow commercial use, such as RMBG-2.0 or MOT17, are not used.
- The Ultralytics library collects anonymous usage statistics by default. To turn that off, run `yolo settings sync=False` once.

## Licence

[AGPL-3.0](LICENSE), because three of the projects build on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which has this licence. If you put a changed version online for others to use, you must share its source code too. The sample pictures have their own licences, see the README of each project.
