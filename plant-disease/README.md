# Plant disease check

Take a photo of a leaf and see which disease it may have: 14 plants, 26 diseases. The model was trained for this job, and it says "not sure" when it does not know.

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8704 and press **Try sample 1**.

![The page](screenshots/page.png)

## The problem with this dataset

Many projects train on PlantVillage and report 99%. That number is true, and still misleading. All its photos show one leaf on a plain table. A photo from a real garden has other leaves, hands, shadows and soil in it.

So this project measures both, and trains two models to show the difference:

| Trained with | Lab photos right | Field photos right |
|---|---|---|
| Lab photos only | 99.0% | 33.5% |
| Lab and field photos (the app uses this one) | 98.7% | 66.1% |

A model with 99% in the lab gets two of three garden photos wrong. Fewer than 2,000 field photos in the training doubled the result.

## How it works

1. **The model gives 38 scores**, one for each plant and disease. Together they are 1.
2. **"Not sure".** If the best score is below a limit, the app does not name a disease. The limit was chosen so that 8 of 10 given answers are right on field photos. These photos were kept away from the training, and they are not the test photos.
3. **The plant can be clear when the disease is not.** The app adds up the scores of all diseases of one plant. "Tomato, but I am not sure about the disease" is more useful than nothing.

## How I avoided wrong numbers

- **Split by leaf.** PlantVillage has several photos of the same leaf. If one is in the training and another in the test, the test is too easy. The authors published a list with leaf numbers, and all photos of one leaf stay on the same side.
- **Look-alikes left out.** PlantDoc was collected from the internet, where the same photo exists many times. Training photos that look almost the same as a test photo are removed. The app compares 256 light and dark spots of the two photos.
- **The test photos are used once**, at the end. The best round and the score limit were chosen with other photos.

## Files

| File | What it does |
|---|---|
| `main.py` | starts the app and answers the page |
| `leaves.py` | the 38 classes, and the rule for "not sure" |
| `model.py` | loads the trained weights and scores a photo |
| `uploads.py` | reads uploaded files and refuses bad ones |
| `training_data.py` | downloads and splits the photos |
| `train.py` | trains, chooses the limit, measures and saves |
| `weights/` | the trained model and `results.json` with all numbers |
| `tests/` | tests for the rules, the web part and the model |

## Training

| | |
|---|---|
| Lab photos | [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), Mohanty, Hughes and Salathé, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). At most 400 for each class in the training, 10,709 in the test. |
| Field photos | [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset), Singh and others, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It covers 28 of the 38 classes. 236 test photos. |
| Settings | YOLO26s classification, 224 pixels, 6 and 12 minutes on one T4 |

Run it with `python train.py` on a computer with a GPU, or see the [main README](../README.md) for Kaggle.

## Results

| Test photos | Photos | Right | Right class in the best three | Got an answer | Right when answered |
|---|---|---|---|---|---|
| Lab | 10,709 | 98.7% | 99.9% | 98.8% | 99.2% |
| Field | 236 | 66.1% | 91.1% | 77.5% | 77.6% |

Time per photo without a GPU: 0.06 seconds.

## Limits

- **This is a first hint, not a diagnosis.** Ask a plant expert before you treat or remove a plant.
- The field test has only 236 photos, about 9 for each class. The total is a fair number. The numbers of single classes are not.
- For 10 of the 38 classes there are no field photos, for example black rot on apples. There the model only knows leaves on a table.
- It always chooses one of 38 classes. A plant that it never saw, or a photo of a cat, should give "not sure", but this is not guaranteed.

## API

`POST /api/check` with `file`.

## Samples

Four test photos from PlantVillage, CC BY-SA 3.0, not changed.
