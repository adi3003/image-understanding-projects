# Background removal

Cut the main thing out of a photo and put it on a transparent, blurred or coloured background. The photo stays on your computer.

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8701 and press **Try sample 1**. The first photo downloads a model (5 MB for **Quick**, 224 MB for **Better edges**), later ones do not need the internet.

![The page](screenshots/page.png)

## How it works

1. **The model makes a mask.** For every pixel it says how sure it is that the pixel belongs to the main object: 0 is background, 1 is object. A soft edge, such as hair, is somewhere between.
2. **Clean the edges.** A pixel on a soft edge is a mix of the object's colour and the old background's colour. If I only made it half transparent, a cat from a green lawn would keep a green line around it. The app knows the average object colour and the average background colour near each pixel, so it can work out the object's own colour from `pixel = mask × object + (1 − mask) × background`.
3. **Add the new background.** For the blur, only background pixels are averaged. A normal blur would mix in the object and make a glow around it.

The mask of the last photo is kept in memory. That is why a new background colour appears at once, but a new photo takes longer.

## Two models

| Choice | Model | Licence | Input | Size |
|---|---|---|---|---|
| Quick | [U²-Net small](https://github.com/xuebinqin/U-2-Net) | Apache-2.0 | 320 × 320 | 5 MB |
| Better edges | [BiRefNet lite](https://github.com/ZhengPeng7/BiRefNet) | MIT | 1024 × 1024 | 224 MB |

Both files are ONNX copies from the [rembg](https://github.com/danielgatis/rembg) project (MIT). The app checks the file with its checksum before using it. I left out RMBG-2.0, a well known model, because its licence does not allow free commercial use.

## Files

| File | What it does |
|---|---|
| `main.py` | starts the app and answers the page |
| `cutout.py` | mask, clean edges, new background |
| `model.py` | downloads the two models and asks them |
| `uploads.py` | reads uploaded files and refuses bad ones |
| `tests/` | tests for the rules, the web part and the model |

## API

`POST /api/remove` with `file`, `model` (`quick` or `best`) and `background` (`transparent`, `blur` or a colour such as `#ffffff`). The answer is a PNG file. The header `X-Kept` is the share of the photo that was kept.

## Results

Test data: 200 photos from the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (CC BY-SA 4.0), evenly from all 37 breeds. People marked for every photo which pixels are the animal. The score is IoU: the area that the app and the person both chose, divided by the area that at least one of them chose. The thin border that the dataset calls "not classified" is left out.

| Model | Photos | Middle IoU | IoU above 0.9 | IoU below 0.5 | Time without a GPU | Memory |
|---|---|---|---|---|---|---|
| Quick | 200 | 0.972 | 126 (63%) | 23 (11.5%) | 0.4 s | 0.8 GB |
| Better edges | 30 | 0.992 | 22 (73%) | 3 (10%) | 12 s | 12.3 GB |

The large model needs many seconds per photo without a GPU, so it was tested with fewer photos. On the same 30 photos the quick model has a middle IoU of 0.917.

The middle photo is almost perfect, and still about one photo in nine goes wrong: the model keeps only a part of the animal, or something else that stands out more. The better model needs a computer with 16 GB of memory.

## Limits

- The app keeps **what stands out**, not what you mean. If a person holds the cat, the person is kept too. In the test above this counts as a mistake.
- Glass, smoke and very thin things such as a fishing line are hard.
- The test measures the area and not the fine edges, because the dataset does not mark single hairs.
- Photos larger than 2,500 pixels are made smaller first.

## Samples

| File | From | Licence |
|---|---|---|
| `sample-1.jpg` | Cat, photo by Stéfan van der Walt | CC0 |
| `sample-2.jpg` | Coffee cup, photo by Rachel Michetti | CC0 |
| `sample-3.jpg` | Rocket, photo by SpaceX | public domain |

All three come from the sample pictures of [scikit-image](https://scikit-image.org/).
