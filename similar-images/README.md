# Similar images

Search your own photos with words ("a boat on water") or with another photo, and find photos that you have twice. Nothing leaves your computer.

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8703, press **Add the sample photos** and search for "an animal". The first photo downloads the model (600 MB, once).

![The page](screenshots/page.png)

## How it works

1. **CLIP turns every photo into 512 numbers**, a vector. CLIP learned from two billion pictures with their captions. A photo and a text that fits it get similar vectors, so words and photos can be compared directly.
2. **The library is one SQLite file.** It keeps a small copy of each photo, its name and its vector. Your own files are never changed.
3. **A search is one multiplication.** All vectors have length 1, so the dot product is the similarity. The app compares the question with every photo and sorts. For some thousand photos this takes a few milliseconds, so there is no need for a vector database.
4. **Doubles** are photos with a similarity of 0.95 or more. If A is like B, and B is like C, all three come in one group. The same file is never added twice, that is checked with a SHA-256 of the file.

## Files

| File | What it does |
|---|---|
| `main.py` | starts the app and answers the page |
| `library.py` | SQLite file, search, groups of doubles |
| `model.py` | loads CLIP, turns a photo or a text into a vector |
| `uploads.py` | reads uploaded files and refuses bad ones |
| `tests/` | tests for the rules, the web part and the model |

## API

| Call | What it does |
|---|---|
| `POST /api/photos` | add one photo |
| `GET /api/photos` | newest photos |
| `POST /api/search` | `text` or `file`, and `count` |
| `GET /api/doubles?limit=0.95` | groups of photos that are almost the same |
| `DELETE /api/photos/{id}`, `DELETE /api/photos` | remove one photo or all |

## Results

Test data: [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) (Li, Andreeto, Ranzato and Perona, CC BY 4.0), without the two groups with faces and the group with random pictures. That leaves 99 kinds of things. The library gets 10 photos of each kind. "Right" means: the photo shows the same kind of thing as the question.

| Question | Questions | First photo right | Right photos in the first 5 |
|---|---|---|---|
| Another photo (2 of each kind, not in the library) | 198 | 176 (88.9%) | 811 of 990 (81.9%) |
| Words ("a photo of a ...", 1 for each kind) | 99 | 96 (97.0%) | 464 of 495 (93.7%) |

Doubles: 100 photos were changed (made smaller, saved with low quality, cut by 5% on each side, or made brighter).

| | |
|---|---|
| Changed photos that found their original first | 100 of 100 |
| Changed photos above the limit of 0.95 | 38 of 100 |
| Photos in the library that were called doubles, out of 990 | 21 |

So the search finds every changed copy, but the limit of 0.95 is strict: it finds most of the brighter copies (21 of 25) and none of the small ones (0 of 25). A lower limit finds more doubles and also joins photos that only look alike.

Time to add a photo without a GPU: 0.2 seconds.

## Limits

- **There is always an answer.** The app shows the closest photos, even if nothing fits. The score helps: with words, a good match is around 0.3, with photos around 0.8. The two kinds of score cannot be compared.
- CLIP is weak at counting ("three dogs"), at positions ("left of the tree") and at reading text.
- English works best.
- This is not made for finding people. The authors of the model say that it must not be used for face recognition or surveillance.

## Model, data and licences

- Model: [`laion/CLIP-ViT-B-32-laion2B-s34B-b79K`](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K), MIT. The app always loads one fixed version.
- Samples: 36 photos from Caltech-101, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), not changed. One more file is a small copy of the first one, so that **Find doubles** finds something.
