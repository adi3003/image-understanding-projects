"""What the model's 38 answers mean, and when an answer is good enough to show. No model is needed here."""

# The name of each class in the PlantVillage dataset -> plant, condition, cause. Healthy leaves have no cause.
CLASSES = {
    "Apple___Apple_scab": ("Apple", "Apple scab", "fungus"),
    "Apple___Black_rot": ("Apple", "Black rot", "fungus"),
    "Apple___Cedar_apple_rust": ("Apple", "Cedar apple rust", "fungus"),
    "Apple___healthy": ("Apple", "Healthy", None),
    "Blueberry___healthy": ("Blueberry", "Healthy", None),
    "Cherry_(including_sour)___Powdery_mildew": ("Cherry", "Powdery mildew", "fungus"),
    "Cherry_(including_sour)___healthy": ("Cherry", "Healthy", None),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": ("Corn", "Gray leaf spot", "fungus"),
    "Corn_(maize)___Common_rust_": ("Corn", "Common rust", "fungus"),
    "Corn_(maize)___Northern_Leaf_Blight": ("Corn", "Northern leaf blight", "fungus"),
    "Corn_(maize)___healthy": ("Corn", "Healthy", None),
    "Grape___Black_rot": ("Grape", "Black rot", "fungus"),
    "Grape___Esca_(Black_Measles)": ("Grape", "Esca (black measles)", "fungus"),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": ("Grape", "Leaf blight (Isariopsis)", "fungus"),
    "Grape___healthy": ("Grape", "Healthy", None),
    "Orange___Haunglongbing_(Citrus_greening)": ("Orange", "Citrus greening", "bacteria, spread by insects"),
    "Peach___Bacterial_spot": ("Peach", "Bacterial spot", "bacteria"),
    "Peach___healthy": ("Peach", "Healthy", None),
    "Pepper,_bell___Bacterial_spot": ("Bell pepper", "Bacterial spot", "bacteria"),
    "Pepper,_bell___healthy": ("Bell pepper", "Healthy", None),
    "Potato___Early_blight": ("Potato", "Early blight", "fungus"),
    "Potato___Late_blight": ("Potato", "Late blight", "water mould"),
    "Potato___healthy": ("Potato", "Healthy", None),
    "Raspberry___healthy": ("Raspberry", "Healthy", None),
    "Soybean___healthy": ("Soybean", "Healthy", None),
    "Squash___Powdery_mildew": ("Squash", "Powdery mildew", "fungus"),
    "Strawberry___Leaf_scorch": ("Strawberry", "Leaf scorch", "fungus"),
    "Strawberry___healthy": ("Strawberry", "Healthy", None),
    "Tomato___Bacterial_spot": ("Tomato", "Bacterial spot", "bacteria"),
    "Tomato___Early_blight": ("Tomato", "Early blight", "fungus"),
    "Tomato___Late_blight": ("Tomato", "Late blight", "water mould"),
    "Tomato___Leaf_Mold": ("Tomato", "Leaf mold", "fungus"),
    "Tomato___Septoria_leaf_spot": ("Tomato", "Septoria leaf spot", "fungus"),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("Tomato", "Two-spotted spider mite", "mites"),
    "Tomato___Target_Spot": ("Tomato", "Target spot", "fungus"),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Tomato", "Yellow leaf curl virus", "virus, spread by whiteflies"),
    "Tomato___Tomato_mosaic_virus": ("Tomato", "Mosaic virus", "virus"),
    "Tomato___healthy": ("Tomato", "Healthy", None),
}


def describe(name: str) -> dict:
    plant, condition, cause = CLASSES[name]
    return {"plant": plant, "condition": condition, "cause": cause, "healthy": cause is None}


def make_answer(scores: dict[str, float], limit: float, count: int = 3) -> dict:
    """Turn the 38 scores into an answer. Below the limit the app says "not sure" and shows the best guesses."""
    ranked = sorted(scores.items(), key=lambda item: -item[1])[:count]
    guesses = [{**describe(name), "score": round(score, 3)} for name, score in ranked]
    # The plant can be clear even when the disease is not: add up the scores of all classes with the same plant.
    plants = {}
    for name, score in scores.items():
        plants[CLASSES[name][0]] = plants.get(CLASSES[name][0], 0) + score
    plant = max(plants, key=plants.get)
    return {"sure": ranked[0][1] >= limit, "guesses": guesses, "plant": plant if plants[plant] >= limit else None}


def plants() -> dict[str, list[str]]:
    """All plants with the conditions the model knows, for the list on the page."""
    known = {}
    for plant, condition, _ in CLASSES.values():
        known.setdefault(plant, []).append(condition)
    return known
