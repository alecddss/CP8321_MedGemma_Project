import shutil
import time
import kagglehub
import pandas as pd
from pathlib import Path

# Settings
seed = 42
hospital = "radboud"  # only slides from this hospital
train_size = 2500     # training slides (validation included), spread as evenly as possible over the 6 grades
test_per_grade = 67   # test slides per grade (402 in total)
competition = "prostate-cancer-grade-assessment"
dataset_folder = Path("dataset")


def isup_from_gleason(gleason):
    """The ISUP grade that a Gleason score maps to, to check the labels."""
    if gleason in ("negative", "0+0"):
        return 0
    primary, secondary = map(int, gleason.split("+"))
    total = primary + secondary
    if total <= 6:
        return 1
    if total == 7:
        return 2 if primary == 3 else 3
    return 4 if total == 8 else 5


# Step 1: choose the slides. Slides already in train_slides.csv / test_slides.csv from an earlier run are kept,
# with their split, so their images and MedGemma reports are reused; new, unused slides fill each grade up to its target.
label_file = dataset_folder / "train.csv"
if not label_file.exists():
    dataset_folder.mkdir(exist_ok=True)
    shutil.copy(kagglehub.competition_download(competition, path="train.csv"), label_file)
labels = pd.read_csv(label_file)
labels = labels[labels["data_provider"] == hospital]
labels = labels[labels["gleason_score"].map(isup_from_gleason) == labels["isup_grade"]]  # drop inconsistent labels

previous = []
for split in ["train", "test"]:
    file = dataset_folder / f"{split}_slides.csv"
    if file.exists():
        previous.append(pd.read_csv(file).assign(split=split))
previous = pd.concat(previous) if previous else pd.DataFrame(columns=[*labels.columns, "split"])
previous = previous[previous["image_id"].isin(labels["image_id"])][[*labels.columns, "split"]]

# Targets per grade: 2500 = 4 x 417 + 2 x 416 (the lowest grades get the extra slide), 67 test slides each
targets = {grade: {"train": train_size // 6 + (grade < train_size % 6), "test": test_per_grade} for grade in range(6)}
remaining = labels[~labels["image_id"].isin(previous["image_id"])]
new = []
print("grade  have train/test  unused  to add train/test")
for grade in range(6):
    have = previous.loc[previous["isup_grade"] == grade, "split"].value_counts()
    needed = {split: max(targets[grade][split] - have.get(split, 0), 0) for split in ["test", "train"]}
    group = remaining[remaining["isup_grade"] == grade]
    print(f"{grade:5}  {have.get('train', 0):10} / {have.get('test', 0):<4}  {len(group):6}  {needed['train']:6} / {needed['test']}")
    if sum(needed.values()) > len(group):
        raise SystemExit(f"Grade {grade} has only {len(group)} unused slides, {sum(needed.values())} needed: lower train_size")
    picked = group.sample(sum(needed.values()), random_state=seed)
    picked["split"] = ["test"] * needed["test"] + ["train"] * needed["train"]
    new.append(picked)
selected = pd.concat([previous, *new]).sort_values("image_id").reset_index(drop=True)
print(f"{len(previous)} slides kept from earlier runs, {len(selected) - len(previous)} new, {len(selected)} in total")

# Step 2: save both slide lists before downloading, so an interrupted download cannot change the split
for split in ["train", "test"]:
    selected[selected["split"] == split].drop(columns="split").to_csv(dataset_folder / f"{split}_slides.csv", index=False)

# Step 3: download the slides of each split (skipping ones already there)
for split in ["train", "test"]:
    slides = selected[selected["split"] == split]
    split_folder = dataset_folder / split
    split_folder.mkdir(exist_ok=True)

    for i, slide_id in enumerate(slides["image_id"], start=1):
        name = f"{slide_id}.tiff"
        if (split_folder / name).exists():
            continue

        print(f"Downloading {split} slide {i}/{len(slides)}: {slide_id}")
        while True:
            try:
                path = kagglehub.competition_download(competition, path=f"train_images/{name}")
                break
            except Exception as e:
                print(f"Error: {e}. Waiting 5 minutes before retrying...")  # Kaggle limits the download rate
                time.sleep(300)
        shutil.move(path, split_folder / name)  # move from kagglehub's cache into the project

    print(f"{split}: {len(slides)} slides, per grade {slides['isup_grade'].value_counts().sort_index().tolist()}")
