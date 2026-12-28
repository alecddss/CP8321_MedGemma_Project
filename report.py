import numpy as np
import openslide
import pandas as pd
import torch
from pathlib import Path
from transformers import AutoModelForImageTextToText, AutoProcessor

# Makes both inputs of train.py for every slide, from the same tissue regions:
#   outputs/reports      MedGemma describes each region in words (train.py --input text)
#   outputs/embeddings   MedGemma's image vector of each region   (train.py --input image)

# Settings
model_id = "google/medgemma-2-E4B-it"
region_size = 1024          # field of view in pixels at full resolution (~0.5 mm, about 10x magnification)
background_threshold = 220  # gray value >= 220 counts as background
min_tissue_ratio = 0.25     # keep regions that are at least 25% tissue
max_ink_ratio = 0.05        # skip regions where more than 5% of the area is pen marking
dark_grey, dark_spread = 100, 35  # pixels darker than grey 100 with < 35 between colour channels: black marker, not tissue
patches_per_slide = 32      # number of regions described per slide
batch_size = 16             # regions described together in one model call (lower it if the GPU runs out of memory)
max_new_tokens = 200
seed = 42

dataset_folder = Path("dataset")
report_folder = Path("outputs/reports")
embedding_folder = Path("outputs/embeddings")

# Every line has fixed answers, so the same finding is always written with the same words.
prompt = """You are a pathologist describing one field of an H&E-stained prostate needle biopsy (about 0.5 mm across).
Describe only what is visible. Do not assign a Gleason score, ISUP grade, or diagnosis, and do not refuse.

Definitions: fused glands are neighbouring glands merged together; cribriform glands are large glands with many
small round holes (sieve-like); poorly formed glands are small groups of cells with no clear lumen; necrosis is
dead cells or debris in the centre of a gland or sheet.

Answer with exactly these 11 lines, keeping each heading and replacing the options with your answer, for example
"Fused glands: few". For the first 10 lines the answer must be one of the options listed after the colon
(or "unclear"); the summary is one sentence on the overall architecture.

Tissue: mostly glands / glands and stroma / mostly stroma / fat or muscle
Well-formed separate glands: none / few / many
Small crowded glands: none / few / many
Fused glands: none / few / many
Cribriform glands: none / few / many
Poorly formed glands: none / few / many
Solid sheets of cells: none / small area / large area
Single cells or cords infiltrating stroma: none / few / many
Necrosis: not seen / present
Nuclei: small and uniform / enlarged / enlarged with prominent nucleoli
Summary: one sentence, with no grade or diagnosis"""

# Stain vectors of hematoxylin, eosin and DAB (Ruifrok & Johnston), used to measure the nuclear (blue) stain
stains_from_rgb = np.linalg.inv(np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]]))


def load_model():
    processor = AutoProcessor.from_pretrained(model_id, padding_side="left")  # left padding for batched generation
    model = AutoModelForImageTextToText.from_pretrained(model_id, device_map="auto", dtype=torch.bfloat16)
    return processor, model.eval()


def find_regions(slide):
    """Return the positions of the `patches_per_slide` most cellular tissue regions of the slide.

    Tumour areas are packed with cells, so they hold more nuclear (hematoxylin) stain than stroma or benign
    glands. Picking the regions with the most nuclear stain points MedGemma at the areas a pathologist would
    look at first, instead of random regions that can miss a small tumour entirely.
    """
    # Work on the smallest version of the slide: fast, and precise enough to rank regions
    level = slide.level_count - 1
    scale = slide.level_downsamples[level]
    small = np.array(slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB"), dtype=float)
    green_ink = small[..., 1] > small[..., 0] + 20            # pen marks: H&E stain always has more red than green
    dark = (small.mean(axis=2) < dark_grey) & (small.max(axis=2) - small.min(axis=2) < dark_spread)
    ink = green_ink | dark                                    # black marker: dark and nearly colourless (nuclei are purple)
    stained = small.max(axis=2) - small.min(axis=2) > 15       # coloured, not grey (grey scanner background)
    tissue = (small.mean(axis=2) < background_threshold) & stained & ~ink
    optical_density = -np.log((small + 1) / 256)
    hematoxylin = np.clip(optical_density.reshape(-1, 3) @ stains_from_rgb, 0, None)[:, 0].reshape(tissue.shape)
    hematoxylin[~tissue] = 0
    step = int(region_size / scale)  # region size on the small image

    width, height = slide.dimensions
    positions, scores, tissue_ratios = [], [], []
    for y in range(0, height - region_size + 1, region_size):
        for x in range(0, width - region_size + 1, region_size):
            sx, sy = int(x / scale), int(y / scale)
            tissue_ratio = tissue[sy:sy + step, sx:sx + step].mean()
            if tissue_ratio > 0 and ink[sy:sy + step, sx:sx + step].mean() <= max_ink_ratio:
                positions.append((x, y))
                scores.append(hematoxylin[sy:sy + step, sx:sx + step].mean())
                tissue_ratios.append(tissue_ratio)

    # Keep regions with enough tissue; slides with only small tissue fragments have none, so for those
    # keep the regions with the most tissue instead
    keep = [i for i, t in enumerate(tissue_ratios) if t >= min_tissue_ratio]
    if not keep:
        keep = sorted(np.argsort(tissue_ratios)[::-1][:patches_per_slide])
    positions = [positions[i] for i in keep]
    scores = [scores[i] for i in keep]

    # Keep the most cellular regions (ties broken at random), listed in slide order
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(scores)), -np.array(scores)))
    chosen = sorted(order[:patches_per_slide])
    return [positions[i] for i in chosen]


def describe_regions(processor, model, images):
    """Describe a batch of images with MedGemma in one call."""
    messages = [[{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
                for image in images]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt", padding=True).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)  # greedy: same text every run
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    return [text.strip() for text in processor.batch_decode(new_tokens, skip_special_tokens=True)]


def embed_regions(processor, model, images):
    """One vector of 768 numbers per image: the mean of the image tokens from MedGemma's vision encoder."""
    inputs = processor.image_processor(images=images, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        tokens = model.model.vision_tower(pixel_values=inputs["pixel_values"].to(model.dtype),
                                          pixel_position_ids=inputs["image_position_ids"]).last_hidden_state
    per_image = tokens.split(inputs["num_soft_tokens_per_image"].tolist())
    return torch.stack([t.float().mean(dim=0) for t in per_image]).cpu()


def process_split(processor, model, split):
    """Save the report and the image vectors of every slide; whatever an earlier run already made is skipped."""
    for folder in (report_folder, embedding_folder):
        (folder / split).mkdir(parents=True, exist_ok=True)
    slides = pd.read_csv(dataset_folder / f"{split}_slides.csv")

    for i, slide_id in enumerate(slides["image_id"], start=1):
        report_file = report_folder / split / f"{slide_id}.csv"
        vector_file = embedding_folder / split / f"{slide_id}.pt"
        if report_file.exists() and vector_file.exists():
            continue

        slide = openslide.OpenSlide(dataset_folder / split / f"{slide_id}.tiff")
        positions = find_regions(slide)
        print(f"{split} slide {i}/{len(slides)}: {slide_id}, {len(positions)} regions", flush=True)
        need_report, need_vectors = not report_file.exists(), not vector_file.exists()
        descriptions, vectors = [], []
        for start in range(0, len(positions), batch_size):
            batch = positions[start:start + batch_size]
            images = [slide.read_region(p, 0, (region_size, region_size)).convert("RGB") for p in batch]
            if need_report:
                descriptions += describe_regions(processor, model, images)
            if need_vectors:
                vectors.append(embed_regions(processor, model, images))

        # Save once the whole slide is done
        if need_report:
            rows = [{"slide_id": slide_id, "x": x, "y": y, "description": d}
                    for (x, y), d in zip(positions, descriptions)]
            pd.DataFrame(rows).to_csv(report_file, index=False)
        if need_vectors:
            torch.save(torch.cat(vectors), vector_file)


if __name__ == "__main__":
    processor, model = load_model()
    for split in ["train", "test"]:
        process_split(processor, model, split)
