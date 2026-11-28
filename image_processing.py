import openslide
import cv2
import numpy as np
from pathlib import Path

# Paths
dataset_folder = Path("PANDA_dataset")
image_folder = dataset_folder / "train_images"
output_folder = Path("outputs/patches")

# Settings
patch_size = 512           # Dimensions of the patch (512 x 512 pixels)
background_threshold = 220 # Determines what pixel intensity to assume is background (220 or higher = background)
min_tissue_ratio = 0.5     # Keep patches if less than 50% of the patch is background

# Find all WSI images
image_paths = sorted(image_folder.glob("*.tiff"))
print(f"Found {len(image_paths)} WSI images.")

# Processing each slide
for image_path in image_paths:
    slide_id = image_path.stem # This returns the slide id without the .tiff file extension

    print(f"\nProcessing slide: {slide_id}")

    # Opening the slide and retrieving the dimensions of the image
    slide = openslide.OpenSlide(str(image_path))
    width, height = slide.dimensions

    # Creating a separate folder for each slide
    slide_output = output_folder / slide_id
    slide_output.mkdir(parents=True, exist_ok=True)

    patch_count = 0

    # Diving the slides into patches
    for y in range(0, height - patch_size + 1, patch_size):
        for x in range(0, width - patch_size + 1, patch_size):
            patch = slide.read_region(
                (x, y), 0, (patch_size, patch_size)
            ).convert("RGB")

            patch_array = np.array(patch)
            gray = cv2.cvtColor(
                patch_array, cv2.COLOR_RGB2GRAY
            )

            tissue_ratio = np.mean(gray < background_threshold)

            if tissue_ratio < min_tissue_ratio:
                continue

            patch_path = slide_output / f"patch_{patch_count:04d}.jpg"
            patch.save(patch_path, quality=95)
            patch_count += 1

    slide.close()

    print(f"Extracted {patch_count} patches.")

print("\nAll slides processed!")
