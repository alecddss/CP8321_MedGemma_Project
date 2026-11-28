import torch
import csv
from PIL import Image
from pathlib import Path
from transformers import AutoProcessor, AutoModelForMultimodalLM

# Model configuration
model_id = "google/medgemma-1.5-4b-it"

# Paths
patch_folder = Path("outputs/patches")
output_folder = Path("outputs/reports")

# Setting max tokens
max_new_tokens = 250

# Loading MedGemma
print("Loading processor...")
processor = AutoProcessor.from_pretrained(model_id)

print("Loading MedGemma...")
model = AutoModelForMultimodalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16, # using bfloat16 to allow the model to run on my graphics card (speeds up process)
    device_map="auto"
)

print("\nMedGemma loaded successfully!")

# Finding all slide folders
slide_folders = sorted(
    folder for folder in patch_folder.iterdir() if folder.is_dir()
)

print(f"Found {len(slide_folders)} slides.")

# Processing each slide
for slide_folder in slide_folders:
    slide_id = slide_folder.name
    output_file = output_folder / f"{slide_id}_reports.csv"

    # Checking which patches have already been processed, to save time when re-running the program
    processed_patches = set()
    if output_file.exists():
        with open(output_file, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            processed_patches = {
                row["patch_id"] for row in reader
            }

    # Finding remaining patches to process
    patches = sorted(slide_folder.glob("*.jpg"))
    remaining = [
        patch for patch in patches
        if patch.stem not in processed_patches
    ]

    print(f"\nSlide: {slide_id}")
    print(f"Total patches: {len(patches)}")
    print(f"Already processed: {len(processed_patches)}")
    print(f"Remaining: {len(remaining)}")

    if not remaining:
        print("All patches already processed. Skipping slide.")
        continue

    # Opening output file in append mode to allow adding to the file without overwriting it
    file_exists = output_file.exists()
    with open(output_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["slide_id", "patch_id", "description"] # Slide id, patch id, and MedGemma description
        )

        if not file_exists:
            writer.writeheader()

        for index, patch_path in enumerate(remaining, start=1):
            print(
                f"Processing patch {index}/{len(remaining)}: "
                f"{patch_path.name}"
            )

            # Opening the image
            try:
                image = Image.open(patch_path).convert("RGB")

                # Instructing MedGemma to create a description. Important to ask for an objective description.
                # Moreover, we do not want MedGemma to assign a cancer grade, as that is what our project will predict later.
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {
                                "type": "text",
                                "text": (
                                    "Describe the histopathological features visible in this prostate tissue image."
                                    " Focus on tissue architecture, glandular structures, cellular appearance, and "
                                    "surrounding stroma. Provide an objective description of the visible findings. "
                                    "Do not assign a cancer grade."
                                )
                            }
                        ]
                    }
                ]

                # MedGemma inputs
                inputs = processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt"
                ).to(model.device, dtype=torch.bfloat16)

                # Generating the description
                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False
                    )

                # Decoding the generated description to be readable
                description = processor.decode(
                    outputs[0][inputs["input_ids"].shape[-1]:],
                    skip_special_tokens=True
                )

                writer.writerow({
                    "slide_id": slide_id,
                    "patch_id": patch_path.stem,
                    "description": description
                })

                # Save each result immediately
                f.flush()

                print("Description generated and saved.")

            except Exception as e:
                print(f"Error processing {patch_path.name}: {e}")

print("\nAll slides processed!")
print(f"Reports saved to: {output_folder}")
