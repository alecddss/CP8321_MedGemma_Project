import pandas as pd
from pathlib import Path

# Paths
report_folder = Path("outputs/reports")
labels_file = Path("PANDA_dataset/train.csv")
output_file = Path("outputs/slide_reports.csv")

# Load original slide labels
labels = pd.read_csv(labels_file)
labels = labels[["image_id", "isup_grade"]]
labels = labels.rename(columns={"image_id": "slide_id"})

# Combine patch descriptions for every slide
slide_reports = [] # Holds the reports for each slide

for report_file in sorted(report_folder.glob("*_reports.csv")):
    reports = pd.read_csv(report_file)

    slide_id = reports["slide_id"].iloc[0] # Get the slide id from the first row

    # Aggregates the descriptions into one
    combined_report = "\n\n".join(
        reports["description"].dropna().astype(str)
    )

    # Adding the newly aggregated report to the list
    slide_reports.append({
        "slide_id": slide_id,
        "report": combined_report
    })

# Turn the slide_reports list into a dataframe
slide_reports = pd.DataFrame(slide_reports)

# Match the ISUP grades from the original dataset to the aggregated report
final_data = slide_reports.merge(
    labels,
    on="slide_id",
    how="left",
    validate="one_to_one"
)

# Check results
print(f"Slides processed: {len(final_data)}")
print(f"Missing ISUP labels: {final_data['isup_grade'].isna().sum()}")

# Save final dataset
final_data.to_csv(output_file, index=False)

print(f"\nSaved to: {output_file}")
