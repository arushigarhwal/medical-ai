import os, json
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import analyze_medical_image

input_folder = "data/images"   # All your report images here
output_file = "data/predictions.json"

results = []

for file in os.listdir(input_folder):
    if file.lower().endswith((".png", ".jpg", ".jpeg")):
        path = os.path.join(input_folder, file)
        print(f"Analyzing {file} ...")
        report = analyze_medical_image(path)
        results.append({
            "Report_ID": os.path.splitext(file)[0],
            "Prediction": report
        })

json.dump(results, open(output_file, "w"), indent=2)
print(f"\n✅ All predictions saved to {output_file}")
