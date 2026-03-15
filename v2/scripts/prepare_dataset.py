"""Create an aligned dataset CSV by joining filtered metadata with preprocessed image paths.

Usage:
    python -m v2.scripts.prepare_dataset

Outputs:
    data/preprocessed_quidel_images/aligned_dataset.csv
    Columns: processed_path, dilution, concentration_ngml, log2_concentration
"""

import numpy as np
import pandas as pd


def main():
    # ---- Load source data ----
    metadata = pd.read_csv("data/2022-05-uw-photos-metadata.csv")
    path_mapping = pd.read_csv("data/preprocessed_quidel_images/processed_images.csv")

    print(f"Metadata rows: {len(metadata)}")
    print(f"Path mapping rows: {len(path_mapping)}")

    # ---- Filter for Quidel project ----
    dfq = metadata[metadata["project_id"] == "uw-quidel-covid-2021"].reset_index(drop=True)
    print(f"After project_id filter: {len(dfq)}")

    # ---- Remove problematic rdt_ids 46, 47 (excluding 'replace' notes) ----
    dfq["rdt_id"] = dfq["rdt_id"].astype(str).str.strip()
    problematic_ids = ["46", "47"]

    to_remove = dfq[
        (dfq["rdt_id"].isin(problematic_ids))
        & (~dfq["notes"].str.contains("replace", case=False, na=False))
    ]
    print(f"Removing {len(to_remove)} rows with problematic rdt_ids (46, 47)")
    dfq = dfq.drop(to_remove.index).reset_index(drop=True)
    print(f"After removing problematic rdt_ids: {len(dfq)}")

    # ---- Map control_line labels ----
    control_line_map = {
        "true": "positive",
        "false": "negative",
        "saturated": "positive",
    }
    dfq["control_line"] = dfq["control_line"].map(control_line_map).fillna(dfq["control_line"])

    # ---- Keep only positive control_line ----
    dfq = dfq[dfq["control_line"] == "positive"].reset_index(drop=True)
    print(f"After control_line == 'positive' filter: {len(dfq)}")

    # ---- Join with path mapping ----
    # The original_path in processed_images.csv is just the filename (photo_uid)
    matched = dfq.merge(
        path_mapping,
        left_on="photo_uid",
        right_on="original_path",
        how="inner",
    )

    unmatched_metadata = len(dfq) - len(matched)
    unmatched_paths = len(path_mapping) - len(
        path_mapping[path_mapping["original_path"].isin(dfq["photo_uid"])]
    )

    print(f"\nMatched rows: {len(matched)}")
    print(f"Unmatched metadata rows (no processed image): {unmatched_metadata}")
    print(f"Unmatched processed images (not in filtered metadata): {unmatched_paths}")

    # ---- Create concentration columns ----
    concentration_map = {
        0: 0.0,
        1: 10.0,
        2: 5.0,
        3: 2.5,
        4: 1.25,
        5: 0.625,
        6: 0.3125,
        7: 0.156,
        8: 0.078,
        9: 0.0195,
        10: 0.009765625,
    }
    epsilon = 0.001

    matched["concentration_ngml"] = matched["dilution"].map(concentration_map)
    matched["log2_concentration"] = np.log2(matched["concentration_ngml"] + epsilon)

    # ---- Select output columns and save ----
    output = matched[["processed_path", "dilution", "concentration_ngml", "log2_concentration"]]
    output_path = "data/preprocessed_quidel_images/aligned_dataset.csv"
    output.to_csv(output_path, index=False)
    print(f"\nSaved aligned dataset to {output_path}")
    print(f"Total rows: {len(output)}")

    # ---- Class distribution ----
    print("\nClass distribution (dilution):")
    dist = output["dilution"].value_counts().sort_index()
    for dilution, count in dist.items():
        conc = concentration_map.get(dilution, "?")
        print(f"  dilution={dilution} (conc={conc} ng/mL): {count} samples")


if __name__ == "__main__":
    main()
