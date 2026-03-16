"""Create an aligned dataset CSV by joining filtered metadata with preprocessed image paths.

Usage:
    python -m v2.scripts.prepare_dataset
    python -m v2.scripts.prepare_dataset --dataset quidel
    python -m v2.scripts.prepare_dataset --dataset access_bio
    python -m v2.scripts.prepare_dataset --dataset quidel_6class

Outputs:
    data/preprocessed_quidel_images/aligned_dataset.csv
    data/preprocessed_access_bio_images/aligned_dataset.csv
    data/preprocessed_quidel_images/aligned_dataset_6class.csv
    Columns: processed_path, dilution, concentration_ngml, log2_concentration
"""

import argparse

import numpy as np
import pandas as pd

CONCENTRATION_MAP = {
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

EPSILON = 0.001


def prepare_dataset(
    project_ids,
    output_csv,
    processed_images_csv,
    problematic_rdt_ids=None,
    require_positive_control=True,
):
    """Create an aligned dataset CSV for the given project configuration.

    Parameters
    ----------
    project_ids : list[str]
        project_id values to keep from the metadata CSV.
    output_csv : str
        Path to write the resulting aligned dataset CSV.
    processed_images_csv : str
        Path to the processed_images.csv produced by preprocessing.
    problematic_rdt_ids : list[str] | None
        rdt_id strings to exclude (rows whose notes contain "replace" are kept).
        Pass None to skip this filtering step.
    require_positive_control : bool
        If True, keep only rows where control_line maps to "positive".
    """
    # ---- Load source data ----
    metadata = pd.read_csv("data/2022-05-uw-photos-metadata.csv")
    path_mapping = pd.read_csv(processed_images_csv)

    print(f"Metadata rows: {len(metadata)}")
    print(f"Path mapping rows: {len(path_mapping)}")

    # ---- Filter by project_ids ----
    dfq = metadata[metadata["project_id"].isin(project_ids)].reset_index(drop=True)
    print(f"After project_id filter: {len(dfq)}")

    # ---- Remove problematic rdt_ids (excluding 'replace' notes) ----
    if problematic_rdt_ids is not None:
        dfq["rdt_id"] = dfq["rdt_id"].astype(str).str.strip()

        to_remove = dfq[
            (dfq["rdt_id"].isin(problematic_rdt_ids))
            & (~dfq["notes"].str.contains("replace", case=False, na=False))
        ]
        print(
            f"Removing {len(to_remove)} rows with problematic rdt_ids "
            f"({', '.join(problematic_rdt_ids)})"
        )
        dfq = dfq.drop(to_remove.index).reset_index(drop=True)
        print(f"After removing problematic rdt_ids: {len(dfq)}")

    # ---- Map control_line labels ----
    control_line_map = {
        "true": "positive",
        "false": "negative",
        "saturated": "positive",
    }
    dfq["control_line"] = (
        dfq["control_line"].map(control_line_map).fillna(dfq["control_line"])
    )

    # ---- Keep only positive control_line (if required) ----
    if require_positive_control:
        dfq = dfq[dfq["control_line"] == "positive"].reset_index(drop=True)
        print(f"After control_line == 'positive' filter: {len(dfq)}")

    # ---- Join with path mapping ----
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
    matched["concentration_ngml"] = matched["dilution"].map(CONCENTRATION_MAP)
    matched["log2_concentration"] = np.log2(matched["concentration_ngml"] + EPSILON)

    # ---- Select output columns and save ----
    output = matched[
        ["processed_path", "dilution", "concentration_ngml", "log2_concentration"]
    ]
    output.to_csv(output_csv, index=False)
    print(f"\nSaved aligned dataset to {output_csv}")
    print(f"Total rows: {len(output)}")

    # ---- Class distribution ----
    print("\nClass distribution (dilution):")
    dist = output["dilution"].value_counts().sort_index()
    for dilution, count in dist.items():
        conc = CONCENTRATION_MAP.get(dilution, "?")
        print(f"  dilution={dilution} (conc={conc} ng/mL): {count} samples")

    return output


def main():
    """Run prepare_dataset with Quidel defaults (backward-compatible entry point)."""
    prepare_dataset(
        project_ids=["uw-quidel-covid-2021"],
        output_csv="data/preprocessed_quidel_images/aligned_dataset.csv",
        processed_images_csv="data/preprocessed_quidel_images/processed_images.csv",
        problematic_rdt_ids=["46", "47"],
        require_positive_control=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare an aligned dataset CSV for a given RDT project."
    )
    parser.add_argument(
        "--dataset",
        choices=["quidel", "access_bio", "quidel_6class"],
        default="quidel",
        help="Which dataset configuration to build (default: quidel).",
    )
    args = parser.parse_args()

    if args.dataset == "quidel":
        prepare_dataset(
            project_ids=["uw-quidel-covid-2021"],
            output_csv="data/preprocessed_quidel_images/aligned_dataset.csv",
            processed_images_csv="data/preprocessed_quidel_images/processed_images.csv",
            problematic_rdt_ids=["46", "47"],
        )

    elif args.dataset == "access_bio":
        prepare_dataset(
            project_ids=["uw-access-bio", "uw-access-bio-2"],
            output_csv="data/preprocessed_access_bio_images/aligned_dataset.csv",
            processed_images_csv="data/preprocessed_access_bio_images/processed_images.csv",
            problematic_rdt_ids=None,
        )

    elif args.dataset == "quidel_6class":
        output_csv = "data/preprocessed_quidel_images/aligned_dataset_6class.csv"
        prepare_dataset(
            project_ids=["uw-quidel-covid-2021"],
            output_csv=output_csv,
            processed_images_csv="data/preprocessed_quidel_images/processed_images.csv",
            problematic_rdt_ids=["46", "47"],
        )

        # Post-filter: keep only dilutions 0-5
        df = pd.read_csv(output_csv)
        before = len(df)
        df = df[df["dilution"].isin(range(6))].reset_index(drop=True)
        df.to_csv(output_csv, index=False)
        print(f"\n6-class post-filter: {before} -> {len(df)} rows (dilutions 0-5)")

        print("\n6-class distribution:")
        dist = df["dilution"].value_counts().sort_index()
        for dilution, count in dist.items():
            conc = CONCENTRATION_MAP.get(dilution, "?")
            print(f"  dilution={dilution} (conc={conc} ng/mL): {count} samples")
