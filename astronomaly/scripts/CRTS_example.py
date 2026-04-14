# An example for the CRTS data
from astronomaly.data_management import light_curve_reader
from astronomaly.postprocessing import scaling
from astronomaly.anomaly_detection import isolation_forest, human_loop_learning
from astronomaly.visualisation import umap_plot
import os
import pandas as pd

# Root directory for data
data_dir = os.path.join(os.getcwd(), "example_data")
lc_path = os.path.join(data_dir, "CRTS", "CRTS_subset_500.csv")

# Where output should be stored
output_dir = os.path.join(data_dir, "astronomaly_output", "CRTS", "")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

display_transform_function = []
# Change this to false to automatically use previously run features
force_rerun = False


def run_pipeline():
    """
    Any script passed to the Astronomaly server must implement this function.
    run_pipeline must return a dictionary that contains the keys listed below.

    Parameters
    ----------

    Returns
    -------
    pipeline_dict : dictionary
        Dictionary containing all relevant data. Keys must include:
        'dataset' - an astronomaly Dataset object
        'features' - pd.DataFrame containing the features
        'anomaly_scores' - pd.DataFrame with a column 'score' with the anomaly
        scores
        'visualisation' - pd.DataFrame with two columns for visualisation
        (e.g. TSNE or UMAP)
        'active_learning' - an object that inherits from BasePipeline and will
        run the human-in-the-loop learning when requested

    """

    # This creates the object that manages the data
    lc_dataset = light_curve_reader.LightCurveDataset(
        filename=lc_path,
        data_dict={"id": 0, "time": 4, "mag": 2, "mag_err": 3},
        output_dir=output_dir,
    )

    # Pre-extracted features ship with the repo; feets is no longer
    # compatible with current dependencies so we read from file.
    print("Reading features from file...")
    features = pd.read_parquet(
        os.path.join(data_dir, "CRTS", "Feets_Features_output.parquet")
    )

    # Now we rescale the features using the same procedure of first creating
    # the pipeline object, then running it on the feature set
    pipeline_scaler = scaling.FeatureScaler(
        force_rerun=force_rerun, output_dir=output_dir
    )
    features = pipeline_scaler.run(features)

    # The actual anomaly detection is called in the same way by creating an
    # Iforest pipeline object then running it
    pipeline_iforest = isolation_forest.IforestAlgorithm(
        force_rerun=force_rerun, output_dir=output_dir
    )
    anomalies = pipeline_iforest.run(features)

    # We convert the scores onto a range of 0-5
    pipeline_score_converter = human_loop_learning.ScoreConverter(
        force_rerun=force_rerun, output_dir=output_dir
    )
    anomalies = pipeline_score_converter.run(anomalies)

    try:
        # Restore labels and active learning columns from a previous session
        # so that ranking state survives kernel restarts.
        df = pd.read_csv(
            os.path.join(output_dir, "ml_scores.csv"),
            index_col=0,
            dtype={"human_label": "int"},
        )
        df.index = df.index.astype("str")

        if len(anomalies) == len(df):
            new_cols = [c for c in df.columns if c not in anomalies.columns]
            if new_cols:
                anomalies = pd.concat((anomalies, df[new_cols]), axis=1, join="inner")
    except FileNotFoundError:
        pass

    # This is the active learning object that will be run on demand by the
    # frontend
    pipeline_active_learning = human_loop_learning.NeighbourScore(
        alpha=1, output_dir=output_dir
    )

    # We use UMAP for visualisation which is run in the same way as other parts
    # of the pipeline.
    pipeline_umap = umap_plot.UMAP_Plot(force_rerun=force_rerun, output_dir=output_dir)
    vis_plot = pipeline_umap.run(features)

    # The run_pipeline function must return a dictionary with these keywords
    return {
        "dataset": lc_dataset,
        "features": features,
        "anomaly_scores": anomalies,
        "visualisation": vis_plot,
        "active_learning": pipeline_active_learning,
    }
