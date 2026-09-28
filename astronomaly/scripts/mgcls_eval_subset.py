# MGCLS radio sources (1031-source evaluation subset) with pre-extracted ms3
# BYOL features and Protege. Runs on ilifu; no feature extraction, CPU only.
from astronomaly.data_management import image_reader
from astronomaly.preprocessing import image_preprocessing
from astronomaly.anomaly_detection import protege
from astronomaly.dimensionality_reduction import pca
from astronomaly.visualisation import umap_plot
from astronomaly.utils.utils import furthest_point_initial_selection
import os
import pandas as pd

image_dir = '/idia/projects/camil/Xavier/full_resolution'

catalogue_file = os.path.join(
    os.getcwd(), 'notebooks', 'data', 'protege_catalogue.csv')

byol_parquet = os.path.expanduser(
    '~/workspace/astronomaly_output/mgcls_byol_ms3/BYOL_Features.parquet')

output_dir = os.path.expanduser(
    '~/workspace/astronomaly_output/mgcls_frontend_ms3/')

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

display_transform_function = [image_preprocessing.image_transform_scale]

force_rerun = False


def run_pipeline():
    """
    Entry point called by the frontend. Returns the pipeline products as a
    dictionary; 'anomaly_scores' must carry a 'score' column, and
    'visualisation' is a two-column embedding for the plot.
    """

    catalogue = pd.read_csv(catalogue_file).rename(
        columns={'obj_size_pixels': 'obj_size'})

    catalogue = catalogue[catalogue['evaluation_subset_author_ML_score'] != -1]

    # Match catalogue image names to the on-disk basenames (case differs)
    on_disk = {f.lower(): f for f in os.listdir(image_dir)
               if f.lower().endswith('.fits')}
    catalogue['original_image'] = catalogue['original_image'].map(
        lambda n: on_disk.get(str(n).lower()))
    catalogue = catalogue[catalogue['original_image'].notna()]
    catalogue = catalogue.reset_index(drop=True)

    image_dataset = image_reader.ImageDataset(
        directory=image_dir,
        window_size=128,
        adaptive_sizing=True,
        min_window_size=0,
        plot_square=False,
        display_transform_function=display_transform_function,
        display_image_size=424,
        display_interpolation=None,
        context_factor=5,
        suppress_printing=True,
        output_dir=output_dir,
        catalogue=catalogue)

    features_byol = pd.read_parquet(byol_parquet)

    pipeline_pca = pca.PCA_Decomposer(
        n_components=52, output_dir=output_dir, force_rerun=force_rerun)
    features = pipeline_pca.run(features_byol)
    # PCA is fitted on all 6095 sources, then cut to the subset
    features = features.loc[catalogue['objid']]

    anomalies = furthest_point_initial_selection(features, 10)

    pipeline_active_learning = protege.GaussianProcess(
        features, output_dir=output_dir, force_rerun=force_rerun, ei_tradeoff=3
    )

    try:
        # Restore labels the frontend persisted in earlier sessions
        if 'human_label' not in anomalies.columns:
            df = pd.read_csv(
                os.path.join(output_dir, 'ml_scores.csv'),
                index_col=0,
                dtype={'human_label': 'int'})
            df.index = df.index.astype('str')

            if len(anomalies) == len(df):
                anomalies = pd.concat(
                    (anomalies, df['human_label']), axis=1, join='inner')
    except FileNotFoundError:
        pass

    pipeline_umap = umap_plot.UMAP_Plot(
        force_rerun=False,
        output_dir=output_dir)
    vis_plot = pipeline_umap.run(features)

    return {'dataset': image_dataset,
            'features': features,
            'anomaly_scores': anomalies,
            'visualisation': vis_plot,
            'active_learning': pipeline_active_learning}
