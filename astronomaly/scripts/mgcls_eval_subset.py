# MGCLS radio sources (1031-source evaluation subset) with pre-extracted ms3
# BYOL features and Protege. No feature extraction, CPU only. Runs on ilifu
# or on the local copies of the cluster artefacts (the subset's 20 FITS and
# the BYOL parquet).
from astronomaly.data_management import image_reader
from astronomaly.preprocessing import image_preprocessing
from astronomaly.anomaly_detection import protege
from astronomaly.dimensionality_reduction import pca
from astronomaly.visualisation import umap_plot
from astronomaly.utils.utils import furthest_point_initial_selection
import os
import pandas as pd

catalogue_file = os.path.join(
    os.getcwd(), 'notebooks', 'data', 'protege_catalogue.csv')

if os.path.isdir('/idia'):
    image_dir = '/idia/projects/camil/Xavier/full_resolution'
    byol_parquet = os.path.expanduser(
        '~/workspace/astronomaly_output/mgcls_byol_ms3_r3/'
        'BYOL_Features.parquet')
    output_dir = os.path.expanduser(
        '~/workspace/astronomaly_output/mgcls_frontend_ms3/')
else:
    image_dir = os.path.expanduser('~/tg7/ilifu_backup/mgcls_fits')
    byol_parquet = os.path.expanduser(
        '~/tg7/ilifu_backup/mgcls_byol_ms3_r3/BYOL_Features.parquet')
    output_dir = os.path.expanduser(
        '~/tg7/astronomaly_output/mgcls_frontend_ms3/')

os.makedirs(output_dir, exist_ok=True)

display_transform_function = [image_preprocessing.image_transform_scale]

force_rerun = False


def eval_catalogue():
    """The evaluation subset, its image names matched to the FITS on disk."""
    catalogue = pd.read_csv(catalogue_file).rename(
        columns={'obj_size_pixels': 'obj_size'})

    catalogue = catalogue[catalogue['evaluation_subset_author_ML_score'] != -1]

    # Match catalogue image names to the on-disk basenames (case differs)
    on_disk = {f.lower(): f for f in os.listdir(image_dir)
               if f.lower().endswith('.fits')}
    catalogue['original_image'] = catalogue['original_image'].map(
        lambda n: on_disk.get(str(n).lower()))
    catalogue = catalogue[catalogue['original_image'].notna()]
    return catalogue.reset_index(drop=True)


def fits_dataset(catalogue):
    return image_reader.ImageDataset(
        directory=image_dir,
        window_size=128,
        adaptive_sizing=True,
        min_window_size=0,
        display_transform_function=display_transform_function,
        display_image_size=424,
        suppress_printing=True,
        output_dir=output_dir,
        catalogue=catalogue)


def run_pipeline():
    """Entry point called by the frontend's Controller."""

    catalogue = eval_catalogue()
    image_dataset = fits_dataset(catalogue)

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
