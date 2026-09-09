import pickle
from os import path
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import ndtr
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel, Matern
from astronomaly.base.base_pipeline import PipelineStage


def expected_improvement(mean, std, max_val, tradeoff):
    """
    Expected improvement acquisition function, as used in Walmsley et al.
    2022. Formula from
    https://modal-python.readthedocs.io/en/latest/_modules/modAL/acquisition.html#max_EI

    Where std is exactly zero (possible for ensemble scorers when all
    members agree) the analytic limit max(mean - max_val - tradeoff, 0)
    is used instead.

    Parameters
    ----------
    mean : np.ndarray
        The predicted mean from the scorer
    std : np.ndarray
        The predicted standard deviation from the scorer
    max_val : float
        The current maximum user score seen so far
    tradeoff : float
        Exploration-exploitation trade off; higher values favour
        high-uncertainty sources
    """
    improve = mean - max_val - tradeoff
    with np.errstate(divide='ignore', invalid='ignore'):
        z = improve / std
        ei = improve * ndtr(z) + std * norm.pdf(z)
    return np.where(std > 0, ei, np.maximum(improve, 0))


def greedy_acquisition(mean, std):
    """
    Parameter-free acquisition: query in order of predicted score, breaking
    exact score ties by uncertainty (higher disagreement first). Returns a
    rank array where a larger value means queried earlier.

    Parameters
    ----------
    mean : np.ndarray
        The predicted mean from the scorer
    std : np.ndarray
        The predicted standard deviation from the scorer
    """
    order = np.lexsort((std, mean))
    ranks = np.empty(len(mean))
    ranks[order] = np.arange(len(mean))
    return ranks


class GaussianProcess(PipelineStage):

    def __init__(
        self, features, ei_tradeoff=0.5, acquisition='ei',
        column_to_sort_by='acquisition',
        show_unlabelled_first=True, **kwargs):
        """
        Runs a Gaussian process regression algorithm to automatically find
        regions of interest without first running an anomaly detection
        algorithm.

        acquisition : str, optional
            'ei' (expected improvement, default) or 'greedy' (query by
            predicted score, ties broken by uncertainty; ei_tradeoff unused).

        Parameters
        ----------
        features : pd.DataFrame
            The features on which the Gaussian process will be run. The human 
            labels can only be provided at runtime, but the features are not 
            expected to change.
        ei_tradeoff : float, optional
            The expected improvement trade off. Balances exploration against
            exploitation. Default is 0.5. 
        column_to_sort_by : str, optional
            The column to sort the sources by after training. Default for 
            Protege is 'acquisition'.
        show_unlabelled_first : bool, optional
            If True, unlabelled sources will be shown first. Default is True.
        """
        super().__init__(features=features, ei_tradeoff=ei_tradeoff, **kwargs)

        self.estimator = None
        self.features = features
        self.ei_tradeoff = ei_tradeoff
        self.acquisition = acquisition
        self.column_to_sort_by = column_to_sort_by
        self.show_unlabelled_first = show_unlabelled_first

    def save_estimator(self):
        """
        Stores the estimator object to the output directory to allow quick
        rerunning on new data.
        """
        if self.estimator is not None:
            f = open(path.join(self.output_dir, 'gp_estimator.pickle'), 'wb')
            pickle.dump(self.estimator, f)

    def EI(self, mean, std, max_val):
        """
        Calculates the expected improvement to use as an acquisition function.
        """
        return expected_improvement(mean, std, max_val, self.ei_tradeoff)

    def update(self, data):
        feature_cols = [col for col in data.columns.values if col not in
                        ['human_label', 
                         'score', 
                         'trained_score', 
                         'acquisition']]
        features = data[feature_cols]

        if 'human_label' in data.columns:
            labels = data['human_label']
        else:
            labels = [-1] * len(data)

        is_labelled = labels != -1
        y_labelled = labels[is_labelled]  
        X_labelled = features[is_labelled]

        # Allow the possibility of starting cold (no labels yet)
        if len(y_labelled) == 0:
            scores = [1] * len(data)
            acq = [1] * len(data)
        else:
            kernel = Matern() + WhiteKernel()
            self.estimator = GaussianProcessRegressor(kernel=kernel)
            self.estimator.fit(X_labelled, y_labelled)
            scores, std = self.estimator.predict(features, return_std=True)

            if self.acquisition == 'greedy':
                acq = greedy_acquisition(scores, std)
            else:
                acq = self.EI(scores, std, np.max(y_labelled))

            if self.save_output:  # from PipelineStage superclass
                self.save_estimator()

        # duplicate score as trained_score so astronomaly understands it is 
        # also post-human
        return pd.DataFrame(
            index=features.index, 
            data=np.stack([scores, scores, acq], axis=1),  
            columns=['score', 'trained_score', 'acquisition']
        )

    def combine_data_frames(self, features, ml_df):
        """
        Convenience function to correctly combine dataframes.
        """
        return pd.concat((features, ml_df), axis=1, join='inner')

    def _execute_function(self, features_with_labels):
        """
        Does the work in actually running estimator.

        Parameters
        ----------
        data : pd.DataFrame or similar
            The anomalies dataframe that must include the column human_labels.

        Returns
        -------
        pd.DataFrame
            Contains the same original index of the features input and the 
            anomaly scores. 

        """

        num_labels = (features_with_labels['human_label'] != -1).sum()
        print(f'Running GP regression with {num_labels} training points')
        gp_output = self.update(features_with_labels)
        # print('GP min max',
        #       gp_output.trained_score.min(),
        #       gp_output.trained_score.max())
        return gp_output


class RandomForest(PipelineStage):

    def __init__(
        self, features, ei_tradeoff=0.5, acquisition='ei',
        column_to_sort_by='acquisition',
        show_unlabelled_first=True, **kwargs):
        """
        Runs a random forest regression algorithm. The predicted score is the mean over the
        trees of the forest; the uncertainty is the standard deviation of
        the per-tree predictions (ensemble disagreement). The forest uses
        200 trees (as in Lochner & Rudnick 2025, Appendix C) with a fixed
        random state, so each refit is deterministic given the labelled set.

        acquisition : str, optional
            'ei' (expected improvement, default) or 'greedy' (query by
            predicted score, ties broken by uncertainty; ei_tradeoff unused).

        Parameters
        ----------
        features : pd.DataFrame
            The features on which the random forest will be run.
        ei_tradeoff : float, optional
            The expected improvement trade off. Balances exploration against
            exploitation. Default is 0.5.
        column_to_sort_by : str, optional
            The column to sort the sources by after training. Default for
            Protege is 'acquisition'.
        show_unlabelled_first : bool, optional
            If True, unlabelled sources will be shown first.
        """
        super().__init__(features=features, ei_tradeoff=ei_tradeoff, **kwargs)

        self.estimator = None
        self.features = features
        self.ei_tradeoff = ei_tradeoff
        self.acquisition = acquisition
        self.column_to_sort_by = column_to_sort_by
        self.show_unlabelled_first = show_unlabelled_first

    def save_estimator(self):
        """
        Stores the estimator object to the output directory to allow quick
        rerunning on new data.
        """
        if self.estimator is not None:
            f = open(path.join(self.output_dir, 'rf_estimator.pickle'), 'wb')
            pickle.dump(self.estimator, f)

    def update(self, data):
        feature_cols = [col for col in data.columns.values if col not in
                        ['human_label',
                         'score',
                         'trained_score',
                         'acquisition']]
        features = data[feature_cols]

        if 'human_label' in data.columns:
            labels = data['human_label']
        else:
            labels = [-1] * len(data)

        is_labelled = labels != -1
        y_labelled = labels[is_labelled]
        X_labelled = features[is_labelled]

        # Allow the possibility of starting cold (no labels yet)
        if len(y_labelled) == 0:
            scores = [1] * len(data)
            acq = [1] * len(data)
        else:
            self.estimator = RandomForestRegressor(
                n_estimators=200, random_state=0)
            self.estimator.fit(X_labelled.to_numpy(), y_labelled.to_numpy())
            per_tree = np.stack(
                [tree.predict(features.to_numpy())
                 for tree in self.estimator.estimators_])
            scores = per_tree.mean(axis=0)
            std = per_tree.std(axis=0)

            if self.acquisition == 'greedy':
                acq = greedy_acquisition(scores, std)
            else:
                acq = expected_improvement(
                    scores, std, np.max(y_labelled), self.ei_tradeoff)

            if self.save_output:  # from PipelineStage superclass
                self.save_estimator()

        # duplicate score as trained_score so astronomaly understands it is
        # also post-human
        return pd.DataFrame(
            index=features.index,
            data=np.stack([scores, scores, acq], axis=1),
            columns=['score', 'trained_score', 'acquisition']
        )

    def combine_data_frames(self, features, ml_df):
        """
        Convenience function to correctly combine dataframes.
        """
        return pd.concat((features, ml_df), axis=1, join='inner')

    def _execute_function(self, features_with_labels):
        """
        Does the work in actually running estimator.

        Parameters
        ----------
        data : pd.DataFrame or similar
            The anomalies dataframe that must include the column human_labels.

        Returns
        -------
        pd.DataFrame
            Contains the same original index of the features input and the
            anomaly scores.

        """

        num_labels = (features_with_labels['human_label'] != -1).sum()
        print(f'Running RF regression with {num_labels} training points')
        return self.update(features_with_labels)
