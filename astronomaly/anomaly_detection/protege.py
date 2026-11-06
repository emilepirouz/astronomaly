import pickle
from os import path
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import ndtr
from scipy.spatial.distance import cdist, pdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    Hyperparameter, Kernel, NormalizedKernelMixin, StationaryKernelMixin,
    WhiteKernel)
from astronomaly.base.base_pipeline import PipelineStage


class WhitenedMatern(StationaryKernelMixin, NormalizedKernelMixin, Kernel):
    """
    Matern 3/2 kernel whose distance is computed in a partially whitened
    input space: component j is divided by sigma_j ** whiten, where sigma
    holds the pool's component standard deviations. The exponent whiten is
    fitted by marginal likelihood with the length scale, on a linear scale
    so that the search starts at 0, the plain kernel; at 1 every component
    weighs alike (Pirouz et al. 2026, Sec. 5.2).
    """

    def __init__(self, sigma, length_scale=1.0,
                 length_scale_bounds=(1e-5, 1e5), whiten=0.0,
                 whiten_bounds=(0.0, 1.0)):
        self.sigma = sigma
        self.length_scale = length_scale
        self.length_scale_bounds = length_scale_bounds
        self.whiten = whiten
        self.whiten_bounds = whiten_bounds

    @property
    def hyperparameter_length_scale(self):
        return Hyperparameter('length_scale', 'numeric',
                              self.length_scale_bounds)

    @property
    def hyperparameter_whiten(self):
        return Hyperparameter('whiten', 'numeric', self.whiten_bounds)

    @property
    def theta(self):
        theta = []
        if not self.hyperparameter_length_scale.fixed:
            theta.append(np.log(self.length_scale))
        if not self.hyperparameter_whiten.fixed:
            theta.append(self.whiten)
        return np.array(theta)

    @theta.setter
    def theta(self, theta):
        theta = list(theta)
        if not self.hyperparameter_length_scale.fixed:
            self.length_scale = np.exp(theta.pop(0))
        if not self.hyperparameter_whiten.fixed:
            self.whiten = theta.pop(0)

    @property
    def bounds(self):
        bounds = []
        if not self.hyperparameter_length_scale.fixed:
            bounds.append(np.log(self.length_scale_bounds))
        if not self.hyperparameter_whiten.fixed:
            bounds.append(self.whiten_bounds)
        return np.array(bounds, dtype=float).reshape(-1, 2)

    def __call__(self, X, Y=None, eval_gradient=False):
        scale = np.asarray(self.sigma) ** self.whiten
        X = np.asarray(X, dtype=float) / scale
        Y = X if Y is None else np.asarray(Y, dtype=float) / scale
        if not eval_gradient:
            u = np.sqrt(3) * cdist(X, Y) / self.length_scale
            return (1 + u) * np.exp(-u)
        sq = (X[:, None, :] - Y[None, :, :]) ** 2
        u = np.sqrt(3) * np.sqrt(sq.sum(axis=2)) / self.length_scale
        K = (1 + u) * np.exp(-u)
        gradient = []
        if not self.hyperparameter_length_scale.fixed:
            gradient.append(u ** 2 * np.exp(-u))
        if not self.hyperparameter_whiten.fixed:
            gradient.append(3 / self.length_scale ** 2 * np.exp(-u)
                            * (sq * np.log(self.sigma)).sum(axis=2))
        return K, np.dstack(gradient)

    def __repr__(self):
        return '{0}(length_scale={1:.3g}, whiten={2:.3g})'.format(
            self.__class__.__name__, self.length_scale, self.whiten)


def expected_improvement(mean, std, max_val, tradeoff):
    """
    Expected improvement (modAL's max_EI); where std is zero, its limit
    max(mean - max_val - tradeoff, 0).
    """
    improve = mean - max_val - tradeoff
    with np.errstate(divide='ignore', invalid='ignore'):
        z = improve / std
        ei = improve * ndtr(z) + std * norm.pdf(z)
    return np.where(std > 0, ei, np.maximum(improve, 0))


class GaussianProcess(PipelineStage):

    def __init__(
        self, features, ei_tradeoff=0.5, column_to_sort_by='acquisition',
        show_unlabelled_first=True, **kwargs):
        """
        Runs a Gaussian process regression algorithm to automatically find 
        regions of interest without first running an anomaly detection 
        algorithm.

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
            # Start the length-scale search at the labelled sources' median
            # separation (Pirouz 2026, Sec. 5.1)
            length_scale = np.median(pdist(X_labelled.to_numpy()))
            # The farthest-first seeds fix only a lower bound on the length
            # scale, so the whitening exponent is held at 0 on the first fit
            # of a session (Pirouz et al. 2026, Sec. 5.2)
            kernel = WhitenedMatern(
                features.to_numpy().std(axis=0), length_scale=length_scale,
                whiten_bounds='fixed' if self.estimator is None else (0., 1.)
            ) + WhiteKernel()
            self.estimator = GaussianProcessRegressor(kernel=kernel)
            self.estimator.fit(X_labelled, y_labelled)
            scores, std = self.estimator.predict(features, return_std=True)
            max_val = np.max(y_labelled)

            acq = expected_improvement(scores, std, max_val,
                                       self.ei_tradeoff)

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
    """
    Protege with a 200-tree random forest as the scorer; the uncertainty is
    the spread of the per-tree predictions (Pirouz 2026, Sec. 5.2).
    """

    def __init__(self, features, ei_tradeoff=0.5, **kwargs):
        super().__init__(ei_tradeoff=ei_tradeoff, **kwargs)
        self.ei_tradeoff = ei_tradeoff

    def combine_data_frames(self, features, ml_df):
        return pd.concat((features, ml_df), axis=1, join='inner')

    def _execute_function(self, data):
        labels = data['human_label']
        labelled = labels != -1
        features = data.drop(columns=['human_label', 'score',
                                      'trained_score', 'acquisition'],
                             errors='ignore').to_numpy()
        forest = RandomForestRegressor(n_estimators=200, max_features='sqrt',
                                       random_state=0)
        forest.fit(features[labelled], labels[labelled])
        per_tree = np.stack([t.predict(features) for t in forest.estimators_])
        scores = per_tree.mean(axis=0)
        acq = expected_improvement(scores, per_tree.std(axis=0),
                                   labels[labelled].max(), self.ei_tradeoff)
        return pd.DataFrame({'score': scores, 'trained_score': scores,
                             'acquisition': acq}, index=data.index)
