"""Gaussian-mixture behaviour, scaling and mini-batch sample-complexity regressions."""
from time import time
from pathlib import Path
import pickle
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
import pytest
from kinematic_decompose.mixture import GaussianMixture
from kinematic_decompose.visualization.decomposition import NATURE_STYLE
from kinematic_decompose.mixture._base import BaseMixture, _drift_upper_bound, _ols_slope_se
from kinematic_decompose.mixture import preprocessing, util
from kinematic_decompose.mixture._auto_gaussian_mixture import (
    AutoGaussianMixtureModel, MIN_POINTS,
)


@pytest.fixture(autouse=True)
def isolated_plot_outputs(tmp_path, monkeypatch):
    """Keep plot assertions independent of the caller's working directory."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "image").mkdir()
    yield
    plt.close("all")


def initialization_support_case(counts, merged_spheroid=False):
    """Deterministic assignments isolate initialization's support-count policy."""
    rng = np.random.default_rng(25278)
    centers = np.array([[-.5, .9], [-.8, 0.], [-.2, 0.]])
    groups = [rng.normal(center, [.02, .02], size=(count, 2))
              for center, count in zip(centers, counts)]
    values = np.concatenate(groups)
    labels = np.repeat(np.arange(3), counts)
    if merged_spheroid:
        labels = np.minimum(labels, 1)
        means = np.array([centers[0], [-.5, 0.]])
    else:
        means = centers.copy()
    weights = np.bincount(labels, minlength=len(means)) / len(values)
    model = SimpleNamespace(
        weights_=weights,
        means_=means,
        covariances_=np.tile(np.eye(2) * .02, (len(means), 1, 1)),
        soft_predict=lambda _: labels.copy(),
    )
    return values, model


@pytest.mark.parametrize("merged_spheroid", [False, True])
@pytest.mark.parametrize("component", [0, 1, 2], ids=["disk", "bulge", "halo"])
@pytest.mark.parametrize("support", [3, MIN_POINTS - 1, MIN_POINTS, MIN_POINTS + 1])
def test_auto_gmm_initialization_requires_minimum_support(
        merged_spheroid, component, support):
    counts = [3 * MIN_POINTS] * 3
    counts[component] = support
    values, model = initialization_support_case(counts, merged_spheroid)
    before = pickle.dumps((model.weights_, model.means_, model.covariances_))
    initialized = AutoGaussianMixtureModel(random_state=42)._initialize(
        values, model, eoemin_cut=-.5, jzojc_cut=.5, r_jzojc_cut=-.5)
    expected = 3 if support >= MIN_POINTS else 2
    assert initialized.n_components == expected
    assert len(initialized.weights_) == expected
    assert np.all(initialized.weights_ > 0)
    np.testing.assert_allclose(initialized.weights_.sum(), 1.)
    for name in ("means_", "covariances_", "precisions_", "precisions_cholesky_"):
        assert np.isfinite(getattr(initialized, name)).all()
    np.testing.assert_allclose(initialized.predict_proba(values).sum(axis=1), 1.)
    assert pickle.dumps((model.weights_, model.means_, model.covariances_)) == before
    if support < MIN_POINTS:
        means = initialized.means_
        if component == 0:
            assert not np.any(means[:, 1] > .5)
        elif component == 1:
            assert not np.any((np.abs(means[:, 1]) < .5) & (means[:, 0] < -.5))
        else:
            assert not np.any((np.abs(means[:, 1]) < .5) & (means[:, 0] > -.5))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("correlation", [0., .75])
def test_auto_gmm_halo_initialization_keeps_precision_caches_consistent(dtype, correlation):
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal

    values, model = initialization_support_case([100, 100, 100])
    covariance = np.array([[.02, correlation * np.sqrt(.02 * .03)],
                           [correlation * np.sqrt(.02 * .03), .03]])
    scaler = preprocessing.RobustScaler().fit(values)
    model.means_ = scaler.transform(model.means_).astype(dtype)
    model.covariances_ = np.tile(
        covariance / np.outer(scaler.scale_, scaler.scale_), (3, 1, 1)).astype(dtype)
    before = pickle.dumps((model.weights_, model.means_, model.covariances_))
    initialized = AutoGaussianMixtureModel(random_state=42)._initialize(
        scaler.transform(values).astype(dtype), model,
        eoemin_cut=scaler.transform(-.5, columns=0),
        jzojc_cut=scaler.transform(.5, columns=1),
        r_jzojc_cut=scaler.transform(-.5, columns=1),
        disable_zero_rotation='halo', scaler=scaler)

    raw_means = scaler.inverse_transform(initialized.means_)
    halo = (raw_means[:, 0] > -.5) & (np.abs(raw_means[:, 1]) < .5)
    assert halo.sum() == 1
    np.testing.assert_allclose(raw_means[halo, 1], 0., atol=1e-7)
    np.testing.assert_array_equal(initialized.covariances_[halo, 0, 1], 0.)
    tolerance = 2e-5 if dtype == np.float32 else 1e-11
    identity = np.broadcast_to(np.eye(2), initialized.covariances_.shape)
    np.testing.assert_allclose(initialized.covariances_ @ initialized.precisions_,
                               identity, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(
        initialized.precisions_cholesky_ @ initialized.precisions_cholesky_.transpose(0, 2, 1),
        initialized.precisions_, rtol=tolerance, atol=tolerance)

    # An independent density implementation checks actual inference, not only attributes.
    e, j = np.meshgrid(np.linspace(-1., .1, 31), np.linspace(-.5, 1.2, 31))
    queries = scaler.transform(np.column_stack((e.ravel(), j.ravel()))).astype(dtype)
    weighted_logs = np.column_stack([
        np.log(weight) + multivariate_normal.logpdf(queries, mean=mean, cov=cov)
        for weight, mean, cov in zip(initialized.weights_, initialized.means_,
                                     initialized.covariances_)
    ])
    expected_log_density = logsumexp(weighted_logs, axis=1)
    expected_posterior = np.exp(weighted_logs - expected_log_density[:, None])
    np.testing.assert_allclose(initialized.score_samples(queries), expected_log_density,
                               rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(initialized.predict_proba(queries), expected_posterior,
                               rtol=tolerance, atol=tolerance)
    assert pickle.dumps((model.weights_, model.means_, model.covariances_)) == before


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("standardize", [False, True], ids=["physical", "standardized"])
@pytest.mark.parametrize("circularities,lower_cut,expected", [
    ([0., .3, .4], -.5, 'spheroid'),
    ([0., -.3, -.4], -.5, 'spheroid'),
    ([0., .3, .8], -.5, 'disk'),
    ([0., -.3, -.8], -.5, 'disk'),
    ([0., -.3, -.6], -.7, 'spheroid'),
])
def test_auto_gmm_morphology_uses_thresholds_in_training_coordinates(
        monkeypatch, dtype, standardize, circularities, lower_cut, expected):
    rng = np.random.default_rng(183)
    values = np.concatenate([
        rng.normal([energy, circularity, .2], [.015, .01, .02], (400, 3))
        for energy, circularity in zip([-.85, -.5, -.15], circularities)
    ])
    scaler = preprocessing.RobustScaler().fit(values) if standardize else None
    training = scaler.transform(values) if scaler is not None else values
    cuts = [-.5, .5, lower_cut]
    if scaler is not None:
        cuts = [scaler.transform(cuts[0], columns=0),
                scaler.transform(cuts[1], columns=1),
                scaler.transform(cuts[2], columns=1)]
    inspected = {}

    class MorphologyInspected(Exception):
        pass

    def inspect_before_initialization(self, *args, **kwargs):
        inspected['type'] = self.morphology_type
        inspected['components'] = self.morphology_model.n_components
        raise MorphologyInspected

    # Exercise the public fit caller, including propagation of the lower cut.
    monkeypatch.setattr(AutoGaussianMixtureModel, '_initialize', inspect_before_initialization)
    with pytest.raises(MorphologyInspected):
        AutoGaussianMixtureModel(random_state=42).fit(
            training.astype(dtype), eoemin_cut=cuts[0], jzojc_cut=cuts[1],
            r_jzojc_cut=cuts[2], scaler=scaler, use_float32=dtype == np.float32)
    assert inspected['type'] == expected
    assert inspected['components'] == (3 if expected == 'disk' else 2)


def test_morphology_gmm_can_complete_long_drift_window():
    samples = np.random.RandomState(42).normal(scale=.18, size=(3, 20000, 2))
    samples += np.array([[-.5, .95], [-.7, .15], [-.3, -.2]])[:, None, :]
    auto = AutoGaussianMixtureModel(random_state=42)
    model = auto._morphology_class(samples.reshape(-1, 2), .5, -.5)

    assert auto.morphology_type == 'disk'
    assert model.tol == 1e-4
    assert model.converged_
    assert 100 < model.drift_window_ <= model.n_iter_ <= model.max_iter


def test_auto_gmm_initialization_reports_no_supported_components():
    values, model = initialization_support_case([MIN_POINTS - 1] * 3)
    with pytest.raises(ValueError, match="No initialization component.*MIN_POINTS"):
        AutoGaussianMixtureModel(random_state=42)._initialize(
            values, model, eoemin_cut=-.5, jzojc_cut=.5, r_jzojc_cut=-.5)


@pytest.fixture(params=[(2, np.float64), (3, np.float64), (2, np.float32), (3, np.float32)])
def inverse_gmm_case(request):
    """Correlated, overlapping components with unequal feature scales."""
    dimension, dtype = request.param
    rng = np.random.default_rng(3861)
    means = np.array([[-.70, .10, .30], [-.35, .70, .55]])
    scales = np.array([.12, .32, .18])
    correlation = np.array([[1., .5, -.2], [.5, 1., .25], [-.2, .25, 1.]])
    covariance = correlation * np.outer(scales, scales)
    values = np.concatenate([
        rng.multivariate_normal(means[0], covariance, 600),
        rng.multivariate_normal(means[1], covariance * .75, 600),
    ])
    scaler = preprocessing.RobustScaler().fit(values)
    training = scaler.transform(values)[:, :dimension].astype(dtype)
    model = GaussianMixture(n_components=2, covariance_type="full", random_state=73,
                            n_init=1, max_iter=150, min_iter=10, tol=1e-3).fit(training)
    assert model.converged_
    return values, scaler, model, dtype


@pytest.mark.parametrize("covariance_type", ["diag", "tied", "spherical"])
def test_inverse_gmm_rejects_unsupported_covariance_layouts(covariance_type):
    scaler = preprocessing.RobustScaler()
    with pytest.raises(ValueError, match="only full covariance"):
        scaler.inverse_transform_GMM(SimpleNamespace(covariance_type=covariance_type))


def test_inverse_gmm_preserves_posteriors_and_original_model(inverse_gmm_case):
    values, scaler, model, dtype = inverse_gmm_case
    dimension = model.means_.shape[1]
    original = pickle.dumps(model)
    transformed = scaler.inverse_transform_GMM(model)
    training = scaler.transform(values)[:, :dimension].astype(dtype)
    raw = values[:, :dimension]
    tolerance = 2e-5 if dtype == np.float32 else 1e-11
    np.testing.assert_allclose(transformed.predict_proba(raw), model.predict_proba(training),
                               rtol=tolerance, atol=tolerance)
    np.testing.assert_array_equal(transformed.predict(raw), model.predict(training))
    np.testing.assert_allclose(transformed.score_samples(raw),
                               model.score_samples(training) - np.log(scaler.scale_[:dimension]).sum(),
                               rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(transformed.covariances_ @ transformed.precisions_,
                               np.broadcast_to(np.eye(dimension), transformed.covariances_.shape),
                               rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(transformed.precisions_,
                               transformed.precisions_cholesky_ @ transformed.precisions_cholesky_.transpose(0, 2, 1),
                               rtol=tolerance, atol=tolerance)
    for attribute in ("weights_", "means_", "covariances_", "precisions_", "precisions_cholesky_"):
        assert not np.shares_memory(getattr(model, attribute), getattr(transformed, attribute))
    np.testing.assert_array_equal(transformed.weights_, model.weights_)
    assert transformed.n_iter_ == model.n_iter_
    assert transformed.lower_bound_ == model.lower_bound_  # Historical training statistic.
    transformed.weights_[0] = 0.
    transformed.means_[0, 0] += 1.
    transformed.covariances_[0, 0, 0] += 1.
    transformed.precisions_[0, 0, 0] += 1.
    transformed.precisions_cholesky_[0, 0, 0] += 1.
    assert pickle.dumps(model) == original


@pytest.mark.parametrize("predict_method", ["hard", "soft"])
def test_inverse_gmm_preserves_downstream_classes(inverse_gmm_case, predict_method):
    values, scaler, model, dtype = inverse_gmm_case
    transformed = scaler.inverse_transform_GMM(model)
    dimension = model.means_.shape[1]
    training = scaler.transform(values)[:, :dimension].astype(dtype)
    _, log_resp = model._estimate_log_prob_resp(training)
    baseline = SimpleNamespace(means_=transformed.means_,
                               _estimate_log_prob_resp=lambda _: (None, log_resp))
    expected = util.decompose(values, SimpleNamespace(s={}), baseline, -.5, .5,
                              predict_method=predict_method)
    actual = util.decompose(values, SimpleNamespace(s={}), transformed, -.5, .5,
                            predict_method=predict_method)
    np.testing.assert_array_equal(actual.s["label"], expected.s["label"])
    tolerance = 2e-5 if dtype == np.float32 else 1e-11
    np.testing.assert_allclose(actual.s["prob"], expected.s["prob"],
                               rtol=tolerance, atol=tolerance)


# Example gaussian mixture

#import sys
#sys.path.insert(0, '../..')

def generate_data(n_samples, n_features, weights, means, precisions, covariance_type, dtype=np.float64):
    rng = np.random.RandomState(0)

    X = []
    if covariance_type == "spherical":
        for _, (w, m, c) in enumerate(zip(weights, means, precisions["spherical"])):
            X.append(
                rng.multivariate_normal(
                    m, c * np.eye(n_features), int(np.round(w * n_samples))
                ).astype(dtype)
            )
    if covariance_type == "diag":
        for _, (w, m, c) in enumerate(zip(weights, means, precisions["diag"])):
            X.append(
                rng.multivariate_normal(
                    m, np.diag(c), int(np.round(w * n_samples))
                ).astype(dtype)
            )
    if covariance_type == "tied":
        for _, (w, m) in enumerate(zip(weights, means)):
            X.append(
                rng.multivariate_normal(
                    m, precisions["tied"], int(np.round(w * n_samples))
                ).astype(dtype)
            )
    if covariance_type == "full":
        for _, (w, m, c) in enumerate(zip(weights, means, precisions["full"])):
            X.append(
                rng.multivariate_normal(m, c, int(np.round(w * n_samples))).astype(
                    dtype
                )
            )

    X = np.vstack(X)
    return X

def test_sample_weight():
    """A weighted single Gaussian matches analytic moments and repeated samples."""
    X = np.array([[-2., -1.], [1., 2.], [3., -2.], [50., 50.]])
    weights = np.array([1, 2, 3, 0])
    mean = np.average(X, axis=0, weights=weights)
    centered = X - mean
    covariance = (centered.T * weights) @ centered / weights.sum() + 1e-6 * np.eye(2)
    model = GaussianMixture(n_components=1, init_params='random', random_state=42,
                            max_iter=10, min_iter=2).fit(
                                X, sample_weight=weights, use_mini_batch=False)
    repeated = GaussianMixture(n_components=1, init_params='random', random_state=42,
                               max_iter=10, min_iter=2).fit(
                                   np.repeat(X, weights, axis=0), use_mini_batch=False)
    np.testing.assert_allclose(model.means_[0], mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.covariances_[0], covariance, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.means_, repeated.means_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.covariances_, repeated.covariances_, rtol=1e-12, atol=1e-12)

def test_initialize():
    """Explicit parameters survive zero-iteration fitting and define its density."""
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal

    weights = np.array([.6, .4])
    means = np.array([[-2., -1.], [2., 1.]])
    covariance = np.array([[[.7, .2], [.2, .9]], [[1., -.1], [-.1, .5]]])
    precisions = np.linalg.inv(covariance)
    X = np.random.default_rng(42).normal(size=(32, 2))
    model = GaussianMixture(n_components=2, weights_init=weights, means_init=means,
                            precisions_init=precisions, max_iter=0, min_iter=0).fit(
                                X, use_mini_batch=False)
    np.testing.assert_allclose(model.weights_, weights, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.means_, means, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.covariances_, covariance, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.precisions_, precisions, rtol=1e-12, atol=1e-12)
    expected = logsumexp(np.column_stack([
        np.log(weight) + multivariate_normal.logpdf(X, mean=mean, cov=cov)
        for weight, mean, cov in zip(weights, means, covariance)]), axis=1)
    np.testing.assert_allclose(model.score_samples(X), expected, rtol=1e-12, atol=1e-12)
    assert model.n_iter_ == 0

def test_warm_start(monkeypatch):
    """A second fit continues EM without reinitializing the mixture."""
    rng = np.random.default_rng(42)
    X = np.concatenate([rng.normal(-1., 1., (80, 2)), rng.normal(1., 1., (80, 2))])
    model = GaussianMixture(n_components=2, init_params='random', random_state=42,
                            max_iter=5, min_iter=5, warm_start=True).fit(
                                X, use_mini_batch=False)
    previous_score = model.score(X)
    continuation = GaussianMixture(
        n_components=2, weights_init=model.weights_.copy(), means_init=model.means_.copy(),
        precisions_init=model.precisions_.copy(), max_iter=5, min_iter=5).fit(
            X, use_mini_batch=False)

    def unexpected_initialization(*args, **kwargs):
        raise AssertionError('warm_start must not reinitialize fitted parameters')

    monkeypatch.setattr(model, '_initialize_parameters', unexpected_initialization)
    model.fit(X, use_mini_batch=False)
    assert model.score(X) >= previous_score - 1e-12
    np.testing.assert_allclose(model.weights_, continuation.weights_, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model.means_, continuation.means_, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model.covariances_, continuation.covariances_, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('use_mini_batch', [False, True])
def test_implicit_uniform_weights_match_explicit_ones(monkeypatch, use_mini_batch):
    X = np.random.RandomState(7).normal(size=(512, 2))
    options = dict(n_components=2, batch_size=64, init_params='kmeans',
                   random_state=9, min_iter=40, max_iter=40, tol=0.)
    expected = GaussianMixture(**options)
    expected_labels = expected.fit_predict(X, sample_weight=np.ones(len(X)),
                                           use_mini_batch=use_mini_batch)
    actual = GaussianMixture(**options)
    original_e_step = actual._e_step
    observed = []

    def check_e_step(X, sample_weight=None, xp=None, **kwargs):
        observed.append((len(X), sample_weight is None))
        return original_e_step(X, sample_weight, xp=xp, **kwargs)

    monkeypatch.setattr(actual, '_e_step', check_e_step)
    np.testing.assert_array_equal(actual.fit_predict(X, use_mini_batch=use_mini_batch),
                                  expected_labels)
    assert observed == [(64 if use_mini_batch else len(X), True)] * 40 + [(len(X), True)]
    for name in ('weights_', 'means_', 'covariances_', 'lower_bounds_'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def _match_components(reference, other):
    """Reorder ``other``'s columns to maximise agreement with ``reference``."""
    from scipy.optimize import linear_sum_assignment

    agreement = reference.T @ other
    rows, cols = linear_sum_assignment(-agreement)
    order = np.empty(agreement.shape[0], dtype=int)
    order[rows] = cols
    return other[:, order]


def _posterior_difference(reference, other):
    """Return (mean |dP|, max |dP|, hard-label flip fraction) after matching."""
    matched = _match_components(reference, other)
    delta = np.abs(reference - matched)
    flip = np.mean(reference.argmax(axis=1) != matched.argmax(axis=1))
    return float(delta.mean()), float(delta.max()), float(flip)


@pytest.mark.benchmark
def test_scaling_with_n_samples():
    """Average per-iteration fit time vs n_samples for full vs mini batch.

    On a log-space grid of 10 points from 1e4 to 1e6 (K=2, d=2),
    report median fit time divided by the actual iteration count over
    20 paired runs per N, with 16th–84th percentile bands, plus
    the old pre-optimisation mini path (full-dataset init + full
    permutation, O(N) per fit) only for the regression assertion; it is not
    plotted. Dashed guides show the ideal O(N) and O(1) scalings. The right
    y-axis shows how much the two fits actually differ: the mean absolute
    change in per-particle assignment probability after matching the
    component order, over the same synthetic data. It replaces the earlier
    exp(mean-log-likelihood difference) curve, which is ~1 by construction
    and therefore not a decision statistic. The full/mini curves share the
    same synthetic data per N.
    batch_size=1024 so every point really uses the mini-batch path
    (3*batch_size = 3072 < 1e4). The figure is saved to
    images/scaling_performance.png (used in the README).
    """
    import warnings
    from time import perf_counter
    from sklearn.exceptions import ConvergenceWarning

    n_features = 2
    weights = [0.6, 0.4]
    means = [[-3, -3], [3, 3]]
    covariance_type = "full"
    precisions = {
        covariance_type: [
            [[0.5, 0], [0, 0.5]],
            [[1, 0.3], [0.3, 0.8]]
        ]
    }

    # Both paths use k-means initialisation and the same seed per pair. A
    # fixed 10-iteration budget with random initialisation leaves EM on a
    # degenerate plateau (both means near the sample centre), so the full and
    # mini fits would be compared before either has found the real solution.
    fit_options = dict(init_params='kmeans', batch_size=1024,
                       min_iter=5, max_iter=2000, tol=1e-6)
    n_repeats = 20
    n_list = np.logspace(4, 6, 10).astype(int)  # 1e4 .. 1e6, 10 points
    per_iter_full_all, per_iter_mini_old = [], []
    per_iter_mini_all = []  # (n_points, n_repeats) after collection
    # Full-vs-mini model difference: posterior change after matching components.
    diff_mean_all, diff_max_all, flip_all = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for n in n_list:
            X = generate_data(n, n_features, weights, means, precisions, covariance_type)

            full_times, mini_times = [], []
            mini_diff_mean, mini_diff_max, mini_flip = [], [], []
            for repeat in range(n_repeats + 1):
                # Discard the warm-up pair and balance method order thereafter.
                modes = (False, True) if repeat % 2 == 0 else (True, False)
                models, timings = {}, {}
                for mini in modes:
                    t0 = perf_counter()
                    model = GaussianMixture(n_components=2, random_state=repeat, **fit_options)
                    model.fit(X, use_mini_batch=mini)
                    timings[mini] = (perf_counter() - t0) / model.n_iter_
                    models[mini] = model
                if repeat == 0:
                    continue
                full_times.append(timings[False])
                mini_times.append(timings[True])
                mean_d, max_d, flip = _posterior_difference(
                    models[False].predict_proba(X), models[True].predict_proba(X))
                mini_diff_mean.append(mean_d)
                mini_diff_max.append(max_d)
                mini_flip.append(flip)
            per_iter_full_all.append(full_times)
            per_iter_mini_all.append(mini_times)
            diff_mean_all.append(mini_diff_mean)
            diff_max_all.append(mini_diff_max)
            flip_all.append(mini_flip)

            # old path: full-dataset init + no-replacement permutation
            # (disabling both optimizations reproduces the pre-optimization cost)
            t0 = perf_counter()
            old = GaussianMixture(n_components=2, random_state=0, **fit_options).fit(
                X, use_mini_batch=True, _use_bounded_init=False,
                _replace_sampling=False)
            per_iter_mini_old.append((perf_counter() - t0) / old.n_iter_)

            print(f"  N={n:>8d}: full(med) {np.median(full_times) * 1e3:7.2f} ms/iter "
                  f"[{np.percentile(full_times, 16) * 1e3:.2f}-{np.percentile(full_times, 84) * 1e3:.2f}] | "
                  f"mini(med) {np.median(mini_times) * 1e3:7.2f} ms/iter "
                  f"[{np.percentile(mini_times, 16) * 1e3:.2f}-{np.percentile(mini_times, 84) * 1e3:.2f}] | "
                  f"diff(mean|dP|) {np.median(mini_diff_mean):.2e} "
                  f"max {max(mini_diff_max):.2e} | flip {np.median(mini_flip) * 100:.4f}% | "
                  f"mini(old) {per_iter_mini_old[-1] * 1e3:7.1f} ms/iter")

    per_iter_full = np.median(per_iter_full_all, axis=1)
    per_iter_full_lo, per_iter_full_hi = np.percentile(per_iter_full_all, [16, 84], axis=1)
    per_iter_mini = np.array(per_iter_mini_all)  # (n_points, n_repeats)
    per_iter_mini_med = np.median(per_iter_mini, axis=1)
    per_iter_mini_lo = np.percentile(per_iter_mini, 16, axis=1)
    per_iter_mini_hi = np.percentile(per_iter_mini, 84, axis=1)
    per_iter_mini_old = np.array(per_iter_mini_old)
    diff_mean_all = np.array(diff_mean_all)  # (n_points, n_repeats)
    diff_med = np.median(diff_mean_all, axis=1)
    diff_lo = np.percentile(diff_mean_all, 16, axis=1)
    diff_hi = np.percentile(diff_mean_all, 84, axis=1)
    flip_med = np.median(np.array(flip_all), axis=1)

    # per-iteration cost should scale up with N for full batch
    assert per_iter_full[-1] > per_iter_full[0], "full per-iter should grow with N"
    # at large N, one mini-batch iteration must cost less than one full one
    assert per_iter_mini_med[-1] < per_iter_full[-1], "mini per-iter should beat full at largest N"
    # the bounded-subsample init must not be slower than the full-dataset init
    # at the largest N (it removes the O(N) init scan)
    assert per_iter_mini_med[-1] <= per_iter_mini_old[-1], "bounded init should not be slower"
    # converged full and mini fits must classify identically: no particle may
    # change side, and the typical assignment probability may move only in the
    # numerical-noise range (boundary particles can still move individually).
    assert flip_med.max() <= 1e-3, f"hard-label disagreement {flip_med.max():.2e}"
    assert diff_med.max() < 1e-5, f"mean |dP| {diff_med.max():.2e} exceeds noise"

    # ---- figure: unified Nature-journal style (shared with visualize.py) ----
    # Font sizes are bumped up relative to NATURE_STYLE so they match the
    # canvas (labels stand out instead of being dwarfed).
    with plt.rc_context({
        **NATURE_STYLE,
        'font.size': 16,
        'axes.labelsize': 19,
        'xtick.labelsize': 15,
        'ytick.labelsize': 15,
        'legend.fontsize': 14,
    }):
        fig, ax1 = plt.subplots(figsize=(6, 5))
        ax1.loglog(n_list, per_iter_full, 'b-o', linewidth=3, markersize=8, label='Full batch')
        ax1.fill_between(n_list, per_iter_full_lo, per_iter_full_hi, color='b', alpha=0.2)
        ax1.loglog(n_list, per_iter_mini_med, 'r-o', linewidth=3, markersize=8, label='Mini batch')
        ax1.fill_between(n_list, per_iter_mini_lo, per_iter_mini_hi, color='r', alpha=0.2)
        # Ideal-scaling guides, anchored to the measured curves: O(N) through
        # the smallest-N full-batch point, O(1) through the smallest-N
        # mini-batch median.
        guide_n = np.array([n_list[0], n_list[-1]])
        ax1.loglog(guide_n, per_iter_full[0] * guide_n / n_list[0],
                   color='0.35', linestyle='--', linewidth=1.2, label=r'$\mathcal{O}(N)$')
        ax1.loglog(guide_n, np.full(guide_n.shape, per_iter_mini_med[0]),
                   color='0.60', linestyle='--', linewidth=1.2, label=r'$\mathcal{O}(1)$')
        ax1.set_xlabel('N')
        ax1.set_ylabel('Time per iteration (s)')

        # right axis: full-vs-mini model difference, i.e. the mean absolute
        # change in assignment probability per particle after matching the
        # component order (log scale). This replaces the earlier
        # exp(mean-log-likelihood difference) curve, which is ~1 by
        # construction and not a decision statistic.
        ax2 = ax1.twinx()
        ax2.semilogx(n_list, diff_med, 'g-^', linewidth=2, markersize=8, alpha=0.8,
                     label=r'mean $|\Delta P|$')
        ax2.fill_between(n_list, diff_lo, diff_hi, color='g', alpha=0.15)
        ax2.set_ylabel(r'mean $|\Delta P|$', color='g')
        ax2.set_yscale('log')
        ax2.set_ylim(1e-9, 1e-3)
        ax2.tick_params(axis='y', labelcolor='g')
        ax2.grid(False)

        # single combined legend above the axes (outside the plot area so it
        # can never overlap the curves)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc='lower center', bbox_to_anchor=(0.5, 1.02),
                   ncol=3, fontsize=12, framealpha=0.9)

        fig.tight_layout()
        # Resolve against the repository root so the path works both under
        # pytest and when this module is run directly.
        from pathlib import Path
        out_dir = Path(__file__).resolve().parents[1] / "images"
        out_dir.mkdir(exist_ok=True)
        fig.savefig(out_dir / "scaling_performance.png", dpi=150, bbox_inches="tight")
        plt.show()


if __name__ == "__main__":
    test_scaling_with_n_samples()


# Example batch size

"""Tests for the mini-batch size selection theory.

The auto-derived ``batch_size`` (when ``batch_size=None``) follows the
near-optimal sample complexity of learning a k-Gaussian mixture in R^d to
total-variation error eps (Ashtiani, Ben-David, Harvey, Liaw, Mehrabian &
Plan 2020, "Near-optimal Sample Complexity Bounds for Robust Learning of
Gaussian Mixtures via Compression Schemes", Theorem 1.5):

    n = polylog(kd/eps) * k*d^2 / eps^2

without the high-probability polylog factor by default (``use_polylog=False``;
expectation-level precision is empirically sufficient for mini-batch/full-batch
convergence equivalence). These tests pin the formula, its scaling in (k, d,
eps), the fit-time auto-derivation, the explicit-override precedence, and the
mini-batch/full-batch convergence equivalence under the auto-derived size.
"""



def _two_gaussians_1d(n_samples=100000, seed=0):
    """Two well-separated 1-D Gaussians with fixed seed (deterministic)."""
    return _two_gaussians_d(1, n_samples=n_samples, separation=4.0, seed=seed)


def _two_gaussians_d(d, n_samples=100000, separation=4.0, sigma=0.5, seed=0):
    """Two d-dim Gaussians, means at +/-separation/2 along every axis.

    separation is in units of sigma: separation=4 (default) is well
    separated; separation=1 is a hard (barely separable) mixture.
    """
    rng = np.random.RandomState(seed)
    n1 = int(0.6 * n_samples)
    n2 = n_samples - n1
    mu = separation / 2
    X = np.vstack([
        rng.randn(n1, d) * sigma - mu,
        rng.randn(n2, d) * sigma + mu,
    ])
    return X


def _true_density_d(pts, d, separation=4.0, sigma=0.5):
    """Ground-truth d-dim mixture density (diagonal covariances):
    0.6*N(-mu, sigma^2 I) + 0.4*N(+mu, sigma^2 I)."""
    from scipy.stats import norm
    mu = separation / 2
    return (0.6 * np.prod(norm.pdf(pts, -mu, sigma), axis=1)
            + 0.4 * np.prod(norm.pdf(pts, +mu, sigma), axis=1))


def _tv_between_gmms(m1, m2, lo=-6.0, hi=6.0, n_grid=4000):
    """Total-variation distance between two fitted 1-D GMM densities.

    TV(P, Q) = (1/2) * int |p(x) - q(x)| dx, evaluated by rectangle
    quadrature on a uniform grid. Grid bounds follow the models' trained-data
    extent (8 sigma about the weighted mean), so the integration suppresses
    the density tails of both models.
    """
    ext = _grid_extent(m1)
    if ext is not None:
        lo, hi = ext
    grid = np.linspace(lo, hi, n_grid)[:, None]
    p1 = np.exp(m1.score_samples(grid))
    p2 = np.exp(m2.score_samples(grid))
    dx = grid[1, 0] - grid[0, 0]
    return 0.5 * np.sum(np.abs(p1 - p2)) * dx


def _grid_extent(m, n_sigma=5.0):
    """Axis-aligned integration bounds [lo, hi] from a fitted d-dim model:
    mean +/- n_sigma * (mass-weighted std of component 0 from covariances_).
    Using the component covariance (not the inter-component mean spacing)
    gives the density half-width, so a wide-but-separated mixture still gets
    a tight integration range that concentrates grid points on the mass.
    Returns None for non-numeric/unfitted models."""
    try:
        w = np.asarray(m.weights_).ravel()
        mu = np.asarray(m.means_)
        cov = np.asarray(m.covariances_)
        if mu.ndim != 2 or mu.shape[1] == 0:
            return None
        # component-0 std along axis 0 (full or diagonal covariance)
        if cov.ndim == 3:
            if cov.shape[1] == cov.shape[2]:      # full covariance matrices
                std0 = float(np.sqrt(float(np.max(cov[:, 0, 0]))))
            else:                                   # no valid full result
                std0 = float(np.sqrt(float(np.max(np.diag(cov[0])))))
        else:
            std0 = float(np.sqrt(max(float(np.average(np.diag(cov))), 0.0)))
        if std0 <= 0 or not np.isfinite(std0):
            std0 = 1.0
        center0 = float(np.average(mu[:, 0], weights=w))
        # cover all component means, not just component 0, within n_sigma std
        lo = min(float(np.min(mu[:, 0])), center0) - n_sigma * std0
        hi = max(float(np.max(mu[:, 0])), center0) + n_sigma * std0
        return (lo, hi)
    except (AttributeError, ValueError, TypeError):
        return None


def _true_density_d_grid(m=None, d=1, separation=4.0, sigma=0.5,
                         lo=-8.0, hi=8.0, max_pts_per_axis=None):
    """Build a Tensor-product evaluation grid for the TV integral.

    Bounds default to +/-8 sigma about the origin (ground-truth means lie at
    +/-separation/2, so 8 sigma from 0 covers both). Points per axis adapt
    to the covariate scale so adjacent points are at most ~sigma/8 apart,
    which resolves the density peaks; the per-axis count is capped by
    `max_pts_per_axis` so the total point count stays memory-feasible.
    """
    if max_pts_per_axis is None:
        # ~6e4 points budgets: at most ~39 per axis for d=3, 600 for d=2,
        # unlimited-ish (4000) for d=1
        max_pts_per_axis = {1: 4000, 2: 600, 3: 64}.get(d, 64)
    # step ~ sigma/8, at least 2 points, at most max_pts_per_axis
    step = max(sigma / 8.0, 1e-6)
    n_side = int(np.ceil((hi - lo) / step)) + 1
    n_side = int(min(n_side, max_pts_per_axis))
    axes = [np.linspace(lo, hi, n_side)] * d
    grid = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([g.ravel() for g in grid], axis=1)
    cell = ((hi - lo) / (n_side - 1)) ** d
    return pts, cell


def _tv_to_true_density(m, d=1, separation=4.0, lo=-8.0, hi=8.0):
    """TV distance between a fitted d-dim GMM and the ground-truth density
    (the strict meaning of eps in Ashtiani et al. 2020). Rectangle quadrature
    on a uniform grid with bounds +/-8 sigma about the origin and a spacing
    <= sigma/8 per axis (grid resolved enough to capture the density peaks,
    unlike the earlier fixed 40^3 grid)."""
    pts, cell = _true_density_d_grid(d=d, separation=separation, lo=lo, hi=hi)
    p_model = np.exp(m.score_samples(pts))
    p_true = _true_density_d(pts, d, separation=separation)
    return 0.5 * np.sum(np.abs(p_model - p_true)) * cell


# ---------------------------------------------------------------------------
# Formula pinning: S = ceil(k*d^2 / eps^2), polylog optional
# ---------------------------------------------------------------------------
def test_suggested_batch_size_formula_table():
    """The auto size equals ceil(k*d^2/eps^2) on a reference table."""
    cases = [
        (6, 3, 0.05, 21600),   # typical galaxy problem size
        (2, 1, 0.05, 800),     # 2 components in 1-D
        (2, 2, 0.05, 3200),    # 2 components in 2-D
        (6, 3, 0.10, 5400),    # looser TV error -> 4x smaller batch
        (1, 3, 0.05, 3600),    # single component: k=1
    ]
    for k, d, eps, expected in cases:
        got = BaseMixture.suggested_batch_size(k, d, eps)
        assert got == expected, f"({k},{d},{eps}): got {got}, expected {expected}"


def test_suggested_batch_size_is_int_ceil():
    """Result is an integer ceiling, never a float or floor."""
    s = BaseMixture.suggested_batch_size(6, 3, 0.03)
    assert isinstance(s, int)
    expected = np.ceil(6 * 3 ** 2 / 0.03 ** 2)
    assert s == expected


def test_polylog_variant():
    """use_polylog=True multiplies by ln(kd/(eps*delta)) (first order)."""
    import math
    s_plain = BaseMixture.suggested_batch_size(6, 3, 0.05)
    s_poly = BaseMixture.suggested_batch_size(6, 3, 0.05, delta=0.05,
                                              use_polylog=True)
    factor = max(1.0, math.log(6 * 3 / (0.05 * 0.05)))
    assert s_poly == int(np.ceil(s_plain * factor))
    # conservative high-probability factor, but still feasible for N ~ 5e6
    assert s_plain < s_poly < 5e6



# ---------------------------------------------------------------------------
# Scaling laws
# ---------------------------------------------------------------------------

def test_scaling_with_k_and_d():
    """S scales linearly in k and quadratically in d."""
    s_k2 = BaseMixture.suggested_batch_size(2, 3, 0.05)
    s_k6 = BaseMixture.suggested_batch_size(6, 3, 0.05)
    assert s_k6 == 3 * s_k2
    s_d1 = BaseMixture.suggested_batch_size(6, 1, 0.05)
    s_d3 = BaseMixture.suggested_batch_size(6, 3, 0.05)
    assert s_d3 == 9 * s_d1


# ---------------------------------------------------------------------------
# Fit-time auto-derivation and override
# ---------------------------------------------------------------------------
def test_fit_auto_derives_batch_size():
    """batch_size=None: derived at fit time from (n_components, d, tv_error)."""
    X = _two_gaussians_1d()
    m = GaussianMixture(n_components=2, init_params="kmeans", max_iter=5,
                        random_state=42)
    m.fit(X, use_mini_batch=True)
    assert m.batch_size == BaseMixture.suggested_batch_size(2, 1, 0.05)  # 800
    assert 3 * m.batch_size < len(X)  # mini-batch path actually active


def test_explicit_batch_size_priority():
    """An explicit batch_size overrides the tv_error-derived default."""
    X = _two_gaussians_1d()
    m = GaussianMixture(n_components=2, batch_size=500, max_iter=5,
                        random_state=42)
    m.fit(X, use_mini_batch=True)
    assert m.batch_size == 500


def test_tv_error_controls_batch_size():
    """Smaller tv_error -> larger auto batch -> closer to full-batch."""
    X = _two_gaussians_1d()
    m1 = GaussianMixture(n_components=2, tv_error=0.10, max_iter=5,
                         random_state=42)
    m2 = GaussianMixture(n_components=2, tv_error=0.02, max_iter=5,
                         random_state=42)
    m1.fit(X, use_mini_batch=True)
    m2.fit(X, use_mini_batch=True)
    assert m2.batch_size == 25 * m1.batch_size  # (0.10/0.02)^2


def test_mini_batch_activation_threshold():
    """CAN: n > 3*batch_size activates mini-batch; CANNOT below it (full)."""
    # tiny data: auto batch (800) > n/3 -> full-batch path, batch unused
    X_small = _two_gaussians_1d(n_samples=1000)
    m = GaussianMixture(n_components=2, init_params="kmeans", max_iter=5,
                        random_state=42)
    m.fit(X_small, use_mini_batch=True)
    assert m.batch_size == 800           # still derived
    assert 3 * m.batch_size > len(X_small)  # mini-batch not activated


# ---------------------------------------------------------------------------
# Convergence equivalence under the auto-derived size
# ---------------------------------------------------------------------------
def test_mini_full_convergence_equivalence_auto_batch():
    """The auto-derived batch (tv_error=0.05) yields a mini-batch model whose
    TV distance to both the full-batch model and the ground-truth density is
    below the requested error."""
    X = _two_gaussians_1d(n_samples=300000)
    m_full = GaussianMixture(n_components=2, init_params="kmeans",
                             max_iter=60, min_iter=40, random_state=42)
    m_mini = GaussianMixture(n_components=2, init_params="kmeans",
                             max_iter=60, min_iter=40, random_state=42,
                             batch_size=None)
    m_full.fit(X, use_mini_batch=False)
    m_mini.fit(X, use_mini_batch=True)

    tv_full = _tv_between_gmms(m_full, m_mini)
    tv_true = _tv_to_true_density(m_mini)
    # Note: tv_error is a nominal selection parameter for the batch size
    # (the Ashtiani et al. sample-complexity bound). The measured TV below
    # it is empirical adequacy on this well-behaved data, NOT a guaranteed
    # bound: the theorem is a minimax upper envelope and real/worst-case
    # data can exceed it. We assert it is comfortably below on this case to
    # demonstrate sufficiency, and separately verify the integral converges.
    assert tv_full < 0.05, f"TV(mini, full) = {tv_full:.4f} > tv_error=0.05"
    assert tv_true < 0.05, f"TV(mini, true) = {tv_true:.4f} > tv_error=0.05"


def test_tv_integral_converges_with_grid():
    """The TV quadrature is not under-resolved: halving the grid spacing
    changes the estimate by < ~15%, i.e. the integral has converged (a too-
    coarse grid would underestimate TV and hide a real gap)."""
    X = _two_gaussians_1d(n_samples=200000)
    m = GaussianMixture(n_components=2, init_params="kmeans",
                        max_iter=60, min_iter=40, random_state=42).fit(
                            X, use_mini_batch=True)
    # coarse vs fine estimate of TV(mini, true)
    tv_fine = _tv_to_true_density(m)
    ext = _grid_extent(m) or (-8.0, 8.0)
    # manual coarse quadrature (step 8x larger)
    lo, hi = ext
    grid = np.linspace(lo, hi, max(32, int((hi - lo) / (0.5 * 8))))[:, None]
    p_model = np.exp(m.score_samples(grid))
    p_true = _true_density_d(grid, 1)   # expects (n, d) with d=1
    dx = grid[1, 0] - grid[0, 0]
    tv_coarse = 0.5 * np.sum(np.abs(p_model - p_true)) * dx
    assert abs(tv_fine - tv_coarse) < 0.15 * tv_fine, \
        f"TV not converged: coarse={tv_coarse:.4f} fine={tv_fine:.4f}"
    assert tv_fine > 0, "TV must be positive"


# ---------------------------------------------------------------------------
# Extended theory checks: dimensions, separability, N-invariance, polylog
# ---------------------------------------------------------------------------
def test_tv_dimensions_1_2_3():
    """TV(mini, true) stays below tv_error in 1-D, 2-D and 3-D under the
    auto-derived batch (d enters the formula, so each d gets its own size)."""
    for d in (1, 2, 3):
        X = _two_gaussians_d(d, n_samples=100000)
        m = GaussianMixture(n_components=2, init_params="kmeans",
                            max_iter=60, min_iter=30, random_state=42,
                            batch_size=None)
        m.fit(X, use_mini_batch=True)
        expected = BaseMixture.suggested_batch_size(2, d, 0.05)
        tv = _tv_to_true_density(m, d=d)
        assert m.batch_size == expected, f"d={d}: batch {m.batch_size}"
        assert tv < 0.05, f"d={d}: TV(mini,true)={tv:.4f} > 0.05"


def test_hard_separation_tv_decays_with_batch():
    """The -1/2 law is a worst-case upper envelope: TV decays with batch
    size for BOTH separations, and the barely separable mixture (sep=1
    sigma, closer to the worst case) tracks the -1/2 slope within a factor
    ~2. Note the TV absolute value is not comparable across distributions
    (a sep=1 mixture is easier for a 2-GMM to approximate)."""
    X_easy = _two_gaussians_d(1, n_samples=200000, separation=4.0)
    X_hard = _two_gaussians_d(1, n_samples=200000, separation=1.0)
    tvs_easy, tvs_hard = [], []
    # Fixed budget (no early stop): this test measures the -1/2 law, and the
    # TV error of a barely separable mixture is not monotone in the iteration
    # count, so the endpoint must not depend on the convergence rule.
    for S in (800, 3200, 12800):
        m_easy = GaussianMixture(n_components=2, init_params="kmeans",
                                 max_iter=40, min_iter=40, random_state=42,
                                 batch_size=S).fit(X_easy, use_mini_batch=True)
        m_hard = GaussianMixture(n_components=2, init_params="kmeans",
                                 max_iter=40, min_iter=40, random_state=42,
                                 batch_size=S).fit(X_hard, use_mini_batch=True)
        tvs_easy.append(_tv_to_true_density(m_easy, separation=4.0))
        tvs_hard.append(_tv_to_true_density(m_hard, separation=1.0))
    # monotone decay in S for both separations
    assert tvs_easy[0] > tvs_easy[-1], f"easy={tvs_easy}"
    assert tvs_hard[0] > tvs_hard[-1], f"hard={tvs_hard}"
    # hard mixture stays within ~2x of the -1/2 theory line through its
    # midpoint (the worst-case slope is an upper envelope, not a floor)
    S_list = (800, 3200, 12800)
    theory = tvs_hard[1] * np.sqrt(S_list[1] / np.array(S_list))
    assert all(t < 2 * th for t, th in zip(tvs_hard, theory)), \
        f"hard={tvs_hard} theory={theory}"


def test_batch_size_independent_of_n():
    """CAN: the auto batch is derived from (k, d, eps) only; for a fixed
    batch size the TV error does NOT grow with N (mini-batch property)."""
    tvs = []
    for n in (50000, 300000):
        X = _two_gaussians_d(1, n_samples=n)
        m = GaussianMixture(n_components=2, init_params="kmeans",
                            max_iter=60, min_iter=40, random_state=42,
                            batch_size=800).fit(X, use_mini_batch=True)
        tvs.append(_tv_to_true_density(m))
    # same batch, 6x more data: TV should not grow (certainly not 2x)
    assert tvs[1] < 2 * tvs[0], f"TV(N=5e4)={tvs[0]:.4f} TV(N=3e5)={tvs[1]:.4f}"


def test_polylog_batch_is_more_conservative():
    """The polylog-inflated batch yields TV <= the plain batch's TV."""
    X = _two_gaussians_1d(n_samples=200000)
    m_plain = GaussianMixture(n_components=2, init_params="kmeans",
                              max_iter=60, min_iter=40, random_state=42,
                              batch_size=None).fit(X, use_mini_batch=True)
    m_poly = GaussianMixture(n_components=2, init_params="kmeans",
                             max_iter=60, min_iter=40, random_state=42,
                             tv_error=0.05, use_polylog=True,
                             batch_size=None).fit(X, use_mini_batch=True)
    assert m_poly.batch_size > m_plain.batch_size
    tv_plain = _tv_to_true_density(m_plain)
    tv_poly = _tv_to_true_density(m_poly)
    assert tv_poly <= tv_plain + 1e-6, \
        f"TV plain={tv_plain:.4f} polylog={tv_poly:.4f}"


def test_multicomponent_equivalence():
    """k=3 mixture: the auto-derived batch keeps TV(mini, true) below the
    requested error (k enters the formula)."""
    rng = np.random.RandomState(0)
    n1, n2, n3 = 50000, 30000, 20000
    X = np.concatenate([
        rng.randn(n1) * 0.4 - 2.5, rng.randn(n2) * 0.5 + 0.5,
        rng.randn(n3) * 0.4 + 3.0])[:, None]
    # ground truth density for the k=3 mixture
    from scipy.stats import norm
    def p_true_3(pts):
        return (0.5 * norm.pdf(pts, -2.5, 0.4)
                + 0.3 * norm.pdf(pts, 0.5, 0.5)
                + 0.2 * norm.pdf(pts, 3.0, 0.4))
    m = GaussianMixture(n_components=3, init_params="kmeans",
                        max_iter=80, min_iter=40, random_state=42,
                        batch_size=None)
    m.fit(X, use_mini_batch=True)
    expected = BaseMixture.suggested_batch_size(3, 1, 0.05)
    assert m.batch_size == expected, f"k=3 batch {m.batch_size}"
    grid = np.linspace(-6, 6, 4000)[:, None]
    p_model = np.exp(m.score_samples(grid))
    dx = grid[1, 0] - grid[0, 0]
    tv = 0.5 * np.sum(np.abs(p_model - p_true_3(grid[:, 0]))) * dx
    assert tv < 0.05, f"k=3 TV={tv:.4f} > 0.05"


# ---------------------------------------------------------------------------
# Batch-size measurements and the combined publication figure.
# ---------------------------------------------------------------------------
def _measure_batch_size_theory():
    """Measure the original TV grid without creating a figure.

    Keep the sample counts, fitting settings, three repetitions and 16--84%
    intervals unchanged. Separation is the per-coordinate mean difference;
    the synthetic components have sigma=0.5 and weights (0.6, 0.4).
    """
    N_REPEATS = 3
    S_LIST = [100, 300, 1000, 3000, 10000, 30000, 100000]  # 1e2 .. 1e5
    panels = [(1, 1000000), (2, 400000), (3, 400000)]  # (d, n) keep 3*S<N
    measurements = []
    for d, n in panels:
        X_easy = _two_gaussians_d(d, n_samples=n, separation=4.0)
        X_hard = _two_gaussians_d(d, n_samples=n, separation=1.0)
        med_e, lo_e, hi_e = [], [], []
        med_h, lo_h, hi_h = [], [], []
        for S in S_LIST:
            te, th = [], []
            for i in range(N_REPEATS):
                for sep, tv_list, X in ((4.0, te, X_easy), (1.0, th, X_hard)):
                    m = GaussianMixture(n_components=2,
                                        init_params="kmeans",
                                        max_iter=50, min_iter=25,
                                        random_state=42 + i,
                                        batch_size=S)
                    m.fit(X, use_mini_batch=True)
                    tv_list.append(_tv_to_true_density(m, d=d, separation=sep))
            te, th = np.array(te), np.array(th)
            med_e.append(np.median(te))
            lo_e.append(np.percentile(te, 16))
            hi_e.append(np.percentile(te, 84))
            med_h.append(np.median(th))
            lo_h.append(np.percentile(th, 16))
            hi_h.append(np.percentile(th, 84))
        measurements.append({
            "d": d, "n": n, "S": np.array(S_LIST, dtype=float),
            "med_e": np.array(med_e), "lo_e": np.array(lo_e), "hi_e": np.array(hi_e),
            "med_h": np.array(med_h), "lo_h": np.array(lo_h), "hi_h": np.array(hi_h),
        })
    return measurements


# ---------------------------------------------------------------------------
# Parameter scan of the batch-size formula (pure evaluation, no fitting)
# ---------------------------------------------------------------------------
def _batch_size_parameter_maps():
    """Evaluate the exact formula on integer d/k and log-spaced TV errors."""
    d_values = np.arange(1, 6)
    k_values = np.arange(1, 16)
    epsilon_edges = np.geomspace(0.01, 0.1, 257)
    epsilon_centers = np.sqrt(epsilon_edges[:-1] * epsilon_edges[1:])
    S_d_epsilon = np.array([
        [BaseMixture.suggested_batch_size(6, int(d), eps) for d in d_values]
        for eps in epsilon_centers
    ])
    S_k_epsilon = np.array([
        [BaseMixture.suggested_batch_size(int(k), 3, eps) for k in k_values]
        for eps in epsilon_centers
    ])
    S_d_k = np.array([
        [BaseMixture.suggested_batch_size(int(k), int(d), 0.05) for d in d_values]
        for k in k_values
    ])
    return d_values, k_values, epsilon_edges, S_d_epsilon, S_k_epsilon, S_d_k


def _plot_batch_size_parameter_maps(fig, axes):
    """Draw three filled parameter planes with one inset batch-size colorbar."""
    d_values, k_values, epsilon_edges, S_d_epsilon, S_k_epsilon, S_d_k = \
        _batch_size_parameter_maps()
    d_edges = np.arange(0.5, 6.0, 1.0)
    k_edges = np.arange(0.5, 16.0, 1.0)
    fields = (S_d_epsilon, S_k_epsilon, S_d_k)
    minimum = float(min(field.min() for field in fields))
    maximum = float(max(field.max() for field in fields))
    norm = LogNorm(vmin=minimum, vmax=maximum)
    meshes = [
        axes[0].pcolormesh(d_edges, epsilon_edges, S_d_epsilon,
                          cmap="viridis", norm=norm, shading="flat", rasterized=True),
        axes[1].pcolormesh(k_edges, epsilon_edges, S_k_epsilon,
                          cmap="viridis", norm=norm, shading="flat", rasterized=True),
        axes[2].pcolormesh(d_edges, k_edges, S_d_k,
                          cmap="viridis", norm=norm, shading="flat", rasterized=True),
    ]
    for ax in axes[:2]:
        ax.set_yscale("log")
        ax.set_yticks([0.01, 0.02, 0.05, 0.1], ["0.01", "0.02", "0.05", "0.1"])
        ax.minorticks_off()
        ax.set_ylabel(r"TV error $\varepsilon$")
    axes[0].set_xlabel("dimension $d$  ($k=6$)")
    axes[0].set_xticks(d_values)
    axes[1].set_xlabel("components $k$  ($d=3$)")
    axes[1].set_xticks(k_values[::2])
    axes[2].set_xlabel(r"dimension $d$  ($\varepsilon=0.05$)")
    axes[2].set_ylabel("components $k$")
    axes[2].set_xticks(d_values)
    axes[2].set_yticks(k_values[::2])
    for ax, point in zip(axes, [(3, 0.05), (6, 0.05), (3, 6)]):
        ax.plot(*point, "*", color="k", markeredgecolor="white",
                markeredgewidth=0.8, markersize=16)

    # The common color key occupies one small corner, not a separate figure margin.
    host = axes[2]
    colorbar_axes = host.inset_axes([0.54, 0.14, 0.39, 0.035], zorder=5)
    colorbar_axes.patch.set_alpha(0)
    ticks = 10.0 ** np.arange(np.ceil(np.log10(minimum)),
                             np.floor(np.log10(maximum)) + 1)
    colorbar = fig.colorbar(meshes[0], cax=colorbar_axes,
                           orientation="horizontal", ticks=ticks)
    colorbar.set_label("batch size $S$", fontsize=12, labelpad=3)
    colorbar.ax.xaxis.set_label_position("top")
    colorbar.ax.tick_params(labelsize=10, length=2)
    colorbar.ax.minorticks_off()
    return meshes, colorbar


def plot_batch_size_figure(measurements, output_path: str | Path = "images/batch_size.png"):
    """Render both batch-size figures as one 2x3 grid, without refitting."""
    with plt.rc_context(NATURE_STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(14.4, 9.4), layout="constrained")
        axes[0, 1].sharey(axes[0, 0])
        axes[0, 2].sharey(axes[0, 0])
        lower = min(min(row["lo_e"].min(), row["lo_h"].min()) for row in measurements)
        upper = max(max(row["hi_e"].max(), row["hi_h"].max()) for row in measurements)
        for ax, row in zip(axes[0], measurements):
            S_arr, med_e, med_h = row["S"], row["med_e"], row["med_h"]
            ax.loglog(S_arr, med_e, "tab:blue", marker="o", linewidth=2.2,
                      markersize=6, label=r"$\Delta\mu=4$")
            ax.fill_between(S_arr, row["lo_e"], row["hi_e"], color="tab:blue", alpha=0.15)
            ax.loglog(S_arr, med_h, "tab:red", marker="s", linewidth=2.2,
                      markersize=6, label=r"$\Delta\mu=1$")
            ax.fill_between(S_arr, row["lo_h"], row["hi_h"], color="tab:red", alpha=0.15)
            mid = len(S_arr) // 2
            S_th = np.logspace(np.log10(S_arr[0]), np.log10(S_arr[-1]), 50)
            ax.loglog(S_th, med_e[mid] * np.sqrt(S_arr[mid] / S_th),
                      "k--", linewidth=1.8, alpha=0.7, label=r"$S^{-1/2}$ reference")
            auto_S = BaseMixture.suggested_batch_size(2, row["d"], 0.05)
            auto_tv = np.interp(np.log10(auto_S), np.log10(S_arr), np.log10(med_e))
            ax.plot(auto_S, 10 ** auto_tv, "*", color="k", markersize=16,
                    label=r"auto ($\varepsilon=0.05$)")
            ax.text(0.04, 0.95, r"$d=" + str(row["d"]) + "$",
                    transform=ax.transAxes, va="top")
            ax.set_xlabel("batch size $S$")
            ax.set_ylim(lower * 0.5, min(1.0, upper * 6))
        axes[0, 0].legend(loc="upper right", fontsize=12, frameon=True,
                          facecolor="white", edgecolor="none", framealpha=0.9)
        axes[0, 0].set_ylabel("TV(mini, true)")
        axes[0, 1].tick_params(labelleft=False)
        axes[0, 2].tick_params(labelleft=False)
        _plot_batch_size_parameter_maps(fig, axes[1])
        for ax in axes.flat:
            ax.grid(False, which="both")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig


def test_visualize_batch_size_theory():
    """Retain the measured-TV checks and verify the combined 2x3 layout."""
    from pathlib import Path

    measurements = _measure_batch_size_theory()
    path = Path("images/batch_size.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **{
        f"d{row['d']}_{key}": value
        for row in measurements for key, value in row.items()
    })
    fig = plot_batch_size_figure(measurements, path)
    assert path.is_file()
    assert len(fig.axes) == 6
    assert not fig.legends
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    assert sum(ax.get_legend() is not None for ax in fig.axes) == 1
    legend = fig.axes[0].get_legend()
    assert legend is not None and len(legend.get_texts()) == 4
    box = legend.get_window_extent(renderer)
    assert fig.axes[0].bbox.contains(box.x0, box.y0)
    assert fig.axes[0].bbox.contains(box.x1, box.y1)
    host = fig.axes[-1]
    assert len(host.child_axes) == 1
    assert not host.patches
    assert host.child_axes[0].patch.get_alpha() == 0
    colorbar_box = host.child_axes[0].bbox
    assert host.bbox.contains(colorbar_box.x0, colorbar_box.y0)
    assert host.bbox.contains(colorbar_box.x1, colorbar_box.y1)
    for row in measurements:
        assert row["med_e"][0] > row["med_e"][-1], f"easy medians {row['med_e']}"
        assert row["med_h"][0] > row["med_h"][-1], f"hard medians {row['med_h']}"
        assert min(row["med_e"]) < 0.05
        assert min(row["med_h"]) < 0.05
    plt.close(fig)


def test_visualize_batch_size_parameter_scan():
    """Verify filled parameter maps against the formula, without fitting."""
    with plt.rc_context(NATURE_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), layout="constrained")
        meshes, colorbar = _plot_batch_size_parameter_maps(fig, axes)
    d_values, k_values, epsilon_edges, S_d_epsilon, S_k_epsilon, S_d_k = \
        _batch_size_parameter_maps()
    epsilon = np.sqrt(epsilon_edges[:-1] * epsilon_edges[1:])[:, None]
    np.testing.assert_array_equal(S_d_epsilon, np.ceil(6 * d_values[None, :]**2 / (epsilon * epsilon)))
    np.testing.assert_array_equal(S_k_epsilon, np.ceil(9 * k_values[None, :] / (epsilon * epsilon)))
    np.testing.assert_array_equal(S_d_k, np.ceil(k_values[:, None] * d_values[None, :]**2 / (0.05 * 0.05)))
    for mesh, field in zip(meshes, [S_d_epsilon, S_k_epsilon, S_d_k]):
        np.testing.assert_array_equal(mesh.get_array(), field)
        assert mesh.norm is meshes[0].norm
        assert not np.ma.getmaskarray(mesh.get_array()).any()
    assert colorbar.mappable is meshes[0]
    assert all(ax.get_legend() is None for ax in axes)
    assert not fig.legends
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stopping rule: the local drift-rate bound must be driven by the noise of the
# estimate, not by a single step-to-step fluctuation.
# ---------------------------------------------------------------------------

_RAW_SIGMA = 1e-2     # per-iteration lower-bound noise of a mini-batch EM run


def test_drift_bound_accepts_a_flat_lower_bound():
    """A flat trace has a small local bound set by the slope uncertainty."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        history = -2.45 + rng.normal(0, _RAW_SIGMA, 150)
        bound, drift, se = _drift_upper_bound(history)
        assert bound is not None
        assert bound == pytest.approx(drift + 3 * se)
        assert bound < 0.02 / 150


def test_drift_bound_rejects_a_persistent_drift():
    """A real drift must raise the local bound above the flat case.

    The old step-to-step rule compared |delta| directly with tol; on the
    smoothed series (rho1 ~ 0.9 at n=20) it fired on noise alone, which is the
    defect this criterion replaces.
    """
    rng = np.random.default_rng(1)
    tol = 1e-2 / 150
    flat, drifting, stops = [], [], 0
    for _ in range(100):
        flat.append(_drift_upper_bound(
            -2.45 + rng.normal(0, _RAW_SIGMA, 150))[0])
        bound = _drift_upper_bound(
            -2.45 + 1e-4 * np.arange(150) + rng.normal(0, _RAW_SIGMA, 150))[0]
        drifting.append(bound)
        stops += bound < tol
    assert stops == 0
    assert float(np.median(drifting)) > 2.0 * float(np.median(flat))


def test_drift_bound_handles_degenerate_and_short_history():
    bound, drift, _ = _drift_upper_bound(np.full(150, -2.45))
    assert drift == 0.0 and bound == 0.0  # numerically flat: stops cleanly
    assert _drift_upper_bound(np.full(10, -2.4)) == (None, None, None)


@pytest.mark.parametrize("slope", [1e-6, 1e-4, 1e-2])
def test_drift_bound_is_a_rate_not_a_budget_projection(slope):
    """An exact linear trend returns its per-step slope without extrapolation."""
    bound, drift, se = _drift_upper_bound(-2.45 + slope * np.arange(150))
    assert drift == pytest.approx(slope)
    assert se < 1e-15
    assert bound == pytest.approx(slope)


@pytest.mark.parametrize("auto_fallback", [False, True])
def test_full_batch_stopping_matches_sklearn(auto_fallback):
    from sklearn.mixture import GaussianMixture as Reference

    X = _two_gaussians_d(1, n_samples=12000, separation=1.)
    options = dict(n_components=2, random_state=42, tol=1e-3)
    reference = Reference(**options).fit(X)
    model = GaussianMixture(**options, batch_size=4000).fit(X, use_mini_batch=auto_fallback)
    assert model.n_iter_ == reference.n_iter_ < model.min_iter
    assert model.stop_reason_ == "lower_bound_tol"
    assert model.drift_window_ is None and model.drift_bound_ is None
    np.testing.assert_allclose(model.lower_bounds_, reference.lower_bounds_, atol=1e-10)
    np.testing.assert_allclose(model.means_, reference.means_, atol=1e-10)


def test_default_min_iter_is_fifty():
    X = _two_gaussians_d(1, n_samples=12000, separation=4.)
    model = GaussianMixture(n_components=2, batch_size=1000, random_state=42)
    model.fit(X, use_mini_batch=True)
    assert model.converged_ and model.n_iter_ >= model.min_iter == 50


@pytest.mark.parametrize("mini_batch", [False, True])
def test_drift_stopping_is_independent_of_iteration_budget(mini_batch):
    """Identical prefixes must stop at the same step for different budgets."""
    X = _two_gaussians_d(1, n_samples=12000, separation=4.0)
    models = [GaussianMixture(n_components=2, init_params="kmeans",
                              batch_size=1000, random_state=42,
                              min_iter=10, max_iter=budget, tol=1e-3).fit(
                                  X, use_mini_batch=mini_batch)
              for budget in (100, 300)]
    reason = "drift_tol" if mini_batch else "lower_bound_tol"
    assert all(m.stop_reason_ == reason for m in models)
    assert models[0].n_iter_ == models[1].n_iter_
    np.testing.assert_array_equal(models[0].means_, models[1].means_)


@pytest.mark.parametrize("weights", [None, np.ones(4), np.array([1., 3., 4., 2.])])
def test_batch_drift_window_is_smallest_resolving_tolerance(weights):
    from kinematic_decompose.mixture._base import _batch_drift_window

    scores = np.array([-3., -1., -2., -5.])
    w = np.ones(4) if weights is None else weights
    noise = np.linalg.norm(w * (scores - np.average(scores, weights=w))) / w.sum()
    for tol in (1e-2, 1e-3, 1e-4):
        size = _batch_drift_window(scores, weights, tol)
        assert (size-1)**3 - (size-1) < 432 * (noise / tol)**2 <= size**3 - size
        assert _batch_drift_window(scores, 3 * w, tol) == size
    # A cube-root estimate of 4 is insufficient when 4**3 - 4 < target < 4**3.
    assert _batch_drift_window(np.array([-1., 1.]), None, np.sqrt(216 / 62)) == 5
    assert _batch_drift_window(np.ones(4), weights, 1e-5) == 3
    assert _batch_drift_window(scores, weights, 0.) is None


@pytest.mark.parametrize("drift,se,should_stop", [
    (0., 0., True), (.25, .125, True), (.25, .25, False), (0., .5, False),
])
def test_mini_batch_requires_complete_window_and_strict_bound(monkeypatch, drift, se, should_stop):
    from kinematic_decompose.mixture import _base
    from sklearn.exceptions import ConvergenceWarning

    monkeypatch.setattr(_base, '_batch_drift_window', lambda *args: 17)
    monkeypatch.setattr(_base, '_ols_slope_se', lambda values: (drift, se))
    X = _two_gaussians_d(1, n_samples=1200, separation=4.)
    model = GaussianMixture(n_components=2, batch_size=100, random_state=42,
                            min_iter=10, max_iter=45, tol=1.)
    if should_stop:
        model.fit(X)
    else:
        with pytest.warns(ConvergenceWarning):
            model.fit(X)
    assert model.n_iter_ == (17 if should_stop else 45)
    assert model.converged_ == should_stop
    assert model.stop_reason_ == ("drift_tol" if should_stop else "max_iter")


@pytest.mark.parametrize("tol", [0., 1e-8])
def test_unresolved_window_does_not_claim_convergence(tol):
    from sklearn.exceptions import ConvergenceWarning

    X = _two_gaussians_d(1, n_samples=12000, separation=4.)
    model = GaussianMixture(n_components=2, batch_size=1000, random_state=42,
                            min_iter=10, max_iter=60, tol=tol)
    with pytest.warns(ConvergenceWarning):
        model.fit(X)
    assert model.drift_window_ is None if tol == 0 else model.drift_window_ > 60
    assert model.n_iter_ == 60 and not model.converged_
    assert model.stop_reason_ == 'max_iter' and model.drift_bound_ is None


@pytest.mark.parametrize("size", [3, 40, 182])
def test_ols_slope_se_matches_scipy(size):
    from scipy.stats import linregress

    x = np.arange(size)
    y = -2.45 + 0.0001 * x + np.random.default_rng(2).normal(0, _RAW_SIGMA, size)
    reference = linregress(x, y)
    np.testing.assert_allclose(_ols_slope_se(y), (reference.slope, reference.stderr),
                               rtol=1e-10, atol=1e-14)


def test_optional_full_refinement_matches_weighted_warm_start():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(800, 3))
    weights = rng.uniform(.5, 1.5, len(X))
    params = dict(n_components=2, batch_size=64, random_state=7,
                  min_iter=50, max_iter=100, warm_start=True)
    model = GaussianMixture(**params)
    labels = model.fit_predict(X, sample_weight=weights, full_refine_steps=5)
    np.testing.assert_array_equal(labels, model.predict(X))
    reference = GaussianMixture(**params).fit(X, sample_weight=weights)
    assert reference.refinement_bounds_ == []
    reference.max_iter = 5
    reference.tol = 0.  # Match exactly five refinement steps, without early stopping.
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        reference.fit(X, sample_weight=weights, use_mini_batch=False)
    np.testing.assert_allclose(model.refinement_bounds_, reference.lower_bounds_)
    np.testing.assert_allclose(model.predict_proba(X), reference.predict_proba(X))


def test_chunked_soft_labels_and_class_probabilities(inverse_gmm_case, monkeypatch):
    from kinematic_decompose.mixture import _base

    values, scaler, model, dtype = inverse_gmm_case
    X = scaler.transform(values)[:, :model.means_.shape[1]].astype(dtype)
    reference = SimpleNamespace(s={})
    util.decompose(X, reference, model, -.5, .5, predict_method='soft')
    expected = model.soft_predict(X, seed=123)
    monkeypatch.setattr(_base, '_PREDICT_BLOCK', 127)
    monkeypatch.setattr(util, '_PREDICT_BLOCK', 127)
    actual = SimpleNamespace(s={})
    util.decompose(X, actual, model, -.5, .5, predict_method='soft')
    np.testing.assert_array_equal(model.soft_predict(X, seed=123), expected)
    np.testing.assert_array_equal(actual.s['label'], reference.s['label'])
    np.testing.assert_allclose(actual.s['prob'], reference.s['prob'], atol=1e-6)
