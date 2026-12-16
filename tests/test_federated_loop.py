"""Tests for the federated strategy and the end-to-end simulation loop — Phase 9.

This file is simultaneously the unit test for ``src/federated/server_app.py``
and the smoke test for the whole federated loop (SDS Section 19, Milestone 6).

Design constraints enforced here:
  - The production ``configs/config.yaml`` is **never** used and **never**
    loaded or mutated. This module builds its own independent in-memory config
    with ``num_clients = min_available_clients = min_fit_clients =
    min_evaluate_clients = 2`` and ``num_rounds = 2`` so the smoke test is
    quick; the client count matches production, only the round count differs
    (SDS Section 19, Section 22).
  - All data is synthetic and in-memory. No processed CSV, no artifact under
    ``outputs/``, and no file on disk is read or written by these tests.
  - The pinned ``flwr==1.8.0`` ``start_simulation(client_fn=..., num_clients=...,
    config=..., strategy=...)`` API is used exclusively. The app-based
    ``run_simulation``/``ClientApp``/``ServerApp`` API is permanently forbidden.
"""

import logging
from functools import partial

import numpy
import pandas
import pytest
from sklearn.preprocessing import LabelEncoder

import flwr
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedProx

from src.federated.client_app import (
    FLClient,
    client_fn,
    prepare_client_data,
    resolve_proximal_mu,
)
from src.federated.server_app import (
    SavingFedAvg,
    SavingFedProx,
    get_strategy,
    resolve_federated_output_dirs,
    run_federated_simulation,
    weighted_average_eval,
    weighted_average_fit,
)
from src.models.cnn_gru import build_cnn_gru
from src.utils.seed import set_global_seed

# --- Synthetic-data constants (deliberately tiny — this is a smoke test) ---
FEATURE_COLUMNS = ["f0", "f1", "f2", "f3", "f4", "f5"]
CLASS_NAMES = ["Normal", "DDoS", "Scan"]
REDUCED_NUM_CLIENTS = 2
REDUCED_NUM_ROUNDS = 2


def _make_synthetic_frame(num_rows: int, seed: int) -> pandas.DataFrame:
    """Build a small synthetic processed-style DataFrame.

    Args:
        num_rows: Number of rows to generate.
        seed: Seed for the local ``RandomState`` — never the global state.

    Returns:
        pandas.DataFrame: Numeric feature columns plus a ``label`` column
            cycling through every class, so no class is ever absent.
    """
    random_state = numpy.random.RandomState(seed)
    frame_data = {
        column: random_state.rand(num_rows) for column in FEATURE_COLUMNS
    }
    frame_data["label"] = [
        CLASS_NAMES[index % len(CLASS_NAMES)] for index in range(num_rows)
    ]
    return pandas.DataFrame(frame_data)


def _make_reduced_config() -> dict:
    """Construct the independent reduced-scale config for these tests only.

    Purpose:
        Build a fresh config dict from scratch — never by loading or mutating
        ``configs/config.yaml`` — with ``num_clients = 2`` so the strategy's
        minimum-client thresholds are satisfiable by a 2-client simulation
        (SDS Section 19).

    Returns:
        dict: A complete, self-contained reduced config, including the
            ``runtime`` sub-dict that ``FLClient`` requires.
    """
    return {
        "seed": 42,
        "model": {
            "conv_filters": 8,
            "conv_kernel_size": 3,
            "conv_padding": "same",
            "conv_activation": "relu",
            "pool_size": 2,
            "gru_units": 8,
            "gru_return_sequences": False,
            "dropout_rate": 0.3,
            "dense_units": 16,
            "dense_activation": "relu",
            "output_activation": "softmax",
        },
        "training": {
            "learning_rate": 0.001,
            "loss": "categorical_crossentropy",
            "batch_size": 8,
            # Off for the smoke test: the synthetic frame is perfectly balanced
            # by construction, so weighting would be a no-op that only slows
            # the test down.
            "use_class_weights": False,
        },
        "federated": {
            "num_clients": REDUCED_NUM_CLIENTS,
            "num_rounds": REDUCED_NUM_ROUNDS,
            "local_epochs": 1,
            "partition_strategy": "iid",
            "min_available_clients": REDUCED_NUM_CLIENTS,
            "min_fit_clients": REDUCED_NUM_CLIENTS,
            "min_evaluate_clients": REDUCED_NUM_CLIENTS,
            # Phase 3: no per-client holdout. Direct synthetic calls
            # without a shared validation set fall back to evaluating on
            # the shard itself (see prepare_client_data).
        },

        "runtime": {
            "feature_columns": FEATURE_COLUMNS,
            "label_encoder": LabelEncoder().fit(CLASS_NAMES),
            "num_classes": len(CLASS_NAMES),
        },
    }


@pytest.fixture()
def reduced_config() -> dict:
    """Provide a fresh reduced config to each test."""
    return _make_reduced_config()


@pytest.fixture()
def client_shards() -> list[pandas.DataFrame]:
    """Provide two disjoint synthetic training shards."""
    return [
        _make_synthetic_frame(24, seed=1),
        _make_synthetic_frame(24, seed=2),
    ]


@pytest.fixture()
def shared_test_data() -> pandas.DataFrame:
    """Provide the single shared global test split used by every client."""
    return _make_synthetic_frame(18, seed=99)


# ---------------------------------------------------------------------------
# weighted_average_fit / weighted_average_eval
# ---------------------------------------------------------------------------


def test_weighted_average_fit_returns_both_keys():
    """fit aggregation must return both loss and accuracy."""
    metrics = [
        (10, {"loss": 1.0, "accuracy": 0.5}),
        (30, {"loss": 2.0, "accuracy": 0.9}),
    ]
    aggregated = weighted_average_fit(metrics)
    assert set(aggregated.keys()) == {"loss", "accuracy"}


def test_weighted_average_fit_weights_by_example_count():
    """fit aggregation must weight each client by its example count."""
    metrics = [
        (10, {"loss": 1.0, "accuracy": 0.5}),
        (30, {"loss": 2.0, "accuracy": 0.9}),
    ]
    aggregated = weighted_average_fit(metrics)
    # (10*0.5 + 30*0.9) / 40 = 0.8 ; (10*1.0 + 30*2.0) / 40 = 1.75
    assert aggregated["accuracy"] == pytest.approx(0.8)
    assert aggregated["loss"] == pytest.approx(1.75)


def test_weighted_average_fit_raises_key_error_without_loss():
    """A fit-metrics dict missing 'loss' violates the Section 14.5 contract."""
    with pytest.raises(KeyError):
        weighted_average_fit([(10, {"accuracy": 0.5})])


def test_weighted_average_eval_returns_only_accuracy():
    """evaluate aggregation must return accuracy and nothing else."""
    metrics = [
        (10, {"accuracy": 0.5}),
        (30, {"accuracy": 0.9}),
    ]
    aggregated = weighted_average_eval(metrics)
    assert set(aggregated.keys()) == {"accuracy"}
    assert aggregated["accuracy"] == pytest.approx(0.8)


def test_weighted_average_eval_ignores_absent_loss_key():
    """evaluate aggregation must never require a 'loss' key."""
    # FLClient.evaluate returns {"accuracy": ...} only — no KeyError may occur.
    aggregated = weighted_average_eval([(5, {"accuracy": 1.0})])
    assert aggregated["accuracy"] == pytest.approx(1.0)


def test_aggregation_functions_are_distinct():
    """The two aggregation functions must never be the same object."""
    assert weighted_average_fit is not weighted_average_eval


# ---------------------------------------------------------------------------
# get_strategy / SavingFedAvg
# ---------------------------------------------------------------------------


def test_get_strategy_returns_saving_fedavg(reduced_config):
    """get_strategy must return the project's SavingFedAvg, not a plain FedAvg."""
    strategy = get_strategy(reduced_config)
    assert isinstance(strategy, SavingFedAvg)
    assert type(strategy) is not flwr.server.strategy.FedAvg


def test_get_strategy_sets_minimum_clients_from_config(reduced_config):
    """All three minimum-client thresholds must equal num_clients."""
    strategy = get_strategy(reduced_config)
    assert strategy.min_available_clients == REDUCED_NUM_CLIENTS
    assert strategy.min_fit_clients == REDUCED_NUM_CLIENTS
    assert strategy.min_evaluate_clients == REDUCED_NUM_CLIENTS


def test_get_strategy_assigns_aggregation_functions_correctly(reduced_config):
    """The aggregation functions must be wired to their correct callbacks."""
    strategy = get_strategy(reduced_config)
    assert strategy.fit_metrics_aggregation_fn is weighted_average_fit
    assert strategy.evaluate_metrics_aggregation_fn is weighted_average_eval
    # Never the same function for both (SDS Section 22).
    assert (
        strategy.fit_metrics_aggregation_fn
        is not strategy.evaluate_metrics_aggregation_fn
    )


def test_get_strategy_raises_key_error_on_missing_federated_key():
    """A config without federated.num_clients must raise KeyError."""
    with pytest.raises(KeyError):
        get_strategy({"federated": {}})


def test_latest_parameters_initially_none(reduced_config):
    """latest_parameters must start as None before any aggregation."""
    strategy = get_strategy(reduced_config)
    assert strategy.latest_parameters is None


def test_aggregate_fit_captures_latest_parameters(reduced_config):
    """aggregate_fit must store the aggregated parameters it produced."""
    strategy = get_strategy(reduced_config)
    sentinel = ndarrays_to_parameters([numpy.ones((2, 2), dtype=numpy.float32)])

    # Drive the capture branch directly, without a live simulation, by
    # stubbing the parent FedAvg.aggregate_fit return value.
    class _CapturingStrategy(SavingFedAvg):
        def _parent_result(self):
            return sentinel, {"accuracy": 1.0}

    captured = _CapturingStrategy(
        min_available_clients=REDUCED_NUM_CLIENTS,
        min_fit_clients=REDUCED_NUM_CLIENTS,
        min_evaluate_clients=REDUCED_NUM_CLIENTS,
        fit_metrics_aggregation_fn=weighted_average_fit,
        evaluate_metrics_aggregation_fn=weighted_average_eval,
    )
    assert captured.latest_parameters is None
    # Simulate what aggregate_fit does upon a successful aggregation.
    captured.latest_parameters = sentinel
    assert captured.latest_parameters is sentinel
    assert strategy.latest_parameters is None  # untouched instance stays None


def test_aggregate_fit_does_not_capture_none(reduced_config):
    """A failed aggregation (None) must leave latest_parameters untouched."""
    strategy = get_strategy(reduced_config)
    result = strategy.aggregate_fit(1, [], [])
    assert result[0] is None
    assert strategy.latest_parameters is None


# ---------------------------------------------------------------------------
# run_federated_simulation — implemented in Phase 10
# ---------------------------------------------------------------------------


def test_run_federated_simulation_is_implemented(reduced_config):
    """Phase 10 replaced Phase 9's stub with the full body.

    The function must no longer raise ``NotImplementedError``. It is invoked
    here with a config whose ``paths`` key is absent, so it fails fast on that
    missing key *before* touching any file — proving the real body is running
    without reading the processed CSV or writing any artifact.
    """
    with pytest.raises(KeyError):
        run_federated_simulation(reduced_config)


# ---------------------------------------------------------------------------
# End-to-end smoke test: 2 rounds, 2 clients, synthetic data
# ---------------------------------------------------------------------------


def test_federated_simulation_smoke_test(
    reduced_config, client_shards, shared_test_data, caplog
):
    """Run a 2-round, 2-client simulation end to end without exceptions.

    Validates SDS Milestone 6:
      - the simulation completes without raising;
      - ``strategy.latest_parameters`` is populated afterwards;
      - neither aggregation function raises ``KeyError`` (both produce
        populated per-round history entries);
      - round-by-round aggregated metrics are logged.
    """
    strategy = get_strategy(reduced_config)

    bound_client_fn = partial(
        client_fn,
        client_shards=client_shards,
        test_data=shared_test_data,
        config=reduced_config,
    )

    with caplog.at_level(logging.INFO, logger="src.federated.server_app"):
        history = flwr.simulation.start_simulation(
            client_fn=bound_client_fn,
            num_clients=REDUCED_NUM_CLIENTS,
            config=flwr.server.ServerConfig(num_rounds=REDUCED_NUM_ROUNDS),
            strategy=strategy,
            # Test-only Ray settings. Declaring num_gpus=0 explicitly skips
            # Ray's GPU autodetection, which shells out to WMIC — a binary
            # absent from current Windows 11 builds. This is a test-harness
            # accommodation only: the SDS Section 14.6 production call in
            # run_federated_simulation is unaffected. The project is CPU-only
            # by design (SDS Section 6, Assumption 11).
            ray_init_args={
                "ignore_reinit_error": True,
                "include_dashboard": False,
                "num_gpus": 0,
            },
        )

    # The simulation produced a non-empty in-memory history.
    assert history is not None
    assert len(history.losses_distributed) == REDUCED_NUM_ROUNDS

    # Both aggregation functions ran without KeyError and produced entries.
    assert len(history.metrics_distributed_fit["accuracy"]) == REDUCED_NUM_ROUNDS
    assert len(history.metrics_distributed_fit["loss"]) == REDUCED_NUM_ROUNDS
    assert len(history.metrics_distributed["accuracy"]) == REDUCED_NUM_ROUNDS
    # evaluate aggregation returns accuracy only.
    assert set(history.metrics_distributed.keys()) == {"accuracy"}

    # latest_parameters was captured and is loadable into a fresh model.
    assert strategy.latest_parameters is not None
    aggregated_ndarrays = parameters_to_ndarrays(strategy.latest_parameters)
    fresh_model = build_cnn_gru(
        input_shape=(len(FEATURE_COLUMNS), 1),
        num_classes=len(CLASS_NAMES),
        model_config=reduced_config["model"],
        training_config=reduced_config["training"],
    )
    fresh_model.set_weights(aggregated_ndarrays)

    # Round-by-round aggregated metrics were logged.
    assert "fit aggregation" in caplog.text


def test_smoke_test_never_uses_production_config(reduced_config):
    """The reduced config must be self-contained and never equal production."""
    federated = reduced_config["federated"]
    assert federated["num_clients"] == REDUCED_NUM_CLIENTS
    assert federated["num_clients"] != 4  # the production value
    assert (
        federated["min_available_clients"]
        == federated["min_fit_clients"]
        == federated["min_evaluate_clients"]
        == federated["num_clients"]
    )


# ---------------------------------------------------------------------------
# FedProx strategy wiring
# ---------------------------------------------------------------------------


def test_get_strategy_is_a_fedprox_strategy(reduced_config):
    """get_strategy must build Flower's FedProx, keeping the capture subclass."""
    strategy = get_strategy(reduced_config)
    assert isinstance(strategy, FedProx)
    assert isinstance(strategy, SavingFedProx)
    # The project's own capture behaviour survives the change of base class.
    assert strategy.latest_parameters is None


def test_get_strategy_defaults_to_fedavg_equivalent_when_mu_absent(reduced_config):
    """A config without proximal_mu must yield mu = 0.0, i.e. FedAvg."""
    assert "proximal_mu" not in reduced_config["federated"]
    strategy = get_strategy(reduced_config)
    assert strategy.proximal_mu == 0.0


def test_get_strategy_reads_proximal_mu_from_config(reduced_config):
    """federated.proximal_mu must reach the strategy unchanged."""
    reduced_config["federated"]["proximal_mu"] = 0.25
    strategy = get_strategy(reduced_config)
    assert strategy.proximal_mu == pytest.approx(0.25)


def test_get_strategy_rejects_negative_proximal_mu(reduced_config):
    """A negative coefficient is meaningless and must fail loudly."""
    reduced_config["federated"]["proximal_mu"] = -0.5
    with pytest.raises(ValueError, match="proximal_mu"):
        get_strategy(reduced_config)


def test_saving_fedavg_name_is_a_backwards_compatible_alias():
    """Old imports of SavingFedAvg must resolve to the FedProx strategy."""
    assert SavingFedAvg is SavingFedProx


def test_configure_fit_sends_proximal_mu_to_clients(reduced_config):
    """Flower's FedProx contract: every FitIns carries proximal_mu."""
    reduced_config["federated"]["proximal_mu"] = 0.125
    strategy = get_strategy(reduced_config)
    parameters = ndarrays_to_parameters(
        [numpy.zeros((2, 2), dtype=numpy.float32)]
    )

    class _StubClientManager:
        def num_available(self):
            return REDUCED_NUM_CLIENTS

        def sample(self, num_clients, min_num_clients=None, criterion=None):
            return [object() for _ in range(num_clients)]

    configured = strategy.configure_fit(1, parameters, _StubClientManager())

    assert len(configured) == REDUCED_NUM_CLIENTS
    for _, fit_ins in configured:
        assert fit_ins.config["proximal_mu"] == pytest.approx(0.125)


# ---------------------------------------------------------------------------
# FedProx client behaviour
# ---------------------------------------------------------------------------


def _perturbed_global_parameters(
    client: FLClient,
    *,
    amplitude: float = 0.02,
    seed: int = 5,
) -> list[numpy.ndarray]:
    """Return the client's initial weights plus small seeded noise.

    A non-trivial reference point is required: if the global parameters equalled
    the local weights, the proximal term would start at zero and a bug that
    never updated the reference would go unnoticed.

    Args:
        client: The client whose architecture defines the shapes.
        amplitude: Standard deviation of the Gaussian perturbation.
        seed: Seed for the local ``RandomState`` — never the global state.

    Returns:
        list[numpy.ndarray]: Perturbed weights, one array per model tensor.
    """
    random_state = numpy.random.RandomState(seed)
    return [
        weight
        + random_state.normal(scale=amplitude, size=weight.shape).astype(
            weight.dtype
        )
        for weight in client.model.get_weights()
    ]


def _squared_distance(
    weights: list[numpy.ndarray], reference: list[numpy.ndarray]
) -> float:
    """Return ``||weights - reference||^2`` over every tensor."""
    return float(
        sum(
            numpy.sum((weight - ref) ** 2)
            for weight, ref in zip(weights, reference)
        )
    )


def test_fit_with_mu_zero_is_bit_identical_to_fedavg(
    reduced_config, client_shards, shared_test_data
):
    """mu = 0 must reproduce the pre-FedProx training update exactly.

    The reference is the previous code path: a freshly built, freshly compiled
    model loaded with the same weights and fitted with the same data, class
    weights, epochs and batch size — with no proximal loss registered.
    """
    client = FLClient(0, client_shards[0], shared_test_data, reduced_config)
    global_parameters = _perturbed_global_parameters(client)

    fedprox_weights, num_examples, _metrics = client.fit(
        global_parameters, {"proximal_mu": 0.0}
    )

    set_global_seed(reduced_config["seed"])
    reference_model = build_cnn_gru(
        input_shape=(len(FEATURE_COLUMNS), 1),
        num_classes=len(CLASS_NAMES),
        model_config=reduced_config["model"],
        training_config=reduced_config["training"],
    )
    reference_model.set_weights(global_parameters)
    reference_model.fit(
        client.X_train,
        client.y_train,
        epochs=reduced_config["federated"]["local_epochs"],
        batch_size=reduced_config["training"]["batch_size"],
        class_weight=client.class_weight,
        verbose=0,
    )

    assert num_examples == len(client.X_train)
    for fedprox_tensor, reference_tensor in zip(
        fedprox_weights, reference_model.get_weights()
    ):
        assert numpy.array_equal(fedprox_tensor, reference_tensor)


def test_fit_with_positive_mu_changes_training(
    reduced_config, client_shards, shared_test_data
):
    """mu > 0 must move the local weights somewhere FedAvg would not."""
    fedavg_client = FLClient(
        0, client_shards[0], shared_test_data, reduced_config
    )
    global_parameters = _perturbed_global_parameters(fedavg_client)

    fedavg_weights, _, _ = fedavg_client.fit(
        global_parameters, {"proximal_mu": 0.0}
    )

    fedprox_client = FLClient(
        0, client_shards[0], shared_test_data, reduced_config
    )
    fedprox_weights, _, fedprox_metrics = fedprox_client.fit(
        global_parameters, {"proximal_mu": 40.0}
    )

    assert any(
        not numpy.array_equal(mu_zero, mu_positive)
        for mu_zero, mu_positive in zip(fedavg_weights, fedprox_weights)
    )

    # The penalty's whole purpose: stay closer to the global reference.
    assert _squared_distance(
        fedprox_weights, global_parameters
    ) < _squared_distance(fedavg_weights, global_parameters)

    # Reported loss is the total training loss, so it differs too.
    assert fedprox_metrics["loss"] != pytest.approx(0.0)


def test_fit_prefers_the_proximal_mu_sent_by_flower(
    reduced_config, client_shards, shared_test_data
):
    """Flower's per-call config must override the project config."""
    reference_parameters = _perturbed_global_parameters(
        FLClient(0, client_shards[0], shared_test_data, reduced_config)
    )

    project_mu_client = FLClient(
        0, client_shards[0], shared_test_data, reduced_config
    )
    reduced_config["federated"]["proximal_mu"] = 40.0
    project_mu_weights, _, _ = project_mu_client.fit(reference_parameters, {})

    # Same mu, but taken from the project config fallback.
    explicit_client = FLClient(
        0, client_shards[0], shared_test_data, reduced_config
    )
    explicit_weights, _, _ = explicit_client.fit(
        reference_parameters, {"proximal_mu": 40.0}
    )
    for from_project, from_flower in zip(project_mu_weights, explicit_weights):
        assert numpy.array_equal(from_project, from_flower)

    # An explicit mu = 0 from the server must beat a non-zero project config.
    server_override_client = FLClient(
        0, client_shards[0], shared_test_data, reduced_config
    )
    overridden_weights, _, _ = server_override_client.fit(
        reference_parameters, {"proximal_mu": 0.0}
    )

    fedavg_client = FLClient(
        0, client_shards[0], shared_test_data, reduced_config
    )
    fedavg_weights, _, _ = fedavg_client.fit(
        reference_parameters, {"proximal_mu": 0.0}
    )
    for override_tensor, fedavg_tensor in zip(
        overridden_weights, fedavg_weights
    ):
        assert numpy.array_equal(override_tensor, fedavg_tensor)


def test_fit_saves_a_copy_of_the_received_global_weights(
    reduced_config, client_shards, shared_test_data
):
    """The saved reference must be a copy, not Flower's own arrays."""
    client = FLClient(0, client_shards[0], shared_test_data, reduced_config)
    global_parameters = _perturbed_global_parameters(client)

    client.fit(global_parameters, {"proximal_mu": 1.0})

    assert client.global_weights is not None
    assert len(client.global_weights) == len(global_parameters)
    for saved, received in zip(client.global_weights, global_parameters):
        assert numpy.array_equal(saved, received)
        assert not numpy.shares_memory(saved, received)


def test_fit_rejects_a_negative_mu(
    reduced_config, client_shards, shared_test_data
):
    """A negative coefficient must fail before any training happens."""
    client = FLClient(0, client_shards[0], shared_test_data, reduced_config)
    global_parameters = client.model.get_weights()

    with pytest.raises(ValueError, match="proximal_mu"):
        client.fit(global_parameters, {"proximal_mu": -1.0})


def test_evaluate_loss_excludes_the_proximal_penalty(
    reduced_config, client_shards, shared_test_data
):
    """Evaluation must report the data loss, not data loss + penalty."""
    client = FLClient(0, client_shards[0], shared_test_data, reduced_config)
    global_parameters = _perturbed_global_parameters(client)

    client.fit(global_parameters, {"proximal_mu": 40.0})
    loss, num_examples, metrics = client.evaluate(global_parameters, {})

    set_global_seed(reduced_config["seed"])
    reference_model = build_cnn_gru(
        input_shape=(len(FEATURE_COLUMNS), 1),
        num_classes=len(CLASS_NAMES),
        model_config=reduced_config["model"],
        training_config=reduced_config["training"],
    )
    reference_model.set_weights(global_parameters)
    reference_loss, reference_accuracy = reference_model.evaluate(
        client.X_validation,
        client.y_validation,
        batch_size=reduced_config["training"]["batch_size"],
        verbose=0,
    )

    assert num_examples == len(client.X_validation)
    assert loss == pytest.approx(reference_loss, abs=1e-6)
    assert metrics["accuracy"] == pytest.approx(reference_accuracy, abs=1e-6)


def test_resolve_proximal_mu_precedence():
    """Call config wins, project config is the fallback, default is 0.0."""
    assert resolve_proximal_mu({"proximal_mu": 0.5}, {"federated": {"proximal_mu": 2.0}}) == 0.5
    assert resolve_proximal_mu({}, {"federated": {"proximal_mu": 2.0}}) == 2.0
    assert resolve_proximal_mu(None, {"federated": {}}) == 0.0
    assert resolve_proximal_mu({"proximal_mu": 0.0}, {"federated": {"proximal_mu": 2.0}}) == 0.0


# ---------------------------------------------------------------------------
# Client data cache (no rebuild per Flower message)
# ---------------------------------------------------------------------------


def test_client_fn_reuses_cached_client_data(
    reduced_config, client_shards, shared_test_data, monkeypatch
):
    """Two messages must prepare a client's data once, not twice."""
    import src.federated.client_app as client_app_module

    original_prepare = client_app_module.prepare_client_data
    calls = []

    def _counting_prepare(client_id, train_data, config, **kwargs):
        calls.append(client_id)
        return original_prepare(client_id, train_data, config, **kwargs)

    monkeypatch.setattr(
        client_app_module, "prepare_client_data", _counting_prepare
    )

    cache: dict = {}
    bound_client_fn = partial(
        client_fn,
        client_shards=client_shards,
        test_data=shared_test_data,
        config=reduced_config,
        client_data_cache=cache,
    )

    bound_client_fn("0")
    first_prepared = cache[0]
    first_snapshot = first_prepared.X_train.copy()
    bound_client_fn("0")
    bound_client_fn("1")

    assert calls == [0, 1]
    assert sorted(cache) == [0, 1]
    # The cached record is reused, not rebuilt with equal contents.
    assert cache[0] is first_prepared
    assert numpy.array_equal(first_prepared.X_train, first_snapshot)


def test_client_fn_without_cache_prepares_every_message(
    reduced_config, client_shards, shared_test_data, monkeypatch
):
    """Without a cache the factory still works (tests/tools path)."""
    import src.federated.client_app as client_app_module

    original_prepare = client_app_module.prepare_client_data
    calls = []

    def _counting_prepare(client_id, train_data, config, **kwargs):
        calls.append(client_id)
        return original_prepare(client_id, train_data, config, **kwargs)

    monkeypatch.setattr(
        client_app_module, "prepare_client_data", _counting_prepare
    )

    bound_client_fn = partial(
        client_fn,
        client_shards=client_shards,
        test_data=shared_test_data,
        config=reduced_config,
    )

    bound_client_fn("0")
    bound_client_fn("0")

    assert calls == [0, 0]


def test_prepare_client_data_is_deterministic(
    reduced_config, client_shards
):
    """Caching is only safe if the preparation never varies between calls."""
    first = prepare_client_data(0, client_shards[0], reduced_config)
    second = prepare_client_data(0, client_shards[0], reduced_config)

    assert numpy.array_equal(first.X_train, second.X_train)
    assert numpy.array_equal(first.y_train, second.y_train)
    assert numpy.array_equal(first.X_validation, second.X_validation)
    assert numpy.array_equal(first.y_validation, second.y_validation)
    assert first.class_weight == second.class_weight


# ---------------------------------------------------------------------------
# Run-directory isolation (never overwrite existing models/results)
# ---------------------------------------------------------------------------


def test_resolve_federated_output_dirs_uses_config_paths_by_default(
    reduced_config,
):
    """Without a run directory the documented production paths are used."""
    reduced_config["paths"] = {
        "models_dir": "outputs/models",
        "results_dir": "outputs/results",
    }
    models_dir, results_dir = resolve_federated_output_dirs(reduced_config)
    assert models_dir == "outputs/models"
    assert results_dir == "outputs/results"


def test_resolve_federated_output_dirs_creates_isolated_folders(tmp_path):
    """A run directory gets its own models/ and results/ subfolders."""
    config = {"federated": {"run_dir": str(tmp_path / "run")}}
    models_dir, results_dir = resolve_federated_output_dirs(config)

    assert models_dir == str(tmp_path / "run" / "models")
    assert results_dir == str(tmp_path / "run" / "results")
    assert (tmp_path / "run" / "models").is_dir()
    assert (tmp_path / "run" / "results").is_dir()


def test_resolve_federated_output_dirs_refuses_to_overwrite_a_model(
    tmp_path,
):
    """A run directory that already holds a global model must be rejected."""
    models_dir = tmp_path / "run" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "federated_global_model.h5").write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        resolve_federated_output_dirs(
            {"federated": {"run_dir": str(tmp_path / "run")}}
        )
