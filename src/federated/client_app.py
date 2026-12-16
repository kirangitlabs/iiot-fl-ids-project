"""Federated client implementation for the IIoT Federated IDS project.

Owns the single, authoritative Flower client (SDS Section 14.5). ``FLClient``
wraps one virtual client's local model and data shard; ``client_fn`` is the
factory ``flwr==1.8.0``'s ``start_simulation`` calls to build a client from a
client-ID string. No alternate client class or second factory may exist.

Ownership and reuse rules:
  - Each client gets its own disjoint shard of the FINAL training rows
    (the shared validation rows are removed before partitioning, so
    federated training uses exactly the centralized training rows) plus
    the **same shared validation split** for evaluation. The test split
    is never given to a client (Phase 3).
  - The local model comes exclusively from ``build_model``, and tensors
    exclusively from ``prepare_model_ready_data`` (SDS Section 22).
  - ``set_global_seed(config["seed"])`` runs before model instantiation,
    because Flower may run clients in separate processes (SDS Section 12).
  - Clients never persist anything; only the server saves the global model.
  - This module performs **no file I/O at all** — every value arrives via
    constructor arguments or ``config``, so the same client works unchanged
    against synthetic in-memory data and the real processed dataset.

Because SDS Section 14.5 fixes the constructor signature and forbids file I/O
here, the fitted ``LabelEncoder``, ordered feature columns, and class count
arrive in ``config["runtime"]``. ``num_classes`` therefore still originates
from ``len(class_mapping)`` in the caller and is never hardcoded (SDS §6).

FedProx (Li et al., 2018)
-------------------------
``fit()`` saves the global weights Flower just sent and adds

    (proximal_mu / 2) * ||w - w_global||^2

over the model's trainable weights to the local training loss, using
``model.add_loss``. ``proximal_mu`` is read from Flower's per-call ``config``
(the value ``flwr.server.strategy.FedProx.configure_fit`` injects), falling back
to ``config["federated"]["proximal_mu"]`` for direct calls. ``proximal_mu == 0``
adds a term that is exactly ``0.0``, so the update is bit-identical to FedAvg.
"""

import logging
from dataclasses import dataclass

import numpy
import pandas
import tensorflow
from flwr.client import NumPyClient
from sklearn.utils.class_weight import compute_class_weight


from src.models.architectures import build_model
from src.partitioning.partition_data import partition_iid
from src.preprocessing.encode_normalize import prepare_model_ready_data
from src.utils.seed import set_global_seed

# ``partition_iid`` is re-exported here because SDS Section 14.5 lists it as a
# declared dependency of ``client_fn``'s data contract: the shards handed to
# ``client_fn`` must have been produced by that single authoritative sharding
# function and by no other. Sharding itself is performed once by the
# orchestrator, never inside this module (shards arrive pre-computed).
__all__ = [
    "FLClient",
    "PreparedClientData",
    "prepare_client_data",
    "client_fn",
    "partition_iid",
    "resolve_proximal_mu",
]

#: FedProx coefficient used when neither Flower's per-call config nor the
#: project config states one. 0.0 is the documented FedAvg-equivalent value.
_DEFAULT_PROXIMAL_MU = 0.0

# Module-level logger only. Modules under src/ never create log files; the five
# fixed log files are created exclusively by experiments/ scripts via
# src.utils.logger.get_logger (SDS Section 13).
_logger = logging.getLogger(__name__)


def resolve_proximal_mu(call_config: dict, project_config: dict) -> float:
    """Resolve the FedProx coefficient for one ``fit`` call.

    Precedence is deliberate: Flower's per-call ``config`` wins, because
    ``flwr.server.strategy.FedProx.configure_fit`` is the component that owns
    ``proximal_mu`` and stamps it into every ``FitIns``. Honouring the server's
    value guarantees client and server can never disagree about the algorithm.
    The project config is the fallback for direct calls (unit tests, notebooks)
    that bypass the strategy.

    Args:
        call_config: Flower's per-call config dict, or ``None``.
        project_config: The project config dict; ``federated.proximal_mu`` is
            the fallback value.

    Returns:
        float: The coefficient, ``>= 0``. ``0.0`` means FedAvg.

    Raises:
        ValueError: If the resolved value is negative or not convertible to
            float.
    """
    sources = (call_config or {}, (project_config or {}).get("federated") or {})

    for source in sources:
        if "proximal_mu" in source:
            mu = float(source["proximal_mu"])
            if mu < 0.0:
                raise ValueError(
                    f"proximal_mu must be >= 0, received {mu}."
                )
            return mu

    return _DEFAULT_PROXIMAL_MU


@dataclass
class PreparedClientData:
    """Everything expensive a client needs that does not depend on the model.

    ``FLClient.__init__`` used to perform the local train/validation split, the
    two ``prepare_model_ready_data`` conversions, and the class-weight fit on
    every construction — and Flower 1.8.0 constructs a client for **every**
    fit/evaluate message, i.e. several times per round. This record is what
    ``client_fn`` caches so the split and the tensor conversion happen once per
    client per simulation.

    The model itself is deliberately **not** cached: a fresh model keeps the
    Adam optimizer state reset per message exactly as before, which is what
    makes ``proximal_mu == 0`` reproduce the previous FedAvg trajectory.

    Attributes:
        feature_columns: Ordered feature column names.
        label_encoder: The fitted ``LabelEncoder``.
        num_classes: ``len(class_mapping)``, never hardcoded.
        X_train: This client's local training features, ``(n, f, 1)``.
        y_train: One-hot local training labels, ``(n, num_classes)``.
        X_validation: Local validation features.
        y_validation: One-hot local validation labels.
        num_train_examples: Rows in ``X_train`` — FedAvg's aggregation weight.
        num_validation_examples: Rows in ``X_validation``.
        class_weight: Per-class weights, or ``None`` when disabled.
    """

    feature_columns: list
    label_encoder: object
    num_classes: int
    X_train: numpy.ndarray
    y_train: numpy.ndarray
    X_validation: numpy.ndarray
    y_validation: numpy.ndarray
    num_train_examples: int
    num_validation_examples: int
    class_weight: dict = None


def prepare_client_data(
    client_id: int,
    train_data: pandas.DataFrame,
    config: dict,
    validation_data: pandas.DataFrame = None,
) -> PreparedClientData:
    """Split, convert, and class-weight one client's shard exactly once.

    This is the cacheable half of ``FLClient.__init__``. It performs no model
    construction and touches no global random state, so calling it once and
    reusing the result across Flower messages cannot change training numerics.

    Args:
        client_id: This virtual client's integer identifier, for logging.
        train_data: This client's disjoint shard of the final training
            rows. Every row trains: there is no per-client holdout.
        config: Orchestrator-supplied config. Reads ``training``
            (``use_class_weights``) and ``runtime``
            (``feature_columns``, ``label_encoder``, ``num_classes``,
            optional shared ``validation_data`` and shared
            ``class_weight``).
        validation_data: Optional explicit shared validation dataframe.
            Takes precedence over ``runtime["validation_data"]``.

    Returns:
        PreparedClientData: The tensors, counts, and class weights.
    """
    runtime_config = config["runtime"]
    feature_columns = runtime_config["feature_columns"]
    label_encoder = runtime_config["label_encoder"]
    num_classes = runtime_config["num_classes"]

    # ---- Shared validation set (Phase 3) -----------------------------------
    # The orchestrator removes the shared stratified validation rows from
    # the training split BEFORE partitioning, then hands every client
    # that same validation dataframe. Clients therefore evaluate each
    # round on identical held-out validation rows, never on the test
    # split, and no shard row is withheld from training. The fallback
    # (validation = the shard itself) exists only for direct synthetic
    # calls in unit tests that build no shared validation set; the
    # production orchestrator always supplies one.
    if validation_data is not None:
        local_validation = validation_data
    elif runtime_config.get("validation_data") is not None:
        local_validation = runtime_config["validation_data"]
    else:
        local_validation = train_data
    local_train = train_data

    # The conversion is a to_numpy + reshape over the whole shard, so it is the
    # dominant cost of client construction and must not repeat per message.
    X_train, y_train = prepare_model_ready_data(
        local_train,
        local_train.index.values,
        feature_columns,
        label_encoder,
        num_classes,
    )
    X_validation, y_validation = prepare_model_ready_data(
        local_validation,
        local_validation.index.values,
        feature_columns,
        label_encoder,
        num_classes,
    )

    # ---- Shared class weights (Phase 3) ------------------------------------
    # One balanced set computed by the orchestrator from the FINAL
    # training labels (all clients' rows together) is injected via
    # ``runtime["class_weight"]`` and used verbatim, so both federated
    # runs and every centralized architecture share identical weights.
    # The local computation below is only a fallback for direct
    # synthetic calls that supply no shared weights.
    class_weight = None
    shared_class_weight = runtime_config.get("class_weight")
    if shared_class_weight is not None:
        class_weight = {
            int(cls): float(weight)
            for cls, weight in shared_class_weight.items()
        }
    elif config["training"].get("use_class_weights", False):
        y_train_int = numpy.argmax(y_train, axis=1)
        present_classes = numpy.unique(y_train_int)
        if len(present_classes) > 1:
            weights = compute_class_weight(
                class_weight="balanced",
                classes=present_classes,
                y=y_train_int,
            )
            class_weight = {
                int(cls): float(weight)
                for cls, weight in zip(present_classes, weights)
            }

    _logger.debug(
        "Client %s data prepared — local_train=%d local_val=%d "
        "class_weighted=%s",
        client_id,
        len(X_train),
        len(X_validation),
        class_weight is not None,
    )

    return PreparedClientData(
        feature_columns=feature_columns,
        label_encoder=label_encoder,
        num_classes=num_classes,
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        num_train_examples=len(X_train),
        num_validation_examples=len(X_validation),
        class_weight=class_weight,
    )


class FLClient(NumPyClient):
    """Wrap one virtual client's local model and data shard for Flower.

    The ``flwr.client.NumPyClient`` implementation used by every simulated
    client: holds one disjoint training shard plus the shared validation
    split, builds a local model via ``build_model``, and exposes
    ``get_parameters``, ``fit``, and ``evaluate`` to the simulation
    engine (SDS Section 14.5).

    Attributes:
        client_id: This virtual client's integer identifier.
        train_data: This client's disjoint training shard from ``partition_iid``.
        test_data: The shared global test split — identical for every client.
        config: The orchestrator-supplied config dict.
        feature_columns: Ordered feature column names (from
            ``feature_names.pkl``, loaded by the orchestrator).
        label_encoder: The fitted ``sklearn.preprocessing.LabelEncoder``
            (from ``label_encoder.pkl``, loaded by the orchestrator).
        num_classes: ``len(class_mapping)``, supplied by the orchestrator —
            never hardcoded here.
        model: The compiled local CNN-GRU model from ``build_cnn_gru``.
        global_weights: A copy of the last global parameters received in
            ``fit`` (``None`` before the first round). Never aliased to
            Flower's arrays.
    """

    def __init__(
        self,
        client_id: int,
        train_data: pandas.DataFrame,
        test_data: pandas.DataFrame = None,
        config: dict = None,
        prepared_data: PreparedClientData = None,
        validation_data: pandas.DataFrame = None,
    ) -> None:
        """Create one simulated federated client.

        Seeds every random source via ``set_global_seed`` **before** the model
        is instantiated, then builds the local model via ``build_model``.

        Args:
            client_id: This virtual client's integer identifier (0-based).
            train_data: This client's disjoint shard of the final
                training rows from ``partition_iid``.
            test_data: Deprecated positional placeholder kept for
                backwards-compatible call sites. Clients never evaluate
                on a test split (Phase 3); evaluation uses the shared
                validation split. Accepted and stored, never scored.
            config: Orchestrator-supplied config. Keys read here: ``seed``,
                ``model`` and ``training`` (forwarded to ``build_model``),
                and ``runtime`` (``feature_columns``, ``label_encoder``,
                ``num_classes``, optional ``architecture``,
                ``validation_data``, ``class_weight``).
            prepared_data: Optional already-prepared tensors for this
                shard, as cached by ``client_fn``. When ``None`` they are
                built here via ``prepare_client_data``.
            validation_data: Optional explicit shared validation
                dataframe, forwarded to ``prepare_client_data``.

        Raises:
            KeyError: If ``config`` is missing ``seed``, ``model``,
                ``training``, or any required ``runtime`` entry.
            ValueError: Propagated from ``build_model`` if
                ``num_classes < 2``.
        """
        self.client_id = client_id
        self.train_data = train_data
        self.test_data = test_data
        self.validation_data = validation_data
        self.config = config

        if prepared_data is None:
            prepared_data = prepare_client_data(
                client_id,
                train_data,
                config,
                validation_data=validation_data,
            )

        self.feature_columns = prepared_data.feature_columns
        self.label_encoder = prepared_data.label_encoder
        # num_classes always originates from len(class_mapping) in the caller
        # (SDS Section 6) — never a literal in this module.
        self.num_classes = prepared_data.num_classes

        self.X_train = prepared_data.X_train
        self.y_train = prepared_data.y_train
        self.X_validation = prepared_data.X_validation
        self.y_validation = prepared_data.y_validation
        self.num_train_examples = prepared_data.num_train_examples
        self.num_validation_examples = prepared_data.num_validation_examples
        self.class_weight = prepared_data.class_weight

        # MANDATORY ORDER (SDS Section 12 / 14.5): seed everything BEFORE the
        # model is instantiated, since Flower may run clients in separate
        # processes with independent random state. The model is rebuilt for
        # every message on purpose (see PreparedClientData): that is what keeps
        # the Adam slots reset per round exactly as in the FedAvg baseline.
        set_global_seed(config["seed"])

        runtime_config = config.get("runtime") or {}
        self.architecture = runtime_config.get(
            "architecture",
            (config.get("training") or {}).get("architecture", "cnn_gru"),
        )
        self.model = build_model(
            self.architecture,
            input_shape=(len(self.feature_columns), 1),
            num_classes=self.num_classes,
            model_config=config["model"],
            training_config=config["training"],
        )

        # ---- FedProx proximal term ----------------------------------------
        # ``model.get_weights()`` and ``model.weights`` share an order, so the
        # trainable subset can be addressed by position. The reference tensors
        # are plain tf.Variables (never model weights): they hold the last
        # global parameters and are re-assigned at the start of every fit.
        self.global_weights = None
        self._trainable_weight_indices = [
            index
            for index, variable in enumerate(self.model.weights)
            if variable.trainable
        ]
        if len(self._trainable_weight_indices) != len(
            self.model.trainable_weights
        ):
            raise RuntimeError(
                "Could not map trainable weights to model weight positions: "
                f"{len(self._trainable_weight_indices)} vs "
                f"{len(self.model.trainable_weights)}."
            )

        initial_weights = self.model.get_weights()
        self._proximal_reference = [
            tensorflow.Variable(
                numpy.copy(initial_weights[index]), trainable=False
            )
            for index in self._trainable_weight_indices
        ]
        # A variable (not a Python float) so changing mu between rounds does
        # not force the training graph to be rebuilt.
        self._proximal_mu = tensorflow.Variable(0.0, trainable=False)

        # Registered once, not per fit: keras accumulates every add_loss call.
        # With mu == 0 the returned term is exactly 0.0, which leaves the
        # FedAvg update bit-identical (asserted in the test suite).
        self.model.add_loss(self._proximal_penalty)

        _logger.debug(
            "Client %s initialised — local_train=%d local_val=%d "
            "class_weighted=%s proximal_tensors=%d",
            self.client_id,
            self.num_train_examples,
            self.num_validation_examples,
            self.class_weight is not None,
            len(self._proximal_reference),
        )

    def _proximal_penalty(self):
        """Return ``(mu / 2) * sum_i ||w_i - w_global_i||^2``.

        Called by Keras during ``fit`` and ``evaluate`` through the loss
        registered in ``__init__``. Both ``mu`` and the reference weights are
        variables, so the same graph serves every round and every mu.
        """
        squared_distance = tensorflow.add_n(
            [
                tensorflow.reduce_sum(
                    tensorflow.square(weight - reference)
                )
                for weight, reference in zip(
                    self.model.trainable_weights, self._proximal_reference
                )
            ]
        )
        return (self._proximal_mu / 2.0) * squared_distance

    def _store_global_weights(self, parameters: list[numpy.ndarray]) -> None:
        """Save the received global weights and point the penalty at them.

        Args:
            parameters: The global parameters Flower sent for this round. They
                are copied, never aliased, so a later ``set_weights`` or an
                in-place optimizer update cannot silently move the reference.

        Raises:
            ValueError: If the parameter count does not match the model, which
                would mean the server and client disagree about the
                architecture.
        """
        if len(parameters) != len(self.model.weights):
            raise ValueError(
                "Received "
                f"{len(parameters)} parameter tensors but the local model has "
                f"{len(self.model.weights)}. The global and local models must "
                "share one architecture."
            )

        self.global_weights = [numpy.copy(value) for value in parameters]

        for reference, index in zip(
            self._proximal_reference, self._trainable_weight_indices
        ):
            reference.assign(parameters[index])

    def _set_proximal_mu(self, mu: float) -> None:
        """Set the coefficient used by ``_proximal_penalty``."""
        self._proximal_mu.assign(numpy.float32(mu))


    def get_parameters(self, config: dict) -> list[numpy.ndarray]:
        """Return the current local model weights.

        The server uses these to initialise the global model in round 1.

        Args:
            config: Flower's per-call instruction dict. Present to satisfy the
                ``NumPyClient`` interface; no key is read from it.

        Returns:
            list[numpy.ndarray]: The local model's current weights.
        """
        return self.model.get_weights()

    def fit(
        self,
        parameters: list[numpy.ndarray],
        config: dict,
    ) -> tuple[list[numpy.ndarray], int, dict]:
        """Train the local model on this client's shard for one FL round.

        Loads the server's global weights, saves them as the proximal
        reference, and trains locally for ``federated.local_epochs`` epochs at
        ``training.batch_size``. When ``proximal_mu > 0`` the training loss is
        augmented with ``(mu / 2) * ||w - w_global||^2`` (FedProx).

        Args:
            parameters: The global model weights sent by the server.
            config: Flower's per-call instruction dict. ``proximal_mu`` is read
                from here when present — ``FedProx.configure_fit`` stamps it
                into every ``FitIns`` — and the project config's
                ``federated.proximal_mu`` is the fallback. Epochs and batch
                size always come from the project config.

        Returns:
            tuple[list[numpy.ndarray], int, dict]: updated local weights,
                ``self.num_train_examples`` (the LOCAL TRAINING count, i.e.
                shard minus local validation split, used as FedAvg's
                aggregation weight), and the final local epoch's
                ``{"loss", "accuracy"}``. With ``proximal_mu > 0`` the reported
                ``loss`` is the total training loss, i.e. data loss plus the
                proximal penalty. **Both metric keys are always present**,
                since ``weighted_average_fit`` requires both (SDS Section
                14.5 / 14.6).

        Raises:
            ValueError: If ``proximal_mu`` is negative or the received
                parameters do not match the local architecture.
            Propagates any Keras training exception after logging it at ERROR
            level.
        """
        try:
            proximal_mu = resolve_proximal_mu(config, self.config)

            self.model.set_weights(parameters)
            # FedProx reference point: the weights just received, copied before
            # a single gradient step moves them.
            self._store_global_weights(parameters)
            self._set_proximal_mu(proximal_mu)

            try:
                # Tensors were prepared once per simulation via the sole
                # tensor-preparation entry point (SDS Section 14.2 / 22) and
                # are reused across every round.
                history = self.model.fit(
                    self.X_train,
                    self.y_train,
                    epochs=self.config["federated"]["local_epochs"],
                    batch_size=self.config["training"]["batch_size"],
                    class_weight=self.class_weight,
                    verbose=0,
                )
            finally:
                # The penalty belongs to training only; leaving it active
                # would inflate the loss reported by a later evaluate().
                self._set_proximal_mu(0.0)

            # Final local epoch's values — both keys are mandatory.
            metrics = {
                "loss": float(history.history["loss"][-1]),
                "accuracy": float(history.history["accuracy"][-1]),
            }

            _logger.debug(
                "Client %s fit complete — examples=%d mu=%.6g loss=%.6f "
                "accuracy=%.6f",
                self.client_id,
                self.num_train_examples,
                proximal_mu,
                metrics["loss"],
                metrics["accuracy"],
            )

            # The example count is the client's training count (its whole
            # shard: Phase 3 has no per-client holdout), which is FedAvg's
            # aggregation weight.
            return (
                self.model.get_weights(),
                self.num_train_examples,
                metrics,
            )


        except Exception:
            _logger.error(
                "Client %s failed during local training.",
                self.client_id,
                exc_info=True,
            )
            raise

    def evaluate(
        self,
        parameters: list[numpy.ndarray],
        config: dict,
    ) -> tuple[float, int, dict]:
        """Evaluate the global weights on the shared validation split.

        Every client scores the same shared validation rows each round
        (Phase 3), so distributed evaluation is directly comparable to
        the server-side validation evaluation. The test split is never
        touched by a client; the server evaluates it once, after the
        last round.

        Args:
            parameters: The global model weights sent by the server.
            config: Flower's per-call instruction dict. Present to satisfy the
                ``NumPyClient`` interface; no key is read from it.

        Returns:
            tuple[float, int, dict]: ``loss`` first, so Flower aggregates it
                natively into ``history.losses_distributed``;
                ``self.num_validation_examples`` as the aggregation weight;
                and ``{"accuracy": ...}``. **Only ``accuracy`` is present**,
                since ``weighted_average_eval`` reads only that key
                (SDS Section 14.5 / 14.6).

        Raises:
            Propagates any Keras evaluation exception after logging it at ERROR
            level.
        """
        try:
            self.model.set_weights(parameters)

            # Evaluation measures the data loss only. The proximal penalty is a
            # training-time regulariser, so it must not inflate the distributed
            # loss; with mu pinned to 0 the term is exactly 0.0 and this loss is
            # the FedAvg one.
            self._set_proximal_mu(0.0)

            # The shared validation split, cached in __init__. The test
            # split is deliberately not touched here: it is evaluated
            # exactly once by the server, after the last round.
            loss, accuracy = self.model.evaluate(
                self.X_validation,
                self.y_validation,
                batch_size=self.config["training"]["batch_size"],
                verbose=0,
            )

            _logger.debug(
                "Client %s evaluate complete — local_val_examples=%d "
                "loss=%.6f accuracy=%.6f",
                self.client_id,
                self.num_validation_examples,
                float(loss),
                float(accuracy),
            )

            return (
                float(loss),
                self.num_validation_examples,
                {"accuracy": float(accuracy)},
            )


        except Exception:
            _logger.error(
                "Client %s failed during local evaluation.",
                self.client_id,
                exc_info=True,
            )
            raise


def client_fn(
    cid: str,
    *,
    client_shards: list[pandas.DataFrame],
    test_data: pandas.DataFrame = None,
    config: dict,
    client_data_cache: dict = None,
    validation_data: pandas.DataFrame = None,
):
    """Instantiate the client Flower's simulation engine asks for.

    The factory required by ``flwr.simulation.start_simulation``. The
    orchestrator binds the shards, the shared validation split, and the
    config once via ``functools.partial``, so Flower only ever supplies
    ``cid`` and nothing is re-read from disk on any call.

    ``client_data_cache`` removes the per-message rebuild: Flower 1.8.0 calls
    this factory for every fit/evaluate message, and the tensor conversion
    over a client's whole shard is the expensive part of building one. The
    prepared tensors are stored per client ID and reused for the rest
    of the simulation; the Keras model is still rebuilt per message, so local
    optimizer state is reset exactly as before.

    Args:
        cid: The client ID, which Flower always passes as a string.
        client_shards: The pre-computed disjoint final-training shards
            produced once by ``partition_iid``. Bound by the orchestrator
            (keyword-only, closure-style) — never computed here.
        test_data: Deprecated placeholder kept for backwards-compatible
            call sites. Never used for evaluation (Phase 3).
        config: The project config dict, bound by the orchestrator. Its
            ``runtime`` block may carry the shared ``validation_data``
            and ``class_weight``.
        client_data_cache: Optional mutable mapping owned by the orchestrator
            for the duration of one simulation. Each Ray actor receives its own
            copy, so a cache can never leak between simulations or clients.
        validation_data: The single shared validation split, identical
            for every client. Bound by the orchestrator; when omitted,
            ``config["runtime"]["validation_data"]`` is used.

    Returns:
        flwr.client.Client: An ``FLClient`` instance converted via
            ``.to_client()``, as required by the ``flwr==1.8.0`` API.

    Raises:
        IndexError: If ``int(cid)`` exceeds the number of pre-loaded partitions.
        ValueError: If ``cid`` is not an integer string.
    """
    client_id = int(cid)

    if client_id >= len(client_shards) or client_id < 0:
        raise IndexError(
            f"cid {cid!r} is out of range: only {len(client_shards)} client "
            f"partitions were pre-loaded."
        )

    prepared_data = None
    if client_data_cache is not None:
        prepared_data = client_data_cache.get(client_id)
        if prepared_data is None:
            prepared_data = prepare_client_data(
                client_id,
                client_shards[client_id],
                config,
                validation_data=validation_data,
            )
            client_data_cache[client_id] = prepared_data
            _logger.debug(
                "Client %s data prepared and cached for this simulation.",
                client_id,
            )
        else:
            _logger.debug(
                "Client %s reusing cached tensors — no re-split, no "
                "re-conversion.",
                client_id,
            )

    client = FLClient(
        client_id=client_id,
        train_data=client_shards[client_id],
        test_data=test_data,
        config=config,
        prepared_data=prepared_data,
        validation_data=validation_data,
    )

    return client.to_client()
