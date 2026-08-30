"""Per-partition trainer for a single base classifier.

ST-GPA aggregates an ensemble of base GNNs, one per graph partition. This module
trains *one* such base classifier on *one* partition's edges and (pseudo-)labels,
with optional validation-based early stopping, and returns the per-node hard
predictions and confidence scores the ensemble needs for voting and certification.
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import ParameterGrid, train_test_split


class IndividualTrainer:
    """Trains and evaluates a single base classifier for one partition.

    The trainer owns the model *factory* (``model_class`` plus its keyword
    arguments) rather than a model instance, so the same configuration can be
    re-initialised deterministically between training rounds via
    :meth:`reset_model`. A fixed ``seed`` makes both initialisation and the
    train/validation split reproducible.
    """

    def __init__(self, n_features, n_hidden, n_classes, seed, model_class, **model_kwargs):
        self.seed = seed
        self.n_features = n_features
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.model_class = model_class
        self.model_kwargs = model_kwargs

        self.model = None

    def free_model(self):
        """Drop the current model instance to release its memory."""
        to_be_deleted = self.model
        self.model = None
        del to_be_deleted

    def reset_model(self, n_hidden=None):
        """(Re-)initialise the model with freshly seeded weights.

        ``n_hidden`` overrides the configured hidden width for this instance
        only; otherwise the trainer's ``n_hidden`` is used.
        """
        if self.model is not None:
            self.free_model()

        torch.manual_seed(self.seed)
        self.model = self.model_class(
            in_channels=self.n_features,
            hidden_channels=self.n_hidden if n_hidden is None else n_hidden,
            out_channels=self.n_classes,
            **self.model_kwargs,
        )

    def train(self, hp, features, edges, labels_template, train_idx, idx_val=None):
        """Train the current model on one partition and return its predictions.

        Parameters
        ----------
        hp : dict
            Hyperparameters: ``lr``, ``wd`` (weight decay), ``epochs``, ``loss``
            (a callable loss module), ``device``, plus the validation/early-stopping
            controls ``val_size``, ``no_val`` and ``patience``. When ``no_val`` is
            set (or ``val_size`` is ~0) the full ``train_idx`` is used for training
            and the last epoch's logits are kept.
        features : torch.Tensor
            Node feature matrix ``[n_nodes, n_features]``.
        edges : torch.Tensor
            Edge index ``[2, n_edges]`` of this partition.
        labels_template : torch.Tensor
            Per-node label vector for this partition (true + pseudo-labels).
        train_idx : sequence
            Node indices supervised in this partition.
        idx_val : sequence, optional
            Explicit validation nodes for early stopping. If given, ``train_idx``
            is used in full for training and these nodes for validation (the
            structure-poisoning ensemble passes the shared global validation set).
            If ``None`` (the default), a validation split is carved out of
            ``train_idx`` per ``val_size`` — unless ``no_val``/``val_size``~0.

        Returns
        -------
        tuple
            ``(predictions, scores, best_val_acc, best_val_loss,
            train_loss_history, val_loss_history, train_acc_history,
            val_acc_history)``. ``predictions`` is the per-node argmax and
            ``scores`` the corresponding softmax confidence, both over all nodes.
        """
        torch.manual_seed(self.seed)
        device = hp['device']

        best_val_acc = -1.0
        no_improvement_count = 0
        best_logits = None
        best_val_loss = float('inf')

        train_loss_history = []
        val_loss_history = []
        train_acc_history = []
        val_acc_history = []

        model = self.model.to(device)
        optimizer = optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])

        if idx_val is not None:
            idx_train = train_idx
            use_val = True
        elif hp['no_val'] or hp['val_size'] < 1e-5:
            idx_train = train_idx
            use_val = False
        else:
            idx_train, idx_val = train_test_split(
                train_idx,
                test_size=hp['val_size'],
                train_size=1. - hp['val_size'],
                random_state=self.seed,
            )
            use_val = True

        loss_func = hp['loss']

        labels = copy.deepcopy(labels_template).to(device)
        edges = edges.to(device)

        for epoch in range(hp['epochs']):
            model.train()
            optimizer.zero_grad()

            logits = model(features, edges)
            loss = loss_func(logits[idx_train], labels[idx_train])

            loss.backward()
            optimizer.step()

            train_loss_history.append(loss.cpu().detach().item())

            if use_val:
                model.eval()
                with torch.no_grad():
                    train_acc = self.get_accuracy(logits, labels, idx_train)
                    val_acc = self.get_accuracy(logits, labels, idx_val)
                    val_loss = loss_func(logits[idx_val], labels[idx_val])
                    val_loss_history.append(val_loss.cpu().detach().item())
                    val_acc_history.append(val_acc)
                    train_acc_history.append(train_acc)

                # Early stopping on validation accuracy.
                if val_acc > best_val_acc:
                    best_logits = logits
                    best_val_acc = val_acc
                    best_val_loss = val_loss
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1
                    if no_improvement_count >= hp['patience'] and hp['patience'] > 0:
                        break
            else:
                best_logits = logits

        with torch.no_grad():
            softmax_scores = F.softmax(best_logits, dim=1)
            predictions = softmax_scores.argmax(1)
            scores = softmax_scores[torch.arange(softmax_scores.size(0)), predictions]

        self.model.to('cpu')

        return (predictions, scores, best_val_acc, best_val_loss,
                train_loss_history, val_loss_history, train_acc_history, val_acc_history)

    def hyperparameter_search(self, hp_ranges, features, edges, labels_template, train_idx):
        """Grid-search over ``hp_ranges`` and keep the lowest-validation-loss fit.

        Parameters
        ----------
        hp_ranges : dict
            Maps each hyperparameter name to a list of candidate values; the
            Cartesian product is evaluated. Each candidate gets ``device``,
            ``no_val`` and ``patience`` defaults if absent.

        Returns
        -------
        tuple
            ``(best_hp, best_results)`` where ``best_results`` is the
            :meth:`train` return tuple for the selected hyperparameters.
        """
        best_hp = None
        best_val_loss = 1e20
        best_results = None

        for hp_candidate in ParameterGrid(hp_ranges):
            self.reset_model()

            hp_candidate.setdefault('device', 'cpu')
            hp_candidate.setdefault('no_val', False)
            hp_candidate.setdefault('patience', 10)

            results = self.train(hp_candidate, features, edges, labels_template, train_idx)
            val_loss = results[3]

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_hp = hp_candidate
                best_results = results

        return best_hp, best_results

    def get_accuracy(self, logits: torch.Tensor, labels: torch.Tensor, mask: np.ndarray) -> float:
        """Fraction of ``mask`` nodes whose argmax prediction matches ``labels``."""
        return (logits.argmax(1)[mask] == labels[mask]).float().mean().item()
