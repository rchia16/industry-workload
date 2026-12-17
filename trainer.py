from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, ParameterGrid
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

DS003838_MODELS = ("logistic_regression", "lda", "svm", "xgboost", "naive_bayes", "knn")


def subject_folds(subjects, n_splits: int, seed: int):
    """Split participant IDs, not rows; reused across modalities and targets."""
    subjects = np.array(sorted(set(subjects)))
    if len(subjects) < n_splits or n_splits < 2:
        raise ValueError(f"Need at least {n_splits} eligible participants; found {len(subjects)}")
    return [(subjects[train].tolist(), subjects[test].tolist())
            for train, test in KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(subjects)]


def balance_subject_classes(data: pd.DataFrame, seed: int, n_classes: int = 3) -> pd.DataFrame:
    """Equal class counts per participant, preserving an independent sampling seed."""
    random = np.random.default_rng(seed)
    selected = []
    for _, subject in data.groupby("subject", sort=True):
        counts = subject.groupby("label").size()
        if set(counts.index) != set(range(n_classes)):
            raise ValueError("Training participant lacks a class")
        for _, group in subject.groupby("label", sort=True):
            selected.extend(random.choice(group.index, size=int(counts.min()), replace=False))
    return data.loc[selected].reset_index(drop=True)


def fit_handcrafted_preprocessing(data: pd.DataFrame, columns: tuple[str, ...]):
    """Rank subject-centered class means; fit every statistic on training rows only."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    values = imputer.fit_transform(data[list(columns)].replace([np.inf, -np.inf], np.nan))
    scaler = StandardScaler().fit(values)
    means = pd.DataFrame(values, columns=columns).assign(
        subject=data.subject.to_numpy(), label=data.label.to_numpy(),
    ).groupby(["subject", "label"]).mean()
    centered = means - means.groupby(level="subject").transform("mean")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        scores, _ = f_classif(centered.to_numpy(), means.index.get_level_values("label"))
    scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.finfo(float).max, neginf=-np.inf)
    ranking = np.argsort(-scores, kind="stable")
    return {"imputer": imputer, "scaler": scaler, "columns": columns,
            "ranking": ranking, "scores": scores}


def transform_handcrafted(data: pd.DataFrame, preprocessing: dict, k: int) -> np.ndarray:
    values = preprocessing["imputer"].transform(
        data[list(preprocessing["columns"])].replace([np.inf, -np.inf], np.nan))
    return preprocessing["scaler"].transform(values)[:, preprocessing["ranking"][:k]]


def ds003838_classifier(name: str, parameters: dict, seed: int, n_jobs: int, n_classes: int = 3):
    """Construct the six requested conventional classifiers explicitly."""
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=seed, **parameters)
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", priors=np.full(n_classes, 1 / n_classes), **parameters)
    if name == "svm":
        return SVC(random_state=seed, **parameters)
    if name == "xgboost":
        from xgboost import XGBClassifier
        objective = ({"objective": "binary:logistic"} if n_classes == 2 else
                     {"objective": "multi:softprob", "num_class": n_classes})
        return XGBClassifier(**objective, tree_method="hist",
                             subsample=0.8, colsample_bytree=0.8, reg_lambda=1,
                             random_state=seed, n_jobs=n_jobs, **parameters)
    if name == "naive_bayes":
        return GaussianNB(priors=np.full(n_classes, 1 / n_classes), **parameters)
    if name == "knn":
        return KNeighborsClassifier(metric="euclidean", n_jobs=n_jobs, **parameters)
    raise ValueError(f"Unknown ds003838 classifier: {name}")


def ds003838_grid(name: str, quick: bool = False):
    grids = {
        "logistic_regression": {"C": [0.01, 0.1, 1, 10]},
        "lda": {"shrinkage": ["auto", 0.1, 0.5, 0.9]},
        "svm": [{"kernel": ["linear"], "C": [0.1, 1, 10]},
                {"kernel": ["rbf"], "C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]}],
        "xgboost": {"n_estimators": [100, 300], "max_depth": [2, 3], "learning_rate": [0.03, 0.1]},
        "naive_bayes": {"var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5]},
        "knn": {"n_neighbors": [3, 5, 11, 21], "weights": ["uniform", "distance"]},
    }
    parameters = list(ParameterGrid(grids[name]))
    return parameters[:1] if quick else parameters


def fit_ds003838_classifier(train: pd.DataFrame, columns: tuple[str, ...], name: str,
                            inner_folds: int, seed: int, n_jobs: int, quick: bool = False,
                            n_classes: int = 3, probabilities: bool = False) -> dict:
    """Nested tuning by mean validation-participant balanced accuracy."""
    if probabilities and n_classes != 2:
        raise ValueError("Probability calibration currently supports binary tasks only")
    folds = subject_folds(train.subject, inner_folds, seed)
    sizes = [len(columns)] if quick else sorted(set((min(3, len(columns)), min(5, len(columns)), len(columns))))
    prepared = []
    for number, (training_subjects, validation_subjects) in enumerate(folds):
        training = balance_subject_classes(train[train.subject.isin(training_subjects)], seed + number, n_classes)
        validation = train[train.subject.isin(validation_subjects)]
        preprocessing = fit_handcrafted_preprocessing(training, columns)
        prepared.append((training, validation, preprocessing))
    results = []
    for k in sizes:
        matrices = [(transform_handcrafted(t, p, k), transform_handcrafted(v, p, k)) for t, v, p in prepared]
        for parameters in ds003838_grid(name, quick):
            # KNN candidates must be feasible for every inner-training fold.
            if name == "knn" and any(len(t) < parameters["n_neighbors"] for t, _, _ in prepared):
                continue
            scores = []
            for (training, validation, _), (x_train, x_validation) in zip(prepared, matrices):
                classifier = ds003838_classifier(name, parameters, seed, n_jobs, n_classes)
                classifier.fit(x_train, training.label.to_numpy())
                predictions = classifier.predict(x_validation)
                for subject in sorted(validation.subject.unique()):
                    mask = validation.subject.to_numpy() == subject
                    scores.append(balanced_accuracy_score(validation.label.to_numpy()[mask], predictions[mask]))
            results.append({"k": k, "parameters": parameters, "balanced_accuracy": float(np.mean(scores))})
    if not results:
        raise ValueError(f"No feasible tuning settings for {name}")
    # Iteration order resolves ties in favor of fewer features and the first grid setting.
    best = max(results, key=lambda result: result["balanced_accuracy"])
    calibrator = None
    if probabilities and name == "svm":
        # Subject-held-out margins, including fold-local feature preprocessing.
        # SVC(probability=True) would split overlapping windows rather than subjects.
        margins, labels = [], []
        for number, (training, validation, preprocessing) in enumerate(prepared):
            calibration = balance_subject_classes(validation, seed + number, n_classes)
            svm = ds003838_classifier(name, best["parameters"], seed, n_jobs, n_classes)
            svm.fit(transform_handcrafted(training, preprocessing, best["k"]), training.label.to_numpy())
            margins.append(svm.decision_function(transform_handcrafted(calibration, preprocessing, best["k"])))
            labels.append(calibration.label.to_numpy())
        calibrator = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
        calibrator.fit(np.concatenate(margins).reshape(-1, 1), np.concatenate(labels))
    training = balance_subject_classes(train, seed, n_classes)
    preprocessing = fit_handcrafted_preprocessing(training, columns)
    classifier = ds003838_classifier(name, best["parameters"], seed, n_jobs, n_classes)
    classifier.fit(transform_handcrafted(training, preprocessing, best["k"]), training.label.to_numpy())
    fitted = {"classifier": classifier, "preprocessing": preprocessing, "k": best["k"],
            "parameters": best["parameters"], "inner_balanced_accuracy": best["balanced_accuracy"],
            "selected_features": [columns[i] for i in preprocessing["ranking"][:best["k"]]],
            "tuning_results": results, "inner_subject_folds": folds}
    if probabilities:
        fitted["calibrator"] = calibrator
    return fitted


def fit_classifier(data, columns, config):
    """Tune on explicit group folds, then refit on outer training data only."""
    if config.get("model") == "eegnet":
        return train_eegnet(data, config)
    from datasets.splits import make_folds
    protocol = config.get("protocol", "subject")
    inner_protocol = config.get("inner_protocol", protocol)
    folds = make_folds(data, inner_protocol, config.get("seed", 42),
                       config.get("inner_folds", 3) if inner_protocol == "subject" else None)
    seed = config.get("seed", 42)
    family = config.get("model", "logistic_regression")
    candidates, prepared = [], []
    for _, train, valid in folds:
        training = balance_subject_classes(data.iloc[train], seed, 2)
        validation = data.iloc[valid]
        preprocessing = training_features(training, columns)
        prepared.append((training, validation, preprocessing))
    sizes = [len(columns)] if config.get("quick", False) else sorted(set((min(5, len(columns)), len(columns))))
    for k in sizes:
        for parameters in ds003838_grid(family, config.get("quick", False)):
            scores = []
            for training, validation, preprocessing in prepared:
                if family == "knn" and parameters["n_neighbors"] > len(training):
                    continue
                model = ds003838_classifier(family, parameters, seed, config.get("n_jobs", 1), 2)
                model.fit(transform_handcrafted(training, preprocessing, k), training.label)
                predicted = model.predict(transform_handcrafted(validation, preprocessing, k))
                for subject in validation.subject.unique():
                    mask = validation.subject.to_numpy() == subject
                    scores.append(balanced_accuracy_score(validation.label.to_numpy()[mask], predicted[mask]))
            if scores:
                candidates.append({"k": k, "parameters": parameters, "score": float(np.mean(scores))})
    if not candidates:
        raise ValueError("No feasible inner-fold candidates")
    best = max(candidates, key=lambda candidate: candidate["score"])
    calibrator = None
    if family == "svm":
        margins, labels = [], []
        for training, validation, preprocessing in prepared:
            model = ds003838_classifier(family, best["parameters"], seed, config.get("n_jobs", 1), 2)
            model.fit(transform_handcrafted(training, preprocessing, best["k"]), training.label)
            margins.extend(model.decision_function(transform_handcrafted(validation, preprocessing, best["k"])))
            labels.extend(validation.label)
        calibrator = LogisticRegression(max_iter=2000, random_state=seed).fit(
            np.asarray(margins).reshape(-1, 1), labels)
    training = balance_subject_classes(data, seed, 2)
    preprocessing = training_features(training, columns)
    selected = [preprocessing["columns"][i] for i in preprocessing["ranking"][:best["k"]]]
    model = ds003838_classifier(family, best["parameters"], seed, config.get("n_jobs", 1), 2)
    model.fit(transform_handcrafted(training, preprocessing, len(selected)), training.label)
    return {"classifier": model, "preprocessing": preprocessing, "k": len(selected),
            "selected_features": selected,
            "calibrator": calibrator, "selection": best, "candidates": candidates,
            "inner_folds": [{"name": name, "train_samples": data.iloc[a].sample_id.tolist(),
                             "validation_samples": data.iloc[b].sample_id.tolist()}
                            for name, a, b in folds]}


def train_eegnet(data, config):
    """Visible Adam loop with a group-held-out checkpoint selection set."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    from datasets.dataset import EEGWindowDataset
    from datasets.splits import make_folds
    from models.eegnet import EEGNet
    from utils import choose_device, set_seed
    if not {"eeg_signal", "eeg_channels", "eeg_sfreq"} <= set(data):
        raise ValueError("EEGNet requires preparation with --save-eeg")
    if data.eeg_channels.nunique() != 1 or data.eeg_sfreq.nunique() != 1:
        raise ValueError("EEGNet requires identical channel order and sampling rate; prepare explicit --channels")
    seed = config.get("seed", 42)
    set_seed(seed)
    device = choose_device(config.get("device", "auto"))
    protocol = config.get("inner_protocol", config.get("protocol", "subject"))
    name, train, valid = make_folds(data, protocol, seed,
                                  config.get("inner_folds", 3) if protocol == "subject" else None)[0]
    gradient, validation = data.iloc[train], data.iloc[valid]
    first = np.load(gradient.eeg_signal.iloc[0])
    shape = first.shape
    total = np.zeros(shape[0])
    squares, count = total.copy(), 0
    for path in gradient.eeg_signal:
        values = np.load(path).astype(float)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError("EEG arrays must share channel/time shape and be finite")
        total += values.sum(axis=1)
        squares += (values**2).sum(axis=1)
        count += shape[1]
    mean = total/count
    scale = np.sqrt(np.maximum(squares/count-mean**2, 1e-20))
    model = EEGNet(2, n_channels=shape[0], n_samples=shape[1]).to(device)
    counts = np.bincount(gradient.label.to_numpy(int), minlength=2)
    if np.any(counts == 0):
        raise ValueError("EEGNet training lacks a class")
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(
        counts.sum()/(2*counts), dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.get("learning_rate", 1e-3))
    train_loader = DataLoader(EEGWindowDataset(gradient, mean, scale),
                              batch_size=config.get("batch_size", 32), shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    validation_loader = DataLoader(EEGWindowDataset(validation, mean, scale),
                                   batch_size=config.get("batch_size", 32))
    best, best_state, stale, history = -np.inf, None, 0, []
    for epoch in range(config.get("epochs", 50)):
        model.train()
        total_loss = 0.
        for x, labels in train_loader:
            x, labels = x.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), labels)
            loss.backward()
            optimizer.step()
            model.constrain_weights()
            total_loss += loss.item()*len(labels)
        model.eval()
        truth, predicted = [], []
        with torch.no_grad():
            for x, labels in validation_loader:
                truth.extend(labels.numpy())
                predicted.extend(model(x.to(device)).argmax(dim=1).cpu().numpy())
        score = balanced_accuracy_score(truth, predicted)
        history.append({"epoch": epoch+1, "loss": total_loss/len(gradient),
                        "validation_balanced_accuracy": float(score)})
        if score > best + 1e-6:
            best, stale = score, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.get("patience", 7):
                break
    if best_state is None:
        raise ValueError("No EEGNet checkpoint selected; epochs must be positive")
    return {"state_dict": best_state, "mean": mean, "scale": scale, "shape": shape,
            "channels": data.eeg_channels.iloc[0], "sfreq": float(data.eeg_sfreq.iloc[0]),
            "history": history, "gradient_participants": sorted(gradient.subject.unique()),
            "validation_participants": sorted(validation.subject.unique()),
            "inner_folds": [{"name": name, "train_samples": gradient.sample_id.tolist(),
                             "validation_samples": validation.sample_id.tolist()}]}


def train_cog_specialists(training, seed=42):
    """Preserve the original fixed balanced-LR N-back/MATB soft-vote baseline."""
    contrasts = {"nback": ("n-back", "0-back", "2-back"),
                 "matb": ("matb", "easy", "difficult")}
    columns = [f"feature_{i}" for i in range(70)]
    members = {}
    for name, (task, low, high) in contrasts.items():
        selected = training[training.task.eq(task) & training.condition.isin((low, high))]
        labels = selected.condition.eq(high).astype(int)
        if set(labels) != {0, 1}:
            raise ValueError(f"Missing COG training endpoints for {name}")
        model = make_classical_models(seed, 1, 2)["logistic_regression"]
        model.fit(selected[columns].to_numpy(), labels)
        members[name] = model
    return members


def majority_vote(predictions: np.ndarray, priority: list[int], n_classes: int) -> np.ndarray:
    """Return the majority class, using validation ranking to break ties."""
    predictions = np.asarray(predictions)
    if predictions.ndim != 2 or sorted(priority) != list(range(predictions.shape[1])):
        raise ValueError("Voting requires [windows, models] predictions and a model permutation")
    if not np.isin(predictions, np.arange(n_classes)).all():
        raise ValueError("Voting predictions contain an invalid class")
    counts = np.stack([(predictions == label).sum(axis=1) for label in range(n_classes)], axis=1)
    tied = counts == counts.max(axis=1, keepdims=True)
    result = np.full(len(predictions), -1, dtype=int)
    for member in priority:
        labels = predictions[:, member].astype(int)
        use = (result < 0) & tied[np.arange(len(result)), labels]
        result[use] = labels[use]
    return result


def make_classical_models(
    seed: int,
    n_jobs: int,
    n_classes: int,
) -> dict[str, object]:
    """Return fixed, conventional classifiers without test-driven tuning."""
    return {
        "lda": make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(
                solver="lsqr",
                shrinkage="auto",
                priors=np.full(n_classes, 1.0 / n_classes),
            ),
        ),
        "linear_svm": make_pipeline(
            StandardScaler(),
            LinearSVC(C=1.0, class_weight="balanced", random_state=seed),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=n_jobs,
        ),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=2000,
                random_state=seed,
            ),
        ),
    }


MODEL_NAMES = ("logistic", "svm", "rf", "knn", "lda", "ridge", "mlp", "tree", "rbf-svm")


def experiment_model(name, seed, jobs):
    from sklearn.linear_model import RidgeClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.tree import DecisionTreeClassifier

    existing = make_classical_models(seed, jobs, 2)
    return {
        "logistic": existing["logistic_regression"],
        "svm": existing["linear_svm"],
        "rf": existing["random_forest"],
        "lda": existing["lda"],
        "ridge": make_pipeline(StandardScaler(), RidgeClassifier(class_weight="balanced")),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_jobs=jobs)),
        "tree": DecisionTreeClassifier(class_weight="balanced", random_state=seed),
        "mlp": make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, tol=1e-3, random_state=seed)
        ),
        "rbf-svm": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", class_weight="balanced", cache_size=256, random_state=seed)
        ),
    }[name]


def training_features(train, columns):
    valid = [c for c in columns if train[c].notna().any()]
    if not valid:
        raise ValueError("No usable training features")
    return fit_handcrafted_preprocessing(train, tuple(valid))


def feature_subsets(ranked, families, args):
    """Generate the full control first, then matched comparisons."""
    yield "all", ranked
    if args.command != "explore":
        return
    if "top-k" in args.analysis:
        for k in sorted(set(args.top_k)):
            if k < len(ranked):
                yield f"top-{k}", ranked[:k]
    if "univariate" in args.analysis:
        for column in ranked:
            yield "only-" + column, [column]
    if "ablation" in args.analysis:
        for group in sorted({families[c] for c in ranked}):
            subset = [c for c in ranked if families[c] != group]
            if subset:
                yield "without-" + group, subset


def tune_model(name, folds, columns, k, args):
    """Inner participant folds refit the imputer and ranking for each training set."""
    options = {
        "logistic": ("logisticregression__C", [0.1, 1.0, 10.0]),
        "svm": ("linearsvc__C", [0.1, 1.0, 10.0]),
        "rbf-svm": ("svc__C", [0.1, 1.0, 10.0]),
        "ridge": ("ridgeclassifier__alpha", [0.1, 1.0, 10.0]),
        "mlp": ("mlpclassifier__alpha", [0.0001, 0.01]),
        "rf": ("max_depth", [8, None]),
        "tree": ("max_depth", [4, 8, None]),
        "knn": ("kneighborsclassifier__n_neighbors", [3, 5, 11]),
        "lda": ("lineardiscriminantanalysis__shrinkage", ["auto", 0.1, 0.5]),
    }
    param, choices = options[name]
    scores = {v: [] for v in choices}
    n_people = sum(validation.subject.nunique() for _, validation in folds)
    for training, validation in folds:
        prep = training_features(training, columns)
        selected = [prep["columns"][i] for i in prep["ranking"][:k]]
        for value in choices:
            model = experiment_model(name, args.seed, args.jobs).set_params(**{param: value})
            if name == "knn" and value > len(training):
                continue
            fitted = make_pipeline(SimpleImputer(strategy="median"), model)
            fitted.fit(training[selected], training.label)
            for _, group in validation.groupby("subject"):
                scores[value].append(balanced_accuracy_score(group.label, fitted.predict(group[selected])))
    valid = [v for v in choices if len(scores[v]) == n_people]
    if not valid:
        raise ValueError("Insufficient samples for grouped tuning")
    return {param: max(valid, key=lambda v: np.mean(scores[v]))}


def fit_experiment(train, columns, name, args, folds, tuning_columns):
    model = experiment_model(name, args.seed, args.jobs)
    params = {}
    if args.tune:
        params = tune_model(name, folds, tuning_columns, len(columns), args)
        model.set_params(**params)
    fitted = make_pipeline(SimpleImputer(strategy="median"), model)
    fitted.fit(train[columns], train.label)
    return fitted, params
