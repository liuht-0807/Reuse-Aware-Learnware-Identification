import os
import warnings

import joblib
import lightgbm as lgb
import numpy as np
from loguru import logger
from sklearn.metrics import accuracy_score, mean_squared_error


def train_lgb_model(
    X_train,
    y_train,
    X_val,
    y_val,
    task_type,
    save_path=None,
    regenerate=False,
    n_estimators=1000,
    num_threads=4,
):
    """
    Train a LightGBM model with hyperparameter search.

    If a model exists at save_path, it is loaded and returned. Otherwise, trains a new model.

    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        task_type: "classification" or "regression"
        save_path: Path to save/load model
        regenerate: Whether to regenerate even if model exists
        n_estimators: Number of boosting iterations
        num_threads: Threads per LightGBM fit (default 4)
    """
    # Warnings filters from the parent process do not propagate to joblib workers.
    warnings.simplefilter("ignore", FutureWarning)

    # Load model if exists
    if save_path is not None and os.path.exists(save_path) and not regenerate:
        return joblib.load(save_path)

    lgb_params_list = [
        [0.015, 224, 66],
        [0.005, 300, 50],
        [0.01, 128, 80],
        [0.15, 224, 80],
        [0.01, 300, 66],
    ]

    # Base LightGBM parameters
    lgb_params = {
        "boosting_type": "gbdt",
        "learning_rate": None,
        "num_leaves": None,
        "max_depth": None,
        "n_estimators": n_estimators,
        # Note: boost_from_average was removed in LightGBM 4.0+
        "verbose": -1,
        "n_jobs": num_threads,
        "num_threads": num_threads,
    }

    if task_type == "classification":
        classes = np.unique(y_train)
        if len(classes) == 2:
            lgb_params["objective"] = "binary"
            lgb_params["metric"] = "binary_logloss"
        else:
            lgb_params["objective"] = "multiclass"
            lgb_params["metric"] = "multi_logloss"
        model_class = lgb.LGBMClassifier
        evaluate = accuracy_score
    elif task_type == "regression":
        lgb_params["objective"] = "regression"
        lgb_params["metric"] = "rmse"
        model_class = lgb.LGBMRegressor

        def evaluate(true, pred):
            return np.sqrt(mean_squared_error(true, pred))

    else:
        raise ValueError("task_type must be 'classification' or 'regression'.")

    # Hyperparameter search
    best_param, best_score = None, None
    for param in lgb_params_list:
        lgb_params["learning_rate"] = param[0]
        lgb_params["num_leaves"] = param[1]
        lgb_params["max_depth"] = param[2]

        model = model_class(**lgb_params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        score = evaluate(y_val, y_pred)

        if (
            best_score is None
            or (task_type == "classification" and score > best_score)
            or (task_type == "regression" and score < best_score)
        ):
            best_param, best_score = param, score
            logger.info(
                f"  [HP {lgb_params_list.index(param)+1}/{len(lgb_params_list)}] "
                f"lr={param[0]}, leaves={param[1]}, depth={param[2]} -> score={score:.4f}"
            )
        else:
            logger.debug(
                f"  [HP {lgb_params_list.index(param)+1}/{len(lgb_params_list)}] "
                f"lr={param[0]}, leaves={param[1]}, depth={param[2]} -> score={score:.4f}"
            )

    # Retrain on full data (train + val) with best params
    lgb_params["learning_rate"] = best_param[0]
    lgb_params["num_leaves"] = best_param[1]
    lgb_params["max_depth"] = best_param[2]
    model = model_class(**lgb_params)
    X_all = np.concatenate((X_train, X_val), axis=0)
    y_all = np.concatenate((y_train, y_val), axis=0)

    model.fit(X_all, y_all)
    logger.info(
        f"  Best: lr={best_param[0]}, leaves={best_param[1]}, depth={best_param[2]}, "
        f"score={best_score:.4f}, retrained on {X_all.shape[0]} samples"
    )

    # Save model if a path is provided
    if save_path is not None:
        joblib.dump(model, save_path)

    return model
