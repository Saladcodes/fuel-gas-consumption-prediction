from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, mean_squared_error
from src.models.lssvr import LSSVR


def tune_model(X_train, y_train):
    """
    Performing hyperparameter tuning using GridSearchCV.
    """

    mse_scorer = make_scorer(mean_squared_error, greater_is_better=False)

    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100, 1000],
        'gamma': [1, 0.1, 0.01, 0.001, 0.0001],
        'kernel': ['linear', 'rbf', 'poly', 'sigmoid']
    }

    grid = GridSearchCV(
        LSSVR(),
        param_grid,
        scoring=mse_scorer,
        refit=True,
        verbose=2,
        cv=5,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print("\nBest Parameters:", grid.best_params_)
    print("Best Score:", grid.best_score_)

    return grid.best_params_