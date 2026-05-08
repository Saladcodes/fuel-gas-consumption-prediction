import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from scipy.sparse.linalg import lsmr
from sklearn.metrics.pairwise import (
    rbf_kernel,
    polynomial_kernel,
    sigmoid_kernel
)


class LSSVR(BaseEstimator, RegressorMixin):
    """
    Least Squares Support Vector Regression.

    This class implements a Least Squares Support Vector Machine (LSSVM) for regression tasks.
    """

    def __init__(self, C=2.0, kernel='linear', gamma=None):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma

    def fit(self, X, y, support=None):
        """
        Fit the LSSVR model.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training vectors.

        y : array-like, shape (n_samples,)
            Target values.

        support : array-like, shape (n_samples,), optional (default=None)
            Mask of support vectors. If None, all data points are used.

        Returns
        -------
        self : object
            Returns self.
        """

        # Check and validate the input data
        X, y = check_X_y(X, y, multi_output=True, dtype='float')

        # Initialize support vectors if not provided
        if support is None:
            support = np.ones(X.shape[0], dtype=bool)
        else:
            support = check_array(support, ensure_2d=False, dtype='bool')

        self.support_ = support
        self.support_vectors_ = X[self.support_]
        support_targets = y[self.support_]

        # Compute the kernel matrix
        self.K_ = self._compute_kernel_matrix(X, self.support_vectors_)

        # Construct the system matrix with regularization term
        omega = self.K_.copy()
        np.fill_diagonal(omega, omega.diagonal() + self.support_ / self.C)

        # Construct the augmented system
        augmented_matrix = np.vstack([np.hstack([[0], np.ones(len(self.support_))]),
                                      np.hstack([np.ones(len(self.support_)).reshape(-1, 1), omega])])

        # Construct the augmented target vector
        augmented_target = np.hstack([0, support_targets])

        # Solve the linear system
        try:
            solution = lsmr(augmented_matrix.T, augmented_target)[0]
        except np.linalg.LinAlgError:
            solution = np.linalg.pinv(augmented_matrix).T @ augmented_target

        # Extract bias and dual coefficients
        self.bias_ = solution[0]
        self.alpha_ = solution[1:]
        self.alpha_ = self.alpha_[self.support_]

        return self

    def predict(self, X):
        """
        Predict using the LSSVR model.
        """
        check_is_fitted(self, ['support_vectors_', 'alpha_', 'bias_'])
        X = check_array(X)

        K = self._compute_kernel_matrix(X, self.support_vectors_)
        return np.dot(K, self.alpha_) + self.bias_

    def _compute_kernel_matrix(self, X, Y):
        """
        Compute the kernel matrix.
        """
        if self.kernel == 'linear':
            return np.dot(X, Y.T)
        elif self.kernel == 'rbf':
            return rbf_kernel(X, Y, gamma=self.gamma)
        elif self.kernel == 'poly':
            return polynomial_kernel(X, Y, degree=self.degree, gamma=self.gamma, coef0=self.coef0)
        elif self.kernel == 'sigmoid':
            return sigmoid_kernel(X, Y, gamma=self.gamma, coef0=self.coef0)
        elif callable(self.kernel):
            return self.kernel(X, Y)
        else:
            raise ValueError("Unknown kernel type: %s" % self.kernel)

    def norm_weights(self):
        """
        Calculate the norm of the weights of the LSSVR model.
        """
        check_is_fitted(self, ['support_vectors_', 'alpha_'])
        return np.linalg.norm(self.alpha_)
