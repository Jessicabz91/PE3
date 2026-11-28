
# selector_lasso_pe.py

import numpy as np
import sklearn

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted


class SelectorLassoPE(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        Cs=(0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
        n_splits=3,
        seed=42
    ):
        self.Cs = Cs
        self.n_splits = n_splits
        self.seed = seed

    def fit(self, X, y):

        a = np.asarray(X, dtype=float)

        cv = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.seed
        )

        version = tuple(
            int(p)
            for p in sklearn.__version__.split('.')[:2]
        )

        if version >= (1, 8):
            parametros_l1 = {
                'l1_ratios': (1,),
                'use_legacy_attributes': True
            }
        else:
            parametros_l1 = {
                'penalty': 'l1'
            }

        self.estimador_ = LogisticRegressionCV(
            Cs=list(self.Cs),
            cv=cv,
            solver='liblinear',
            scoring='roc_auc',
            max_iter=4000,
            class_weight='balanced',
            random_state=self.seed,
            n_jobs=1,
            refit=True,
            **parametros_l1
        ).fit(a, y)

        self.coeficientes_ = (
            self.estimador_.coef_.ravel().copy()
        )

        self.mascara_ = (
            np.abs(self.coeficientes_) > 1e-7
        )

        self.sin_seleccion_ = not self.mascara_.any()

        if self.sin_seleccion_:
            self.mascara_ = np.ones(
                a.shape[1],
                dtype=bool
            )

        self.n_features_in_ = a.shape[1]
        self.C_elegido_ = float(
            self.estimador_.C_[0]
        )

        return self

    def transform(self, X):

        check_is_fitted(self, 'mascara_')

        a = np.asarray(X, dtype=float)

        if a.shape[1] != self.n_features_in_:
            raise ValueError(
                'El número de columnas no coincide.'
            )

        return a[:, self.mascara_]

    def get_support(self):

        check_is_fitted(self, 'mascara_')

        return self.mascara_.copy()
