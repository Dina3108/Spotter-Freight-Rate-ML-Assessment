import numpy as np


def _as_float_array(x):
    if hasattr(x, "to_numpy"):
        return x.to_numpy(dtype=np.float64)
    return np.asarray(x, dtype=np.float64)


class RobustRidgeRegressor:
    def __init__(self, alpha=10.0, huber_delta=0.18, n_iters=12):
        self.alpha = alpha
        self.huber_delta = huber_delta
        self.n_iters = n_iters
        self.mean_ = None
        self.scale_ = None
        self.weights_ = None
        self.bias_ = 0.0

    def _standardize_fit(self, x):
        self.mean_ = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-8] = 1.0
        self.scale_ = scale
        return (x - self.mean_) / self.scale_

    def _standardize_transform(self, x):
        return (x - self.mean_) / self.scale_

    def fit(self, x, y, sample_weight=None):
        x_arr = _as_float_array(x)
        y_arr = _as_float_array(y)
        xs = self._standardize_fit(x_arr)
        n, p = xs.shape
        x_aug = np.column_stack([np.ones(n), xs])
        reg = np.eye(p + 1) * self.alpha
        reg[0, 0] = 0.0

        base_w = np.ones(n) if sample_weight is None else _as_float_array(sample_weight)
        w = base_w.copy()
        beta = np.zeros(p + 1)

        for _ in range(self.n_iters):
            xw = x_aug * w[:, None]
            lhs = xw.T @ x_aug + reg
            rhs = xw.T @ y_arr
            beta = np.linalg.solve(lhs, rhs)
            res = y_arr - (x_aug @ beta)
            abs_res = np.abs(res)
            huber_w = np.where(abs_res <= self.huber_delta, 1.0, self.huber_delta / np.maximum(abs_res, 1e-9))
            w = base_w * huber_w

        self.bias_ = float(beta[0])
        self.weights_ = beta[1:]
        return self

    def predict(self, x):
        x_arr = _as_float_array(x)
        xs = self._standardize_transform(x_arr)
        return self.bias_ + xs @ self.weights_


class _HistNode:
    __slots__ = ("feature", "threshold_bin", "value", "left", "right")

    def __init__(self, feature=-1, threshold_bin=0, value=0.0, left=None, right=None):
        self.feature = feature
        self.threshold_bin = threshold_bin
        self.value = value
        self.left = left
        self.right = right


class NumpyHistGBDT:
    def __init__(
        self,
        n_estimators=120,
        learning_rate=0.06,
        max_depth=4,
        min_samples_leaf=40,
        l2_reg=20.0,
        max_bins=64,
        huber_delta=0.20,
        col_subsample=0.8,
        row_subsample=0.85,
        seed=42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.max_bins = max_bins
        self.huber_delta = huber_delta
        self.col_subsample = col_subsample
        self.row_subsample = row_subsample
        self.seed = seed
        self.bin_edges_ = []
        self.trees_ = []
        self.init_pred_ = 0.0
        self.feature_importances_ = None

    def _fit_bins(self, x):
        self.bin_edges_ = []
        q = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
        for j in range(x.shape[1]):
            col = x[:, j]
            uniq = np.unique(col)
            if len(uniq) <= self.max_bins:
                if len(uniq) <= 1:
                    edges = np.array([], dtype=np.float64)
                else:
                    edges = 0.5 * (uniq[:-1] + uniq[1:])
            else:
                edges = np.unique(np.quantile(col, q))
            self.bin_edges_.append(edges)

    def _quantize(self, x):
        n, p = x.shape
        xb = np.empty((n, p), dtype=np.uint8)
        for j in range(p):
            edges = self.bin_edges_[j]
            if len(edges) == 0:
                xb[:, j] = 0
            else:
                xb[:, j] = np.searchsorted(edges, x[:, j], side="right").astype(np.uint8)
        return xb

    def _build_tree(self, xb, grad, idx, feat_subset, depth):
        g_sum = float(grad[idx].sum())
        n_node = len(idx)
        leaf_val = -g_sum / (n_node + self.l2_reg)

        if depth >= self.max_depth or n_node < 2 * self.min_samples_leaf:
            return _HistNode(value=leaf_val)

        parent_score = (g_sum * g_sum) / (n_node + self.l2_reg)
        best_gain = 1e-9
        best_feat = -1
        best_bin = 0

        g_sub = grad[idx]
        xb_sub = xb[idx]

        for j in feat_subset:
            n_bins = len(self.bin_edges_[j]) + 1
            if n_bins <= 1:
                continue
            col_bins = xb_sub[:, j]
            cnt_hist = np.bincount(col_bins, minlength=n_bins).astype(np.float64)
            g_hist = np.bincount(col_bins, weights=g_sub, minlength=n_bins)

            cnt_left = np.cumsum(cnt_hist)[:-1]
            g_left = np.cumsum(g_hist)[:-1]
            cnt_right = n_node - cnt_left
            g_right = g_sum - g_left

            valid = (cnt_left >= self.min_samples_leaf) & (cnt_right >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            scores = np.full(n_bins - 1, -np.inf)
            scores[valid] = (
                (g_left[valid] ** 2) / (cnt_left[valid] + self.l2_reg)
                + (g_right[valid] ** 2) / (cnt_right[valid] + self.l2_reg)
                - parent_score
            )
            b_idx = int(np.argmax(scores))
            if scores[b_idx] > best_gain:
                best_gain = float(scores[b_idx])
                best_feat = int(j)
                best_bin = b_idx

        if best_feat == -1:
            return _HistNode(value=leaf_val)

        if self.feature_importances_ is not None:
            self.feature_importances_[best_feat] += best_gain

        go_left = xb_sub[:, best_feat] <= best_bin
        left_idx = idx[go_left]
        right_idx = idx[~go_left]

        left = self._build_tree(xb, grad, left_idx, feat_subset, depth + 1)
        right = self._build_tree(xb, grad, right_idx, feat_subset, depth + 1)
        return _HistNode(feature=best_feat, threshold_bin=best_bin, value=leaf_val, left=left, right=right)

    def _predict_tree(self, node, xb, idx, out):
        if node.feature == -1:
            out[idx] = node.value
            return
        go_left = xb[idx, node.feature] <= node.threshold_bin
        if np.any(go_left):
            self._predict_tree(node.left, xb, idx[go_left], out)
        if np.any(~go_left):
            self._predict_tree(node.right, xb, idx[~go_left], out)

    def _eval_tree(self, node, xb):
        out = np.empty(xb.shape[0], dtype=np.float64)
        self._predict_tree(node, xb, np.arange(xb.shape[0]), out)
        return out

    def fit(self, x, y, eval_set=None, patience=15):
        x_arr = _as_float_array(x)
        y_arr = _as_float_array(y)
        self._fit_bins(x_arr)
        xb = self._quantize(x_arr)

        if eval_set is not None:
            xv, yv = _as_float_array(eval_set[0]), _as_float_array(eval_set[1])
            xb_val = self._quantize(xv)
            pred_val = np.full(len(yv), float(np.median(y_arr)), dtype=np.float64)
            best_val_loss = np.inf
            best_iter = 0
            stale = 0
        else:
            xb_val = None
            yv = None
            pred_val = None

        self.init_pred_ = float(np.median(y_arr))
        pred = np.full(len(y_arr), self.init_pred_, dtype=np.float64)
        self.trees_ = []

        rng = np.random.default_rng(self.seed)
        n, p = xb.shape
        self.feature_importances_ = np.zeros(p, dtype=np.float64)
        n_rows = max(1, int(self.row_subsample * n))
        n_cols = max(1, int(self.col_subsample * p))

        for step in range(self.n_estimators):
            res = pred - y_arr
            if self.huber_delta is not None:
                grad = np.clip(res, -self.huber_delta, self.huber_delta)
            else:
                grad = res

            row_idx = rng.choice(n, size=n_rows, replace=False) if self.row_subsample < 1.0 else np.arange(n)
            feat_idx = rng.choice(p, size=n_cols, replace=False) if self.col_subsample < 1.0 else np.arange(p)

            tree = self._build_tree(xb, grad, row_idx, feat_idx, 0)
            self.trees_.append(tree)
            pred += self.learning_rate * self._eval_tree(tree, xb)

            if xb_val is not None:
                pred_val += self.learning_rate * self._eval_tree(tree, xb_val)
                val_res = np.abs(yv - pred_val)
                val_loss = float(np.mean(np.where(val_res <= 0.25, 0.5 * val_res ** 2, 0.25 * (val_res - 0.125))))
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_iter = step + 1
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        self.trees_ = self.trees_[:best_iter]
                        break

        total_imp = float(self.feature_importances_.sum())
        if total_imp > 0:
            self.feature_importances_ /= total_imp
        return self

    def predict(self, x):
        x_arr = _as_float_array(x)
        xb = self._quantize(x_arr)
        out = np.full(xb.shape[0], self.init_pred_, dtype=np.float64)
        for tree in self.trees_:
            out += self.learning_rate * self._eval_tree(tree, xb)
        return out


class HybridRateModel:
    def __init__(self, ridge_alpha=15.0, gbdt_params=None, outlier_bounds=(0.70, 1.40)):
        self.ridge_alpha = ridge_alpha
        self.gbdt_params = gbdt_params or {}
        self.outlier_bounds = outlier_bounds
        self.ridge_ = None
        self.gbdt_ = None

    def fit(self, x_ridge, x_tree, y_rpm, eval_set=None):
        xr = _as_float_array(x_ridge)
        xt = _as_float_array(x_tree)
        y = _as_float_array(y_rpm)

        pilot = RobustRidgeRegressor(alpha=self.ridge_alpha, huber_delta=0.18, n_iters=12)
        pilot.fit(xr, y)
        ratio = y / np.maximum(pilot.predict(xr), 0.1)
        low, high = self.outlier_bounds
        inlier = (ratio >= low) & (ratio <= high)

        self.ridge_ = RobustRidgeRegressor(alpha=self.ridge_alpha, huber_delta=0.18, n_iters=15)
        self.ridge_.fit(xr[inlier], y[inlier])

        res = y[inlier] - self.ridge_.predict(xr[inlier])
        tree_eval = None
        if eval_set is not None:
            xrv, xtv, yv = eval_set
            res_val = _as_float_array(yv) - self.ridge_.predict(xrv)
            tree_eval = (xtv, res_val)

        self.gbdt_ = NumpyHistGBDT(**self.gbdt_params)
        self.gbdt_.fit(xt[inlier], res, eval_set=tree_eval)
        return self

    def predict(self, x_ridge, x_tree):
        base = self.ridge_.predict(x_ridge)
        corr = self.gbdt_.predict(x_tree)
        return np.maximum(base + corr, 0.5)
