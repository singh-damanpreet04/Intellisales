"""
Ensemble Model Training Framework
Trains multiple models and selects the best performing one using production-grade practices:
- Chronological split to prevent time-series leakage
- Pipeline with OneHotEncoder for categorical features (tree-based models)
- TimeSeriesSplit cross-validation
- Combined model ranking (R2, RMSE, MAE, CV score, overfitting penalty)
- Model persistence via joblib
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import logging
import warnings
import time

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class EnsembleModelTrainer:
    """Trains and compares multiple ML models for sales prediction with production best practices"""

    # ---------------------------------------------------------------------------
    # Explicit target-aware leakage rules  (Phase 1 — Change 1)
    # Key   = normalized target column name (lower-case, no underscores/spaces).
    # Value = list of normalized column-name FRAGMENTS to exclude when this
    #         target is active, because those columns are DIRECT algebraic
    #         components of the target — not merely correlated with it.
    #
    # Design rule (approved): only direct multiplicative/arithmetic factors are
    # excluded.  Upstream business variables such as base_price and
    # discount_percent that happen to be in the derivation chain are deliberately
    # KEPT as legitimate business predictors.
    # ---------------------------------------------------------------------------
    _TARGET_LEAKAGE_RULES: Dict[str, List[str]] = {
        # revenue = final_price × units_sold
        # → final_price and units_sold are direct multiplicative factors: EXCLUDED.
        # → base_price and discount_percent are upstream business inputs: KEPT.
        'revenue': ['finalprice', 'unitssold'],

        # final_price = base_price × (1 − discount_percent / 100)
        # No direct factors excluded — base_price and discount_percent are
        # legitimate business levers, not computational artifacts of the target.
        'finalprice': [],

        # calculated_sales = price_col × qty_col
        # Source column exclusion is handled dynamically via LEAKAGE_COLUMNS,
        # which is populated from metadata['leakage_source_columns'] in app.py.
        'calculatedsales': [],
    }

    def __init__(self):
        # Full ensemble for comprehensive model comparison.
        # Primary (tree-based): XGBoost, CatBoost, Random Forest — best for
        # factor analysis, business prediction, and sales drivers.
        # Secondary: Linear models, SVR, KNN, GBM — for benchmarking.
        self._models_needing_scale = {'Ridge'}

        self._estimators = {
            'Linear Regression': LinearRegression(),
            'Ridge': Ridge(random_state=42),
            # Keep tree ensembles, but use lighter defaults; large tiers are further adapted in train_all_models.
            'Gradient Boosting': GradientBoostingRegressor(
                random_state=42,
                n_estimators=150,
                max_depth=3,
                subsample=0.8
            ),
            'Random Forest': RandomForestRegressor(
                random_state=42,
                n_estimators=150,
                max_depth=10,
                n_jobs=-1
            )
        }

        # XGBoost — primary tree-based model (optional, graceful fallback)
        try:
            from xgboost import XGBRegressor
            self._estimators['XGBoost'] = XGBRegressor(random_state=42, n_estimators=200, max_depth=6, learning_rate=0.1)
            logger.info("XGBoost loaded")
        except ImportError:
            logger.info("XGBoost not installed, skipping")

        # CatBoost — primary tree-based model (optional, graceful fallback)
        try:
            from catboost import CatBoostRegressor
            self._estimators['CatBoost'] = CatBoostRegressor(random_state=42, iterations=200, depth=6, verbose=False)
            logger.info("CatBoost loaded")
        except ImportError:
            logger.info("CatBoost not installed, skipping")

        # Configurable leakage exclusion list (issue #1)
        # Add column names here that are known to leak the target (e.g. revenue when target=sales).
        self.LEAKAGE_COLUMNS = []
        self.TIME_COLUMNS = {'year', 'month', 'day', 'weekday', 'quarter'}

        self.best_model = None
        self.best_model_name = None
        self.results = {}
        self.feature_importance = {}
        self.cv_scores = {}
        self.feature_cols = []
        self._numeric_cols = []
        self._cat_cols = []
        self._dropped_features = []  # Log features dropped for safety
        self._validation_warnings = []
        self.dataset_size_tier = None

    def _classify_dataset_size(self, n_rows: int) -> str:
        if n_rows < 50000:
            return 'SMALL'
        if n_rows < 200000:
            return 'MEDIUM'
        if n_rows < 500000:
            return 'LARGE'
        return 'VERY_LARGE'

    def _get_model_policy(self, tier: str, fast_mode: bool) -> Dict:
        """Lightweight runtime policy: which models to train/skip and how to sample."""
        skip = set()
        allow_only = None

        # Adaptive Gradient Boosting Gating (Phase 5):
        # Keep Gradient Boosting on SMALL datasets (<50k rows) to maximize accuracy,
        # and skip on MEDIUM/LARGE/VERY_LARGE datasets to maximize speed.
        if tier != 'SMALL':
            skip.add('Gradient Boosting')

        if fast_mode:
            # Fast mode prioritizes runtime-efficient models
            allow_only = {'Linear Regression', 'Ridge', 'Random Forest', 'XGBoost', 'CatBoost'}

        # Tail-sampling policy for heavy models (fit on a subset; evaluate on full test)
        sample_rows = {}
        if tier in ('LARGE', 'VERY_LARGE') or fast_mode:
            if tier == 'VERY_LARGE':
                # 500k–1M+ rows: use generous but bounded samples for speed
                sample_rows['Random Forest'] = 200000
                sample_rows['Gradient Boosting'] = 100000
                sample_rows['XGBoost'] = 400000
                sample_rows['CatBoost'] = 400000
            else:  # LARGE (200k–500k)
                # Conservative caps: avoid multi-minute training on 300k–500k rows
                sample_rows['Random Forest'] = 150000
                sample_rows['Gradient Boosting'] = 80000
                sample_rows['XGBoost'] = 300000
                sample_rows['CatBoost'] = 300000

        return {
            'skip': skip,
            'allow_only': allow_only,
            'sample_rows': sample_rows
        }

    def _auto_detect_leakage_columns(self, df: pd.DataFrame, target_col: str) -> set:
        """Auto-detect columns that are likely derived from or leak the target.
        Examples:
          - target='revenue' → drop any column containing 'revenue' or 'total_revenue'
          - target='final_price' → drop 'base_price' only if it's 100% correlated
          - target='sales' → drop 'calculated_sales', 'sales_amount', etc.
        Returns a set of column names to exclude."""
        exclude = set()
        target_lower = target_col.lower().replace('_', '').replace(' ', '')
        target_root = target_col.lower().split('_')[0]  # e.g. 'final_price' -> 'final'

        for col in df.columns:
            if col == target_col:
                continue
            col_norm = col.lower().replace('_', '').replace(' ', '')

            # Direct substring match (e.g. 'revenue' in 'total_revenue')
            if target_lower in col_norm or col_norm in target_lower:
                exclude.add(col)
                logger.info("Leakage auto-exclude: '%s' contains target substring '%s'", col, target_col)
                continue

            # Special case: if target is final_price, base_price is a strong leakage risk
            # but we let correlation check catch it rather than blanket exclude.
            # However, anything named 'calculated_<target>' or '<target>_derived' is leakage.
            if any(suffix in col_norm for suffix in ['calculated', 'derived', 'computed', 'estimated']):
                if target_root in col_norm:
                    exclude.add(col)
                    logger.info("Leakage auto-exclude: '%s' looks derived from target", col)

        return exclude

    def _get_target_aware_leakage_columns(self, df: pd.DataFrame, target_col: str) -> set:
        """Return columns that must be excluded because they are direct algebraic
        components of the target.  Rules are drawn from _TARGET_LEAKAGE_RULES and
        are explicit, target-conditional, and NOT correlation-based.

        Matching: a column is excluded when any rule fragment appears inside its
        normalized name (lower-case, underscores/spaces/hyphens removed).
        """
        exclude = set()
        target_norm = target_col.lower().replace('_', '').replace(' ', '').replace('-', '')
        rules = self._TARGET_LEAKAGE_RULES.get(target_norm, [])
        if not rules:
            return exclude

        for col in df.columns:
            if col == target_col:
                continue
            col_norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            for fragment in rules:
                if fragment in col_norm:
                    exclude.add(col)
                    logger.info(
                        "Leakage rule-exclude: '%s' excluded because target='%s' "
                        "(direct algebraic component, fragment '%s' matched)",
                        col, target_col, fragment
                    )
                    break  # one matching fragment is sufficient
        return exclude

    def _get_date_columns_to_exclude(self, df: pd.DataFrame) -> set:
        """Return original date/datetime columns to exclude from the model feature
        matrix when their temporal information has already been captured as
        year / month / quarter features  (Phase 1 — Change 4).

        The original date column is NOT removed from the DataFrame — it stays
        available for the forecasting pipeline which reads it directly.

        Exclusion is conditional: it only applies when at least one TIME_COLUMN
        feature already exists in df, ensuring backward compatibility with
        datasets that have no date column (e.g. Type2 seasonal-only datasets).
        """
        exclude = set()
        # Guard: skip if time-derived features have not been extracted yet
        if not (self.TIME_COLUMNS & set(df.columns)):
            return exclude

        for col in df.columns:
            # Exclude columns that are already parsed as datetime dtype
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                exclude.add(col)
                logger.info(
                    "Date column '%s' excluded from model features "
                    "(temporal info already captured in year/month/quarter)", col
                )
                continue
            # Exclude string/object columns whose name implies a date
            col_norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            if any(kw in col_norm for kw in ('date', 'datetime', 'timestamp')):
                exclude.add(col)
                logger.info(
                    "Date-named column '%s' excluded from model features "
                    "(temporal info already captured in year/month/quarter)", col
                )
        return exclude

    def _detect_column_types(self, df: pd.DataFrame, target_col: str) -> Tuple[List[str], List[str]]:
        """Detect numeric and categorical feature columns, excluding target,
        time features, leakage columns, and constant columns.
        Uses pd.api.types.is_numeric_dtype for robust detection (fixes issue #6)."""
        # Base exclusions: target + leakage columns. Do NOT exclude self.TIME_COLUMNS
        # so that tree ensembles get temporal seasonal context.
        exclude = {target_col} | set(self.LEAKAGE_COLUMNS)

        # Target / Identifier Leakage Prevention (Task 5E)
        id_keywords = {
            'customerid', 'orderid', 'billno', 'invoiceno', 'transactionid', 
            'invoiceid', 'receiptid', 'purchaseid', 'billid', 'transactionno', 
            'customer_id', 'order_id', 'bill_no', 'invoice_no', 'transaction_id'
        }
        for col in df.columns:
            col_norm = col.lower().replace('_', '').replace(' ', '').replace('-', '')
            if any(k in col_norm for k in id_keywords):
                exclude.add(col)
                logger.info("Identifier exclude in ML: '%s'", col)
            elif df[col].nunique() / len(df) > 0.95 and len(df) > 5:
                exclude.add(col)
                logger.info("High-cardinality exclude in ML: '%s'", col)

        # Auto-detect derived/leakage columns (existing substring-based check)
        auto_leak = self._auto_detect_leakage_columns(df, target_col)
        exclude |= auto_leak

        # Explicit target-aware algebraic leakage rules  (Phase 1 — Change 1)
        rule_leak = self._get_target_aware_leakage_columns(df, target_col)
        exclude |= rule_leak

        # Exclude original date columns whose temporal info is already in year/month/quarter
        # (Phase 1 — Change 4).  Forecasting pipeline still accesses the raw date column.
        date_excl = self._get_date_columns_to_exclude(df)
        exclude |= date_excl

        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
        cat_cols = [c for c in df.select_dtypes(include=['object', 'category']).columns
                    if c not in exclude and df[c].nunique() < 50]

        # Drop constant / zero-variance features (fixes issue #8)
        all_features = numeric_cols + cat_cols
        constant = [c for c in all_features if df[c].nunique() <= 1]
        if constant:
            logger.warning("Constant features dropped (zero variance): %s", constant)
            self._dropped_features.extend(constant)
            numeric_cols = [c for c in numeric_cols if c not in constant]
            cat_cols = [c for c in cat_cols if c not in constant]

        return numeric_cols, cat_cols

    def _validate_data(self, df: pd.DataFrame, target_col: str, feature_cols: List[str]) -> Dict:
        """Validate training data for common quality issues (fixes issue #11).
        Returns dict of warnings. Does NOT modify data — caller decides what to do."""
        warnings_log = []
        X = df[feature_cols]
        y = df[target_col]

        # 1. Missing values
        missing_pct = X.isnull().mean() * 100
        high_missing = missing_pct[missing_pct > 50]
        if not high_missing.empty:
            warnings_log.append(f"High missing values (>50%): {high_missing.to_dict()}")
            logger.warning("High missing features: %s", list(high_missing.index))

        # 2. Infinite values
        numeric_X = X.select_dtypes(include=[np.number])
        inf_counts = np.isinf(numeric_X).sum()
        inf_cols = inf_counts[inf_counts > 0]
        if not inf_cols.empty:
            warnings_log.append(f"Infinite values detected: {inf_cols.to_dict()}")
            logger.warning("Infinite values in: %s", list(inf_cols.index))

        # 3. Duplicate rows
        dup_count = df.duplicated().sum()
        if dup_count > 0:
            warnings_log.append(f"Duplicate rows: {dup_count} ({dup_count/len(df)*100:.1f}%)")
            logger.warning("Duplicates: %d rows", dup_count)

        # 4. Suspiciously high correlations among features (>0.95) — near-collinearity
        if len(numeric_X.columns) > 1:
            corr = numeric_X.corr().abs()
            # Get upper triangle (excluding diagonal)
            high_corr_pairs = []
            for i in range(len(corr.columns)):
                for j in range(i+1, len(corr.columns)):
                    c = corr.iloc[i, j]
                    if c > 0.95:
                        high_corr_pairs.append((corr.columns[i], corr.columns[j], round(c, 3)))
            if high_corr_pairs:
                warnings_log.append(f"Near-perfect feature correlations (>0.95): {high_corr_pairs}")
                logger.warning("High correlation pairs: %s", high_corr_pairs)

        # 5. Target leakage via correlation — if any feature correlates >0.99 with target
        if pd.api.types.is_numeric_dtype(y) and len(numeric_X.columns) > 0:
            target_corr = numeric_X.corrwith(y).abs().sort_values(ascending=False)
            leak_candidates = target_corr[target_corr > 0.99]
            if not leak_candidates.empty:
                warnings_log.append(f"⚠️ Possible target leakage: features with |corr| > 0.99 to target: {leak_candidates.to_dict()}")
                logger.warning("Possible leakage candidates: %s", list(leak_candidates.index))

        return {'warnings': warnings_log}

    def _build_preprocessor(self, numeric_cols: List[str], cat_cols: List[str],
                            needs_scale: bool = False) -> object:
        """Build a ColumnTransformer preprocessor with imputation + [scaling/OHE].
        IMPORTANT: Imputation happens INSIDE the pipeline, AFTER train/test split,
        preventing data leakage (fixes issue #3)."""
        transformers = []
        if numeric_cols:
            num_pipe = [('imputer', SimpleImputer(strategy='median'))]
            if needs_scale:
                num_pipe.append(('scaler', StandardScaler()))
            transformers.append(('num', Pipeline(num_pipe), numeric_cols))
        if cat_cols:
            cat_pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])
            transformers.append(('cat', cat_pipe, cat_cols))
        if not transformers:
            return None
        return ColumnTransformer(transformers, remainder='drop')

    def prepare_data(self, df: pd.DataFrame, target_col: str,
                       feature_cols: Optional[List[str]] = None,
                       chronological: bool = True) -> Tuple:
        """Prepare data for training with robust column type detection and validation.

        Args:
            chronological: If True, uses the last 20% of rows as test set
                           (time-series safe). If False, uses random split.
        """
        if feature_cols is None:
            numeric_cols, cat_cols = self._detect_column_types(df, target_col)
            feature_cols = numeric_cols + cat_cols
            self._numeric_cols = numeric_cols
            self._cat_cols = cat_cols
        else:
            self._numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
            self._cat_cols = [c for c in feature_cols if pd.api.types.is_object_dtype(df[c])]

        # Log excluded columns for transparency (fixes issue #1)
        excluded = set(df.columns) - {target_col} - set(feature_cols) - self.TIME_COLUMNS
        if excluded:
            logger.info("Excluded from training: %s", sorted(excluded))

        # Validate data quality (fixes issue #11)
        validation = self._validate_data(df, target_col, feature_cols)
        self._validation_warnings = validation.get('warnings', [])

        X = df[feature_cols]
        y = df[target_col]

        # IMPORTANT: No fillna here — let the Pipeline's imputer handle it
        # after train/test split to prevent data leakage (fixes issue #3).

        if chronological:
            # Time-series safe: last 20% chronologically (fixes issue #1)
            split_idx = int(len(df) * 0.8)
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, shuffle=False
            )

        return X_train, X_test, y_train, y_test, feature_cols

    def _compute_cv_score(self, model, X: pd.DataFrame, y: pd.Series,
                          model_name: Optional[str] = None,
                          fast_mode: bool = False) -> float:
        """Compute TimeSeriesSplit cross-validation R2 score (fixes issue #4)."""
        try:
            tier = getattr(self, 'dataset_size_tier', None)
            if tier == 'VERY_LARGE':
                n_splits = 2
                max_cv_rows = 75000
            elif tier == 'LARGE':
                n_splits = 2
                max_cv_rows = 150000
            elif tier == 'MEDIUM':
                n_splits = 3
                max_cv_rows = 500000
            else:
                n_splits = 3
                max_cv_rows = 500000

            # Fast mode: keep CV for primary models only
            if fast_mode and model_name not in {'Linear Regression', 'Ridge', 'Random Forest', 'XGBoost', 'CatBoost'}:
                return 0.0

            # Defensive: cap CV workload for huge datasets (keeps app responsive)
            if len(X) > max_cv_rows:
                X_cv = X.iloc[-max_cv_rows:]
                y_cv = y.iloc[-max_cv_rows:]
            else:
                X_cv = X
                y_cv = y

            tscv = TimeSeriesSplit(n_splits=n_splits)
            scores = cross_val_score(model, X_cv, y_cv, cv=tscv, scoring='r2', n_jobs=-1)
            return float(np.mean(scores))
        except Exception as e:
            logger.warning("CV warning for model: %s", e)
            return 0.0

    def _model_ranking_score(self, name: str, metrics: Dict) -> float:
        """
        Combined ranking score: rewards high R2, low RMSE, low MAE,
        stable CV, and penalizes overfitting (large train-test gap).
        Higher score is better (fixes issue #5).
        """
        r2 = metrics.get('test_r2', -999)
        rmse = metrics.get('test_rmse', 1e9)
        mae = metrics.get('test_mae', 1e9)
        cv = self.cv_scores.get(name, r2)
        overfit = abs(metrics.get('train_r2', 0) - r2)

        r2_score_norm = max(0, r2)
        rmse_score_norm = 1.0 / (1.0 + rmse / 1000.0)
        mae_score_norm = 1.0 / (1.0 + mae / 1000.0)
        cv_score_norm = max(0, cv)
        overfit_penalty = max(0, 1.0 - overfit)

        score = (
            0.30 * r2_score_norm +
            0.20 * rmse_score_norm +
            0.15 * mae_score_norm +
            0.20 * cv_score_norm +
            0.15 * overfit_penalty
        )
        return score

    def train_all_models(self, df: pd.DataFrame, target_col: str,
                         feature_cols: Optional[List[str]] = None,
                         chronological: bool = True,
                         fast_mode: bool = False) -> Dict:
        """Train all models with leakage-safe preprocessing and robust evaluation."""
        total_start = time.perf_counter()
        X_train, X_test, y_train, y_test, features = self.prepare_data(
            df, target_col, feature_cols, chronological=chronological
        )
        self.feature_cols = features

        self.dataset_size_tier = self._classify_dataset_size(len(df))

        print("Training Ensemble Models...")
        print("=" * 60)
        print(f"Features used ({len(features)}): {features[:8]}{'...' if len(features) > 8 else ''}")
        print(f"Numeric: {len(self._numeric_cols)} | Categorical: {len(self._cat_cols)}")
        print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows | Split: {'Chronological' if chronological else 'Shuffle=False'}")
        print(f"Dataset size tier: {self.dataset_size_tier}")
        if self.dataset_size_tier in ('LARGE', 'VERY_LARGE'):
            print("Adaptive training mode enabled for runtime efficiency on high-volume data")
        if fast_mode:
            print("Fast mode: enabled (runtime-prioritized training)")
        # Show dropped / excluded features (issue #1, #8, #11)
        if self._dropped_features:
            print(f"Dropped (constant/zero-variance): {self._dropped_features}")
        excluded = set(df.columns) - {target_col} - set(features) - self.TIME_COLUMNS
        if excluded:
            print(f"Excluded (target/time/leakage): {sorted(excluded)[:10]}{'...' if len(excluded) > 10 else ''}")
        if getattr(self, '_validation_warnings', []):
            print("⚠️ Validation warnings:")
            for w in self._validation_warnings[:3]:
                print(f"   - {w[:120]}")
        print("-" * 60)

        # Policy-driven skipping + sampling
        tier = self.dataset_size_tier
        policy = self._get_model_policy(tier, fast_mode=fast_mode)
        skipped_models = []

        # Per-model timing and warnings for executive / operational awareness
        model_times = {}
        runtime_warnings = []

        # Lightweight adaptive hyperparameters for large datasets (does not affect SMALL/MEDIUM)
        adaptive_params = {}
        if tier in ('LARGE', 'VERY_LARGE') or fast_mode:
            if tier == 'LARGE':
                adaptive_params = {
                    'Random Forest': {'n_estimators': 80, 'max_depth': 8, 'n_jobs': -1},
                    'Gradient Boosting': {'n_estimators': 90, 'max_depth': 3, 'subsample': 0.7},
                }
            else:
                adaptive_params = {
                    'Random Forest': {'n_estimators': 50, 'max_depth': 7, 'n_jobs': -1},
                    'Gradient Boosting': {'n_estimators': 70, 'max_depth': 2, 'subsample': 0.7},
                }

        for name, estimator in self._estimators.items():
            try:
                if policy.get('allow_only') is not None and name not in policy['allow_only']:
                    print(f"{name:20s} | Skipped: runtime policy for {tier} datasets")
                    skipped_models.append(name)
                    continue
                if name in policy.get('skip', set()):
                    print(f"{name:20s} | Skipped: runtime policy for {tier} datasets")
                    skipped_models.append(name)
                    continue

                # Apply adaptive params only when enabled (clone estimator via set_params)
                if adaptive_params and name in adaptive_params and hasattr(estimator, 'set_params'):
                    try:
                        estimator = estimator.set_params(**adaptive_params[name])
                    except Exception:
                        pass

                needs_scale = name in self._models_needing_scale
                preprocessor = self._build_preprocessor(self._numeric_cols, self._cat_cols, needs_scale)
                if preprocessor is None:
                    logger.warning("No valid features for model %s, skipping", name)
                    continue
                pipe = Pipeline([
                    ('preprocessor', preprocessor),
                    ('estimator', estimator)
                ])

                model_start = time.perf_counter()

                # Tail sampling for fit on huge datasets (chronological safety)
                X_fit = X_train
                y_fit = y_train
                sample_n = policy.get('sample_rows', {}).get(name)
                if sample_n and len(X_train) > sample_n:
                    X_fit = X_train.iloc[-sample_n:]
                    y_fit = y_train.iloc[-sample_n:]
                    print(f"{name:20s} | Training on tail sample: {len(X_fit):,} rows (of {len(X_train):,})")

                # Train pipeline (preprocessor handles impute + scale/OHE + estimator)
                pipe.fit(X_fit, y_fit)

                # Predictions
                train_pred = pipe.predict(X_train)
                test_pred = pipe.predict(X_test)

                # Metrics
                train_rmse = float(np.sqrt(mean_squared_error(y_train, train_pred)))
                test_rmse = float(np.sqrt(mean_squared_error(y_test, test_pred)))
                train_mae = float(mean_absolute_error(y_train, train_pred))
                test_mae = float(mean_absolute_error(y_test, test_pred))
                train_r2 = float(r2_score(y_train, train_pred))
                test_r2 = float(r2_score(y_test, test_pred))

                # Time-series cross-validation on full data (fixes issue #4)
                cv_r2 = self._compute_cv_score(pipe, pd.concat([X_train, X_test]),
                                                pd.concat([y_train, y_test]), model_name=name, fast_mode=fast_mode)
                self.cv_scores[name] = cv_r2

                elapsed = time.perf_counter() - model_start
                model_times[name] = elapsed

                self.results[name] = {
                    'model': pipe,
                    'train_rmse': train_rmse,
                    'test_rmse': test_rmse,
                    'train_mae': train_mae,
                    'test_mae': test_mae,
                    'train_r2': train_r2,
                    'test_r2': test_r2,
                    'cv_r2': cv_r2,
                    'fit_time_sec': elapsed,
                    'predictions': test_pred,
                    'actual': y_test.values
                }

                # Overfitting / suspicious-perfect detection (do not suppress model)
                if (test_r2 >= 0.995) or (test_rmse <= 1e-3):
                    runtime_warnings.append(
                        f"{name} shows near-perfect performance and may be overfitting or learning leakage-sensitive patterns."
                    )
                if abs(train_r2 - test_r2) > 0.15:
                    runtime_warnings.append(
                        f"{name} shows a large train-test performance gap; validate generalization on future periods."
                    )
                if (cv_r2 != 0.0) and (test_r2 - cv_r2) > 0.20:
                    runtime_warnings.append(
                        f"{name} outperforms CV by a wide margin; results may be unstable across time splits."
                    )

                # Training time guardrails (warn only)
                if tier == 'LARGE' and elapsed > 60:
                    runtime_warnings.append(f"{name} exceeded recommended runtime for LARGE datasets ({elapsed:.1f}s).")
                if tier == 'VERY_LARGE' and elapsed > 90:
                    runtime_warnings.append(f"{name} exceeded recommended runtime for VERY_LARGE datasets ({elapsed:.1f}s).")

                # Feature importance — standardized extraction from pipeline
                final_est = pipe.named_steps['estimator']
                raw_imp = {}
                try:
                    feat_names = pipe.named_steps['preprocessor'].get_feature_names_out()
                except Exception:
                    feat_names = self._numeric_cols + self._cat_cols

                if hasattr(final_est, 'feature_importances_'):
                    imp_vals = final_est.feature_importances_
                    raw_imp = dict(zip(feat_names[:len(imp_vals)], imp_vals))
                elif hasattr(final_est, 'coef_'):
                    coef_vals = np.abs(final_est.coef_)
                    if coef_vals.ndim > 1:
                        coef_vals = coef_vals.mean(axis=0)
                    raw_imp = dict(zip(feat_names[:len(coef_vals)], coef_vals))

                # Normalize to percentages (sum to 100)
                if raw_imp:
                    total = sum(abs(v) for v in raw_imp.values())
                    if total > 0:
                        self.feature_importance[name] = {
                            k: (abs(v) / total) * 100.0 for k, v in raw_imp.items()
                        }
                    else:
                        self.feature_importance[name] = {k: 0.0 for k in raw_imp}

                print(f"{name:20s} | R2: {test_r2:+.4f} | RMSE: {test_rmse:,.2f} | MAE: {test_mae:,.2f} | CV: {cv_r2:+.4f} | Time: {elapsed:.1f}s")

            except Exception as e:
                logger.error("Model %s failed: %s", name, str(e), exc_info=True)
                print(f"{name:20s} | Error: {e}")
                continue

        # Select best model using combined ranking (fixes issue #5)
        if self.results:
            ranked = sorted(self.results.keys(),
                            key=lambda k: self._model_ranking_score(k, self.results[k]),
                            reverse=True)
            self.best_model_name = ranked[0]
            self.best_model = self.results[self.best_model_name]['model']
            print(f"\nBest Model: {self.best_model_name} (combined score)")
            bm = self.results[self.best_model_name]
            print(f"  R2={bm['test_r2']:.4f}  RMSE={bm['test_rmse']:,.2f}  MAE={bm['test_mae']:,.2f}  CV={bm['cv_r2']:.4f}")

        # Runtime summary (lightweight, appended)
        total_elapsed = time.perf_counter() - total_start
        if model_times:
            fastest = min(model_times, key=model_times.get)
            slowest = max(model_times, key=model_times.get)
            print(f"\nTraining runtime: {total_elapsed:.1f}s | Fastest: {fastest} ({model_times[fastest]:.1f}s) | Slowest: {slowest} ({model_times[slowest]:.1f}s)")
        else:
            print(f"\nTraining runtime: {total_elapsed:.1f}s")

        # Enterprise efficiency summary
        print("\nTraining Efficiency Summary:")
        print(f"- Models trained: {len(self.results)}")
        print(f"- Models skipped: {len(skipped_models)}")
        print(f"- Total runtime: {total_elapsed:.1f}s")
        print(f"- Runtime optimization mode: {tier} dataset policy" + (" + fast_mode" if fast_mode else ""))
        print("- CV optimization applied: Yes")

        if runtime_warnings:
            print("\n⚠️ Model risk checks:")
            for w in list(dict.fromkeys(runtime_warnings))[:4]:
                print(f"   - {w}")

        return self.results

    def save_model(self, filepath: Optional[str] = None) -> str:
        """Persist the best model and metadata to disk via joblib (fixes issue #9)."""
        if self.best_model is None:
            raise ValueError("No model trained yet!")
        if filepath is None:
            filepath = "intellisales_best_model.joblib"
        payload = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'feature_cols': self.feature_cols,
            'results': self.results
        }
        joblib.dump(payload, filepath)
        print(f"Model saved to {filepath}")
        return filepath

    def load_model(self, filepath: str):
        """Load a persisted model from disk (fixes issue #9)."""
        payload = joblib.load(filepath)
        self.best_model = payload['model']
        self.best_model_name = payload['model_name']
        self.feature_cols = payload['feature_cols']
        self.results = payload.get('results', {})
        print(f"Model loaded: {self.best_model_name}")
        return self.best_model

    def get_best_model(self) -> Tuple[str, object]:
        """Get the best performing model"""
        return self.best_model_name, self.best_model

    def get_feature_importance(self, model_name: Optional[str] = None) -> Dict:
        """Get normalized feature importance (percentages) for a model, sorted descending."""
        if model_name is None:
            model_name = self.best_model_name

        if model_name in self.feature_importance:
            return dict(sorted(self.feature_importance[model_name].items(), key=lambda x: x[1], reverse=True))
        return {}

    def get_feature_importance_df(self, model_name: Optional[str] = None, top_n: int = 15) -> pd.DataFrame:
        """Return feature importance as a sorted DataFrame with percentages."""
        imp_dict = self.get_feature_importance(model_name)
        if not imp_dict:
            return pd.DataFrame(columns=['Feature', 'Importance (%)'])
        df = pd.DataFrame(list(imp_dict.items()), columns=['Feature', 'Importance (%)'])
        df = df.sort_values('Importance (%)', ascending=False).head(top_n).reset_index(drop=True)
        return df

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions using the best model.
        Expects the same feature columns used during training (fixes issue #8)."""
        if self.best_model is None:
            raise ValueError("No model has been trained yet!")
        if self.feature_cols:
            missing = set(self.feature_cols) - set(X.columns)
            if missing:
                raise ValueError(f"Missing features: {missing}")
            X = X[self.feature_cols]

        return self.best_model.predict(X)

    def get_model_comparison_df(self) -> pd.DataFrame:
        """Get comparison DataFrame sorted by final ranking score."""
        if not self.results:
            return pd.DataFrame()

        comparison_data = []
        for name, metrics in self.results.items():
            overfit = abs(metrics.get('train_r2', 0) - metrics['test_r2'])
            comparison_data.append({
                'Model': name,
                'Test R2': metrics['test_r2'],
                'Train R2': metrics['train_r2'],
                'Overfit (Train-Test)': overfit,
                'Test RMSE': metrics['test_rmse'],
                'Test MAE': metrics['test_mae'],
                'CV R2': metrics.get('cv_r2', 0),
                'Ranking Score': self._model_ranking_score(name, metrics)
            })

        return pd.DataFrame(comparison_data).sort_values('Ranking Score', ascending=False)
