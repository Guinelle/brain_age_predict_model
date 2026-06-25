from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
N_SPLITS = 5
ID_COL = "subject_ID"
TARGET_COL = "年龄"


def infer_project_root() -> Path:
    script_path = Path(__file__).resolve()
    if script_path.parent.name.lower() in {"src", "scripts"}:
        return script_path.parent.parent
    return Path.cwd()


PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data" / "resource"
TRAIN_DIR = DATA_DIR / "Train"
TEST_DIR = DATA_DIR / "Test"
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample" / "submission_sample.csv"
OUT_DIR = PROJECT_ROOT / "result"

FILE_TEMPLATES = {
    "subject_info": "subject",
    "aseg": "aseg",
    "wmparc": "wmparc",
    "lh.GausCurv": "lh_GausCurv",
    "lh.GrayVol": "lh_GrayVol",
    "lh.MeanCurv": "lh_MeanCurv",
    "lh.SurfArea": "lh_SurfArea",
    "lh.ThickAvg": "lh_ThickAvg",
    "rh.GausCurv": "rh_GausCurv",
    "rh.GrayVol": "rh_GrayVol",
    "rh.MeanCurv": "rh_MeanCurv",
    "rh.SurfArea": "rh_SurfArea",
    "rh.ThickAvg": "rh_ThickAvg",
}


def read_csv_smart(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    encodings = ["utf-8-sig", "utf-8", "gbk"]
    last_error: Exception | None = None

    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, nrows=nrows)
        except UnicodeDecodeError as e:
            last_error = e

    raise UnicodeDecodeError(
        "unknown", b"", 0, 1, f"Failed to decode {path}: {last_error}"
    )


def ensure_file_exists(path: str | Path, description: str) -> Path:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def ensure_directory_exists(path: str | Path, description: str) -> Path:
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def clean_column_name(col):
    return (
        str(col)
        .strip()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(".", "_")
    )


def load_feature_csv(file_path: str | Path) -> pd.DataFrame:
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"找不到文件: {file_path}")

    df = read_csv_smart(file_path)
    df.columns = [clean_column_name(c) for c in df.columns]

    if len(df.columns) > 0:
        first_col = df.columns[0]
        df = df.rename(columns={first_col: ID_COL})
        df[ID_COL] = df[ID_COL].astype(str).str.strip()

    return df


def find_matching_file(template_name, csv_files, suffix):
    patterns = [
        f"{template_name} - {suffix}",
        f"{template_name}- {suffix}",
        f"{template_name}-{suffix}",
        f"{template_name} {suffix}",
    ]
    for pattern in patterns:
        if pattern in csv_files:
            return csv_files[pattern]

    for name in csv_files.keys():
        if name.startswith(template_name) and suffix in name:
            return csv_files[name]

    return None


def sort_by_columns(df, columns):
    return df.sort_values(by=columns, kind="mergesort").reset_index(drop=True)


def find_age_column(df):
    for column in df.columns:
        if TARGET_COL in str(column) or str(column).lower() == "age":
            return column
    return None


def sort_for_position_merge(df, template_name):
    if len(df.columns) < 2:
        return df.reset_index(drop=True)

    if template_name == "subject_info":
        sort_columns = [df.columns[1]]
        age_column = find_age_column(df)
        if age_column is not None:
            df = df.copy()
            df[age_column] = pd.to_numeric(df[age_column], errors="coerce")
            sort_columns.append(age_column)
        return sort_by_columns(df, sort_columns)

    return sort_by_columns(df, [df.columns[1]])


def process_dataset(input_dir: str | Path) -> pd.DataFrame:
    input_dir = ensure_directory_exists(input_dir, "数据目录")
    csv_files = {f.stem: f for f in input_dir.glob("*.csv")}

    suffix = None
    for name in csv_files.keys():
        if "subject_info" in name:
            match = re.search(r"(\d+)$", name)
            if match:
                suffix = match.group(1)
                break

    subject_file = find_matching_file("subject_info", csv_files, suffix)
    if subject_file is None:
        raise FileNotFoundError(f"找不到匹配文件: subject_info ({suffix})")

    subject_df = load_feature_csv(subject_file)
    subject_df = sort_for_position_merge(subject_df, "subject_info")

    merged_df = subject_df.copy()

    for template_name, prefix in FILE_TEMPLATES.items():
        if template_name == "subject_info":
            continue

        file_path = find_matching_file(template_name, csv_files, suffix)
        if file_path is None:
            raise FileNotFoundError(f"找不到匹配文件: {template_name} ({suffix})")

        df = load_feature_csv(file_path)
        df = sort_for_position_merge(df, template_name)

        feature_cols = [col for col in df.columns if col != ID_COL]
        new_columns = {col: f"{prefix}__{col}" for col in feature_cols}
        df = df.rename(columns=new_columns)

        merged_df = pd.concat(
            [
                merged_df.reset_index(drop=True),
                df[list(new_columns.values())].reset_index(drop=True),
            ],
            axis=1,
        )

    return merged_df


def select_xgboost_device() -> str:
    if not XGB_AVAILABLE:
        raise RuntimeError("当前环境未安装 xgboost，无法继续执行。")

    build_info = getattr(xgb, "build_info", None)
    if callable(build_info):
        info = build_info()
        cuda_enabled = str(info.get("USE_CUDA", "")).strip().lower()
        if cuda_enabled and cuda_enabled not in {"1", "true", "on", "yes"}:
            return "cpu"

    return "cuda"


def get_feature_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    id_col: str,
) -> list[str]:
    drop_cols = {id_col, target_col}
    drop_cols.update(c for c in train_df.columns if str(c).startswith("注"))
    base_features = [c for c in train_df.columns if c not in drop_cols]
    return [c for c in base_features if c in test_df.columns]


def split_feature_types(df: pd.DataFrame, feature_cols: list[str]) -> tuple[list[str], list[str]]:
    categorical_cols = [c for c in ["MRI扫描仪类型", "性别"] if c in feature_cols]

    for c in feature_cols:
        if c in categorical_cols:
            continue
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
            numeric_ratio = pd.to_numeric(df[c], errors="coerce").notna().mean()
            if numeric_ratio < 0.8:
                categorical_cols.append(c)

    numeric_cols = [c for c in feature_cols if c not in categorical_cols]
    return numeric_cols, categorical_cols


def coerce_numeric_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = train_df.copy()
    test_df = test_df.copy()

    for c in numeric_cols:
        train_df[c] = pd.to_numeric(train_df[c], errors="coerce")
        test_df[c] = pd.to_numeric(test_df[c], errors="coerce")

    return train_df, test_df


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    transformers = []

    if numeric_cols:
        numeric_pipe = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipe, numeric_cols))

    if categorical_cols:
        categorical_pipe = Pipeline(
            steps=[
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_xgboost(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    device = select_xgboost_device()

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    base_model = xgb.XGBRegressor(
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=0,
        tree_method="hist",
        device=device,
    )
    param_grid = {
        "model__n_estimators": [300],
        "model__max_depth": [None],
        "model__learning_rate": [0.03],
        "model__subsample": [0.7],
        "model__colsample_bytree": [0.8],
        "model__reg_alpha": [1.0],
        "model__reg_lambda": [10.0],
    }

    xgb_pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", base_model),
        ]
    )

    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    search = GridSearchCV(
        estimator=xgb_pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
        refit=True,
        return_train_score=False,
        verbose=0,
    )
    search.fit(X, y)
    return search.best_estimator_


def make_submission(
    predictions: np.ndarray,
    test_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    out_dir: str | Path,
    id_col: str = "subject_ID",
    target_col: str = "年龄",
) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.DataFrame(
        {
            id_col: test_df[id_col].astype(str).values,
            target_col: np.round(predictions).astype(int),
        }
    )
    sample_ids = sample_df[id_col].astype(str)
    pred_map = pred_df.set_index(id_col)[target_col]

    submission = sample_df.copy()
    submission[id_col] = sample_ids.values
    submission[target_col] = sample_ids.map(pred_map).astype(int).values
    submission.to_csv(out_dir / "submission.csv", index=False, encoding="utf-8-sig")
    return submission


def main() -> None:
    ensure_directory_exists(TRAIN_DIR, "训练集目录")
    ensure_directory_exists(TEST_DIR, "测试集目录")
    sample_csv = ensure_file_exists(SAMPLE_CSV, "提交样例 CSV")

    train_df = process_dataset(TRAIN_DIR)
    test_df = process_dataset(TEST_DIR)
    sample_df = read_csv_smart(sample_csv)

    train_df[TARGET_COL] = pd.to_numeric(train_df[TARGET_COL], errors="raise")

    feature_cols = get_feature_columns(
        train_df=train_df,
        test_df=test_df,
        target_col=TARGET_COL,
        id_col=ID_COL,
    )

    numeric_cols, categorical_cols = split_feature_types(train_df, feature_cols)
    train_df, test_df = coerce_numeric_columns(train_df, test_df, numeric_cols)

    X = train_df[feature_cols].copy()
    y = train_df[TARGET_COL].copy()
    X_test = test_df[feature_cols].copy()

    best_model = train_xgboost(
        X=X,
        y=y,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )

    predictions = best_model.predict(X_test)
    predictions = np.clip(predictions, y.min(), y.max())

    make_submission(
        predictions=predictions,
        test_df=test_df,
        sample_df=sample_df,
        out_dir=OUT_DIR,
        id_col=ID_COL,
        target_col=TARGET_COL,
    )


if __name__ == "__main__":
    main()
