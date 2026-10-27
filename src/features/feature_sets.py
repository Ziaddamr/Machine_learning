CLASSIFICATION_TARGET = "IsCanceled"

CLASSIFICATION_REMOVED = [
    "ReservationStatus",
    "ReservationStatusDate",
    "BookingChanges",
    "AssignedRoomType",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]
REGRESSION_TARGET = "ADR"
REGRESSION_REMOVED = [
    "ReservationStatus",
    "ReservationStatusDate",
    "BookingChanges",
    "AssignedRoomType",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "IsCanceled"
]


def get_X_y_classification(df):
    y = df[CLASSIFICATION_TARGET]
    X = df.drop(columns=[CLASSIFICATION_TARGET] + CLASSIFICATION_REMOVED)
    return X, y


def get_X_y_regression(df):
    y = df[REGRESSION_TARGET]
    X = df.drop(columns=[REGRESSION_TARGET]+REGRESSION_REMOVED)
    return X, y


 # for test
if __name__ == "__main__":
    import pandas as pd
    from src.data.load import PROJECT_ROOT

    train = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "train.csv")
    X_train, y_train = get_X_y_classification(train)

    print(X_train.shape, y_train.shape)
    print(X_train.columns.tolist())
    X_reg, y_reg = get_X_y_regression(train)
    print("Regression:", X_reg.shape, y_reg.shape)
    print("IsCanceled in X?", "IsCanceled" in X_reg.columns)
    print("ADR in X?", "ADR" in X_reg.columns)
