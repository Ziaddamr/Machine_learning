CLASSIFICATION_TARGET = "IsCanceled"

CLASSIFICATION_REMOVED = [
    "ReservationStatus",
    "ReservationStatusDate",
    "BookingChanges",
    "AssignedRoomType",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]


def get_X_y_classification(df):
    y = df[CLASSIFICATION_TARGET]
    X = df.drop(columns=[CLASSIFICATION_TARGET] + CLASSIFICATION_REMOVED)
    return X, y


 # for test
if __name__ == "__main__":
    import pandas as pd
    from src.data.load import PROJECT_ROOT

    train = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "train.csv")
    X_train, y_train = get_X_y_classification(train)

    print(X_train.shape, y_train.shape)
    print(X_train.columns.tolist())
    top = train["Country"].value_counts().head(10).index
    print(train[train["Country"].isin(top)].groupby(
        "Country")["IsCanceled"].mean())
