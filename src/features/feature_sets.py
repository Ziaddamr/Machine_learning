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
CLUSTRING_REMOVED = [
    "IsCanceled", "ReservationStatus", "ReservationStatusDate",
    "BookingChanges", "AssignedRoomType", "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
    "Country", "Agent", "Company",
    "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "Babies", "DaysInWaitingList", "Meal", "ReservedRoomType", "DistributionChannel",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
]


def get_X_y_classification(df):
    y = df[CLASSIFICATION_TARGET]
    X = df.drop(columns=[CLASSIFICATION_TARGET] + CLASSIFICATION_REMOVED)
    return X, y


def get_X_y_regression(df):
    y = df[REGRESSION_TARGET]
    X = df.drop(columns=[REGRESSION_TARGET]+REGRESSION_REMOVED)
    return X, y


def get_X_clustring(df):
    X = df.drop(columns=CLUSTRING_REMOVED)
    return X

 # for test
if __name__ == "__main__":
    import pandas as pd
    from src.data.load import PROJECT_ROOT

    train = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "train.csv")
    X_train, y_train = get_X_y_classification(train)

    X_clu = get_X_clustring(train)
    print("Clustering:", X_clu.shape)
    print(X_clu.columns.tolist())
    print("IsCanceled in X?", "IsCanceled" in X_clu.columns)

    # numbers for the report (group E reasons)
    for col in ["Babies", "DaysInWaitingList", "PreviousCancellations", "PreviousBookingsNotCanceled"]:
        print(col, "% zeros:", round((train[col] == 0).mean() * 100, 1))
    print(train["Meal"].value_counts(normalize=True).head(3))
