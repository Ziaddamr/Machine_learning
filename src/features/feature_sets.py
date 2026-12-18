CLASSIFICATION_TARGET = "IsCanceled"
REGRESSION_TARGET = "ADR"

LEAKY_COLUMNS = {
    "ReservationStatus": "Direct leakage: final status (Canceled / Check-Out / No-Show) IS the outcome.",
    "ReservationStatusDate": "Direct leakage: date the final status was set; only exists after the outcome.",
    "AssignedRoomType": "Set at check-in. A value different from ReservedRoomType reveals the guest arrived.",
    "BookingChanges": "Counted until check-in or cancellation, so its final value is not known at confirmation.",
    "RequiredCarParkingSpaces": "Usually recorded/updated at arrival; in H2 canceled bookings almost never have it.",
    "TotalOfSpecialRequests": "Requests keep being added after booking up to arrival; final count is post-prediction.",
}
TARGET_OF_OTHER_TASK = {
    "IsCanceled": "Excluded from the ADR regression: whether the booking is canceled is a FUTURE outcome.",
}
ENGINEERED_REPLACEMENTS = {
    "StaysInWeekNights": "Replaced by TotalNights (= weekend + week nights) to avoid an exact linear duplicate.",
    "Adults": "Replaced by TotalGuests (= adults + children + babies) to avoid an exact linear duplicate.",
}

CLASSIFICATION_NUMERIC = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "TotalNights",
    "TotalGuests",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "DaysInWaitingList",
    "ADR",
]
CLASSIFICATION_CATEGORICAL = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "Company", "CustomerType",
]

REGRESSION_NUMERIC = [c for c in CLASSIFICATION_NUMERIC if c != "ADR"]
REGRESSION_CATEGORICAL = list(CLASSIFICATION_CATEGORICAL)


CLUSTERING_NUMERIC = ["LeadTime", "TotalNights",
                      "TotalGuests", "Children", "ADR"]
# IsRepeatedGuest is a 0/1 flag (about 3% are 1). Scaled as a number, a repeat guest sits ~5.8
# standard deviations from everyone else, and that single gap dominated every clustering.
# One-hot keeps it as an unscaled 0/1, like the other categories.
CLUSTERING_CATEGORICAL = ["MarketSegment", "CustomerType", "DepositType", "IsRepeatedGuest"]

_ENGINEERING_INPUTS = ["StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
                       "ArrivalDateMonth"]
_ENGINEERED = {"TotalNights", "TotalGuests", "ArrivalMonthNum"}


def raw_inputs(numeric, categorical):
    cols = [c for c in numeric +
            categorical if c not in _ENGINEERED] + _ENGINEERING_INPUTS
    return list(dict.fromkeys(cols))  # de-duplicate, keep order


CLASSIFICATION_INPUTS = raw_inputs(
    CLASSIFICATION_NUMERIC, CLASSIFICATION_CATEGORICAL)
REGRESSION_INPUTS = raw_inputs(REGRESSION_NUMERIC, REGRESSION_CATEGORICAL)
CLUSTERING_INPUTS = raw_inputs(CLUSTERING_NUMERIC, CLUSTERING_CATEGORICAL)

FEATURES = {
    "classification": (CLASSIFICATION_NUMERIC, CLASSIFICATION_CATEGORICAL),
    "regression": (REGRESSION_NUMERIC, REGRESSION_CATEGORICAL),
    "clustering": (CLUSTERING_NUMERIC, CLUSTERING_CATEGORICAL),
}


def get_X_y_classification(df):
    return df[CLASSIFICATION_INPUTS].copy(), df[CLASSIFICATION_TARGET].copy()


def get_X_y_regression(df):
    return df[REGRESSION_INPUTS].copy(), df[REGRESSION_TARGET].copy()


def get_X_clustering(df):
    return df[CLUSTERING_INPUTS].copy()


def _check_no_leaks():
    """Fail loudly if a leaky column ever sneaks into a feature list."""
    for task, (num, cat) in FEATURES.items():
        used = set(num) | set(cat)
        bad = used & set(LEAKY_COLUMNS)
        assert not bad, f"{task} uses leaky columns: {bad}"
    assert REGRESSION_TARGET not in REGRESSION_INPUTS
    assert CLASSIFICATION_TARGET not in REGRESSION_INPUTS + \
        CLASSIFICATION_INPUTS + CLUSTERING_INPUTS


_check_no_leaks()
