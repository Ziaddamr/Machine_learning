import pandas as pd

from src.config import CONFIG, PROJECT_ROOT, RAW_DATA
EXPECTED_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
    "Babies", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ReservedRoomType", "AssignedRoomType",
    "BookingChanges", "DepositType", "Agent", "Company", "DaysInWaitingList", "CustomerType", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "ReservationStatus", "ReservationStatusDate",
]


def load_raw(path=RAW_DATA) -> pd.DataFrame:
    """Read H2.csv, verify it is the City Hotel file, strip padding spaces from text cells.

    The CSV pads text values with spaces ("HB       "), which would otherwise create
    fake extra categories. Stripping is the only change made here.
    """
    df = pd.read_csv(path)

    expected_shape = tuple(CONFIG["data"]["expected_shape"])
    if df.shape != expected_shape:
        raise AssertionError(
            f"Unexpected shape {df.shape}, expected {expected_shape} (is this H2.csv?)")
    if list(df.columns) != EXPECTED_COLUMNS:
        raise AssertionError(
            "Columns do not match the H2 schema in the project description.")

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    return df
