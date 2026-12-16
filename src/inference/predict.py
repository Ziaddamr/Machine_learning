"""Predict ADR and cancellation for one new booking, using the saved pipelines."""
import joblib
import pandas as pd

from src.config import ARTIFACTS_DIR


FALLBACK_FILES = {                                     # backup if final model not created yet
    "regression": "gradient_boosting_tuned.joblib",
    "classification": "random_forest_tuned.joblib",
}


def model_path(task):
    final = ARTIFACTS_DIR / task / "final_model.joblib"   # official best model (from final.py)
    if final.exists():
        return final
    return ARTIFACTS_DIR / task / FALLBACK_FILES[task]

_loaded = {}                                           #  load each model only once


def load_model(task):
    if task not in _loaded:
        path = model_path(task)
        if not path.exists():
            raise FileNotFoundError(
                f"No saved model at {path}. Run: py main.py tune --task {task}")
        print(f"Loading {task} model: {path.name}")
        _loaded[task] = joblib.load(path)              # loads trained pipeline (not data)
    return _loaded[task]

def predict_booking(booking):
    row = pd.DataFrame([booking])  # dict -> 1-row table  user input -> DataFrame model needs a table, not a dict

    regressor = load_model("regression")
    adr = float(regressor.predict(row)[0])             # [112.4] -> 112.4

    row["ADR"] = adr                                   # classifier needs ADR as input
    classifier = load_model("classification")
    cancel_prob = float(classifier.predict_proba(row)[0, 1])  
    will_cancel = int(cancel_prob > 0.5)               # threshold 0.5 -> 1/0

    return {"adr": adr, "cancel_probability": cancel_prob, "will_cancel": will_cancel}

# (column, default value, allowed choices or None for a number)
QUESTIONS = [
    ("LeadTime", 45, None),
    ("ArrivalDateYear", 2017, None),
    ("ArrivalDateMonth", "August", ["January", "February", "March", "April", "May", "June",
                                    "July", "August", "September", "October", "November", "December"]),
    ("ArrivalDateDayOfMonth", 15, None),
    ("StaysInWeekendNights", 1, None),
    ("StaysInWeekNights", 2, None),
    ("Adults", 2, None),
    ("Children", 0, None),
    ("Babies", 0, None),
    ("Meal", "BB", ["BB", "HB", "FB", "SC"]),
    ("Country", "PRT", None),
    ("MarketSegment", "Online TA", ["Online TA", "Offline TA/TO", "Groups", "Direct",
                                    "Corporate", "Complementary", "Aviation"]),
    ("DistributionChannel", "TA/TO", ["TA/TO", "Direct", "Corporate", "GDS"]),
    ("IsRepeatedGuest", 0, [0, 1]),
    ("PreviousCancellations", 0, None),
    ("PreviousBookingsNotCanceled", 0, None),
    ("ReservedRoomType", "A", ["A", "B", "C", "D", "E", "F", "G"]),
    ("DepositType", "No Deposit", ["No Deposit", "Non Refund", "Refundable"]),
    ("Agent", 9, None),
    ("Company", None, None),
    ("DaysInWaitingList", 0, None),
    ("CustomerType", "Transient", ["Transient", "Transient-Party", "Contract", "Group"]),
]

TEXT_COLUMNS = {"ArrivalDateMonth", "Meal", "Country", "MarketSegment",
                "DistributionChannel", "ReservedRoomType", "DepositType", "CustomerType"}


def ask(column, default, choices):
    hint = f" {choices}" if choices else ""
    while True:                                        # repeat until a valid answer
        answer = input(f"{column}{hint} [{default}]: ").strip()
        if answer == "":
            return default
        if column in TEXT_COLUMNS:
            value = answer
        else:
            try:
                value = int(answer)
            except ValueError:
                print("  Please enter a whole number.")
                continue                               
        if choices and value not in choices:
            print(f"  Please choose one of {choices}.")
            continue
        return value


def run_cli():
    print("Enter the booking (press Enter to keep the value in brackets).")
    booking = {column: ask(column, default, choices) for column, default, choices in QUESTIONS}
    result = predict_booking(booking)
    print()
    print(f"Predicted ADR:            {result['adr']:.2f}")
    print(f"Cancellation probability: {result['cancel_probability']:.0%}")
    print(f"Prediction:               {'CANCELED' if result['will_cancel'] else 'NOT canceled'}")