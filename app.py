import json
import time
import calendar
import streamlit as st 
from src.inference.predict import (QUESTIONS, TEXT_COLUMNS, load_model,
                                   model_path, predict_booking)
from src.config import OUTPUTS_DIR
from src.evaluation.final import RULES, choose_model, read_results

st.set_page_config(page_title="Hotel booking predictor")
st.title("Hotel booking predictor")
st.write("Enter a booking to predict its ADR and the chance it will be canceled.")
TASKS = ("regression", "classification")
predict_tab, models_tab = st.tabs(["Predict", "Models"])

# written first so if predict fails, the models tab is still visible and shows the error
with models_tab:
    LABELS = {"regression": "ADR regression",
              "classification": "Cancellation classification"}
    # (column, label, number format, lower is better)
    CARDS = {
        "regression": [("val_rmse", "Val RMSE", ".2f", True), # True that lower is better
                       ("val_mae", "Val MAE", ".2f", True),
                       ("val_r2", "Val R²", ".3f", False),
                       ("fit_seconds", "Fit time (s)", ".1f", True)],
        "classification": [("val_f1", "Val F1", ".3f", False),
                           ("val_precision", "Precision", ".3f", False),
                           ("val_recall", "Recall", ".3f", False),
                           ("val_accuracy", "Accuracy", ".3f", False),
                           ("val_roc_auc", "ROC AUC", ".3f", False)],
    }

    @st.cache_data
    def results_table(task):
        return read_results(task) #function in final.py that combines baseline and tuned results into one table

    for task in TASKS:
        table = results_table(task)
        name, stage, _ = choose_model(task) #eg. (gradient_boosting, tuned, _) the best model name, stage 
        rule = RULES[task] # Drop dummy models , find best validation socre: lowest rmse for regression, highest f1 for classification. If multiple models are within `tie` of the best, choose the one with the smallest train-validation gap. like in caption
        best_word = "lowest" if rule["lower_is_better"] else "highest"

        st.subheader(LABELS[task])
        st.caption(f"Selected: {name} ({stage}). Rule: {best_word} {rule['metric']} on validation; "
                   f"models within {rule['tie']} of the best are tied, and the smallest "
                   f"train-validation gap wins.")

        row = table[(table["model"] == name) & (table["stage"] == stage)].iloc[0]
        baseline = table[(table["model"] == name) & (table["stage"] == "baseline")]

        for card, (column, label, fmt, lower) in zip(st.columns(len(CARDS[task])), CARDS[task]):
            delta = None
            if stage == "tuned" and not baseline.empty:
                change = row[column] - baseline.iloc[0][column]
                delta = f"{change:+{fmt}} vs baseline"
            card.metric(label, f"{row[column]:{fmt}}", delta=delta,
                        delta_color="inverse" if lower else "normal")
                   
                    # final test-set result (scored once by `py main.py final`)
        final_path = OUTPUTS_DIR / "milestone2" / task / "final_test_results.json"
        if final_path.exists():
            final = json.loads(final_path.read_text(encoding="utf-8"))
            test = final["test_metrics"]
            st.markdown(f"**Test set (final, {final['n_test']:,} unseen bookings)**")
            for card, (column, label, fmt, lower) in zip(st.columns(len(CARDS[task])), CARDS[task]):
                key = column.replace("val_", "")
                if key in test:
                    change = test[key] - row[column]
                    card.metric(label.replace("Val ", "Test "), f"{test[key]:{fmt}}",
                                delta=f"{change:+{fmt}} vs validation",
                                delta_color="inverse" if lower else "normal")
        else:
            st.info(f"No test result yet. Run: py main.py final --task {task}")
                 
                    # overfitting meter: same model scored on its own training data vs new data
        metric_col = rule["metric"]                       # val_rmse or val_f1
        train_col = metric_col.replace("val_", "train_")  # train_rmse or train_f1
        if "overfit_gap" in row:
            gap = row["overfit_gap"]
            if task == "regression":
                ok = gap / row[metric_col] <= 0.25        # validation error at most 25% above train
            else:
                ok = gap <= 0.05                          # F1 drops by at most 0.05 on new data
            st.markdown("**Overfitting check (train vs validation)**")
            c1, c2, c3 = st.columns(3)
            c1.metric(f"Train {metric_col[4:].upper()}", f"{row[train_col]:.3f}")
            c2.metric(f"Validation {metric_col[4:].upper()}", f"{row[metric_col]:.3f}")
            c3.metric("Gap", f"{gap:.3f}")
            if ok:
                st.success("Small gap: the model performs about as well on new data as on its training data.")
            else:
                st.warning("Large gap: the model does much better on its training data (overfitting).")

        in_use = model_path(task).name
        if in_use not in ("final_model.joblib", f"{name}_{stage}.joblib"):
            st.warning(f"The Predict tab uses {in_use}, not the selected model. "
                       f"Run: py main.py final --task {task}")

        # all models, best first; the selected one highlighted
        metric, lower_first = str(rule["metric"]), bool(rule["lower_is_better"])
        shown = (["model", "stage"] + [column for column, *_ in CARDS[task]]
                 + [c for c in (train_col, "overfit_gap") if c in table.columns])
        ranked = (table.loc[~table["model"].str.startswith("dummy")]
                  .sort_values(metric, ascending=lower_first)[shown]
                  .reset_index(drop=True))
        is_selected = (ranked["model"] == name) & (ranked["stage"] == stage)

        def highlight(row):
            colour = "background-color: rgba(28, 131, 225, 0.25)" if is_selected[row.name] else ""
            return [colour] * len(row)

        styled = ranked.style.apply(highlight, axis=1)
        for column in (train_col, "overfit_gap"):
            if column in ranked.columns:
                styled = styled.format("{:.3f}", subset=[column])
            styled = styled.format(f"{{:{fmt}}}", subset=[column])
        st.dataframe(styled, hide_index=True)

        dummy = table[table["model"].str.startswith("dummy")]
        if not dummy.empty:
            st.caption(f"Dummy baseline ({dummy.iloc[0]['model']}): "
                       f"{metric} = {dummy.iloc[0][metric]:.3f}")

        # plots saved by train/tune for the selected model
        plot_dir = OUTPUTS_DIR / "milestone2" / task
        kinds = ["diagnostics"] if task == "regression" else ["confusion_matrix", "roc_pr"]
        images = [plot_dir / f"{name}_{stage}_{kind}.png" for kind in kinds]
        images = [path for path in images if path.exists()]
        for spot, path in zip(st.columns(max(len(images), 1)), images):
            spot.image(str(path))
        st.divider()

with predict_tab:

    missing = [task for task in TASKS if not model_path(task).exists()]
    if missing:
        for task in missing:
            st.error(f"{task}: no model at {model_path(task)}. Run: py main.py tune --task {task}")
        st.stop()


    @st.cache_resource(show_spinner="Loading models...")
    def warm_up_models():
        """Load both pipelines once per server, so every prediction is fast."""
        for task in TASKS:
            load_model(task)
        predict_booking({column: default for column, default, _ in QUESTIONS})
        return {task: model_path(task).name for task in TASKS}


    model_names = warm_up_models()
    st.caption(f"Models in use: ADR → {model_names['regression']} · "
               f"Cancellation → {model_names['classification']}")


    OPTIONAL_IDS = {"Agent", "Company"}
    LIMITS = {"ArrivalDateYear": (2015, 2100), "ArrivalDateDayOfMonth": (1, 31)}

    def input_widget(column, default, choices):
        """Show one input for a QUESTIONS entry and return the value typed in."""
        if choices:                                   # fixed list -> dropdown
            return st.selectbox(column, choices, index=choices.index(default))
        if column in TEXT_COLUMNS:                    # free text (Country)
            return (st.text_input(column, value=default) or "").strip().upper()
        if column in OPTIONAL_IDS:                    # ID or nothing
            has_id = st.checkbox(f"Has {column}", value=default is not None)
            if not has_id:
                return None
            return st.number_input(f"{column} ID", min_value=0, step=1,
                                   value=default if default is not None else 1)
        low, high = LIMITS.get(column, (0, None))
        return st.number_input(column, min_value=low, max_value=high, step=1, value=default)

   # Layout: 4 sections x 3 columns (i % 3 -> left, middle, right). SECTIONS is layout only;
   # the assert guarantees every QUESTIONS field appears exactly once. booking = the user's
   # inputs in QUESTIONS order -> the same dict the CLI sends to predict_booking.
    SECTIONS = {
        "Stay": ["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth",
                 "LeadTime", "StaysInWeekendNights", "StaysInWeekNights"],
        "Guests": ["Adults", "Children", "Babies",
                   "Country", "CustomerType", "IsRepeatedGuest"],
        "Booking": ["Meal", "ReservedRoomType", "DepositType",
                    "MarketSegment", "DistributionChannel", "DaysInWaitingList"],
        "Agent and history": ["Agent", "Company",
                              "PreviousCancellations", "PreviousBookingsNotCanceled"],
    }
    SPEC = {column: (default, choices) for column, default, choices in QUESTIONS}
    assert sorted(sum(SECTIONS.values(), [])) == sorted(SPEC), \
        "SECTIONS must list every QUESTIONS column exactly once"

    values = {}
    for title, columns in SECTIONS.items():
        st.subheader(title)
        grid = st.columns(3)
        for i, column in enumerate(columns):
            with grid[i % 3]:
                values[column] = input_widget(column, *SPEC[column])

    # same column order as QUESTIONS / the CLI
    booking = {column: values[column] for column, _, _ in QUESTIONS}
    #errors stops the prediction , warnings are just shown to the user
    def check_booking(b):
        """Training cleaning rules (invalid_row_mask) plus a real calendar date."""
        errors, warnings = [], []
        if b["Adults"] + b["Children"] + b["Babies"] == 0:
            errors.append("Add at least one guest (Adults + Children + Babies must be above 0).")
        if b["StaysInWeekendNights"] + b["StaysInWeekNights"] == 0:
            errors.append("The stay needs at least one night (weekend + week nights must be above 0).")
        month_num = SPEC["ArrivalDateMonth"][1].index(b["ArrivalDateMonth"]) + 1
        days = calendar.monthrange(b["ArrivalDateYear"], month_num)[1]
        if b["ArrivalDateDayOfMonth"] > days:
            errors.append(f"{b['ArrivalDateMonth']} {b['ArrivalDateYear']} has only {days} days.")
        if not b["Country"]:
            errors.append("Enter a country code, e.g. PRT.")
        if b["ArrivalDateYear"] > 2017:
            warnings.append("The models were trained on arrivals from July 2015 to August 2017; "
                            "later years are treated like 2017, so the ADR may be too low.")
        return errors, warnings


    errors, warnings = check_booking(booking)
    for message in warnings:
        st.warning(message)
    for message in errors:
        st.error(message)
    if errors:
        st.stop()

    with st.expander("Booking sent to the model"):
        st.json(booking)

    st.divider()
    live = st.toggle("Live prediction (update on every change)")
    if live or st.button("Predict", type="primary"):
        start = time.perf_counter()
        try:
            result = predict_booking(booking)
        except Exception as error:
            st.error(f"Prediction failed: {error}")
            st.stop()

        adr_col, prob_col, label_col = st.columns(3)
        adr_col.metric("Predicted ADR", f"{result['adr']:.2f}")
        prob_col.metric("Cancellation probability", f"{result['cancel_probability']:.0%}")
        label_col.metric("Prediction", "CANCELED" if result["will_cancel"] else "Not canceled")
        st.progress(result["cancel_probability"])
        elapsed_ms = (time.perf_counter() - start) * 1000
        st.caption(f"Prediction took {elapsed_ms:.0f} ms")