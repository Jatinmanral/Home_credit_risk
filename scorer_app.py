
import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Applicant Risk Scorer", layout="centered")
HERE = os.path.dirname(os.path.abspath(__file__))

st.title("Applicant Risk Scorer")
st.caption("Enter an applicant's details to get an approximate risk tier. "
           "This is decision support, not a lending decision.")

try:
    m = joblib.load(os.path.join(HERE, "risk_model.joblib"))

    with st.form("applicant"):
        st.subheader("Applicant")
        c = st.columns(3)
        age = c[0].number_input("Age", 18, 80, 35)
        emp = c[1].number_input("Years employed", 0.0, 50.0, 5.0)
        income = c[2].number_input("Annual income", 0.0, 10_000_000.0, 150_000.0, step=10_000.0)

        c = st.columns(3)
        credit = c[0].number_input("Credit amount", 0.0, 10_000_000.0, 500_000.0, step=10_000.0)
        annuity = c[1].number_input("Annual repayment (annuity)", 0.0, 500_000.0, 25_000.0, step=1_000.0)
        edu = c[2].selectbox("Education", m["categories"]["Education"])

        c = st.columns(3)
        inc_t = c[0].selectbox("Income type", m["categories"]["Income Type"])
        con = c[1].selectbox("Contract type", m["categories"]["Contract Type"])
        fam = c[2].selectbox("Family status", m["categories"]["Family Status"])

        st.subheader("Credit history")
        st.caption("Tick the box if the applicant has no record of that type.")
        c = st.columns(2)
        no_inst = c[0].checkbox("No installment history")
        late = c[0].slider("Late payment rate (%)", 0, 100, 10, disabled=no_inst)
        no_cc = c[1].checkbox("No credit card")
        util = c[1].slider("Card utilisation (%)", 0, 150, 30, disabled=no_cc)

        c = st.columns(2)
        no_prev = c[0].checkbox("No previous applications")
        n_prev = c[0].number_input("Previous applications", 1, 50, 2, disabled=no_prev)
        n_ref = c[0].number_input("...of which refused", 0, 50, 0, disabled=no_prev)
        no_bur = c[1].checkbox("No bureau history")
        n_act = c[1].number_input("Active bureau credits", 0, 50, 1, disabled=no_bur)
        overdue = c[1].number_input("Max overdue days", 0, 3000, 0, disabled=no_bur)

        go = st.form_submit_button("Score applicant")

    if go:
        nan = np.nan
        row = {
            "Age": age, "Employment Years": emp, "Income": income,
            "Credit Amount": credit, "Annuity": annuity,
            "Late Payment Rate": nan if no_inst else late / 100,
            "Previous Applications": nan if no_prev else n_prev,
            "Previous Refusal Rate": nan if no_prev else min(n_ref, n_prev) / n_prev,
            "Active Bureau Credits": nan if no_bur else n_act,
            "Bureau Max Overdue Days": nan if no_bur else overdue,
            "Credit Card Utilisation": nan if no_cc else util / 100,
            "Education": edu, "Income Type": inc_t,
            "Contract Type": con, "Family Status": fam,
        }
        X = pd.DataFrame([row])[m["feats"]]
        for cname in m["feat_cat"]:
            X[cname] = pd.Categorical(X[cname], categories=m["categories"][cname])

        p = float(m["model"].predict_proba(X)[:, 1][0])
        tier = "High" if p > m["thr_high"] else "Medium" if p > m["thr_med"] else "Low"

        st.divider()
        c = st.columns(3)
        c[0].metric("Risk tier", tier)
        c[1].metric("Approx. default probability", f"{p:.1%}")
        c[2].metric("Portfolio average", f"{m['base_rate']:.1%}")

        msg = (f"Historically, {m['tier_rates'][tier]:.1%} of applicants in the "
               f"{tier} tier defaulted.")
        if tier == "High":
            st.error(msg)
        elif tier == "Medium":
            st.warning(msg)
        else:
            st.success(msg)

        contrib = m["model"].predict(X, pred_contrib=True)[0][:-1]
        s = pd.Series(contrib, index=m["feats"]).sort_values()
        st.write("**Main factors raising risk:** " +
                 (", ".join(s[s > 0].tail(3).index[::-1]) or "none"))
        st.write("**Main factors lowering risk:** " +
                 (", ".join(s[s < 0].head(3).index) or "none"))
        st.caption("Estimates come from historical data and are indicative only.")

except Exception as e:
    st.exception(e)
