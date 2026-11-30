import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from pathlib import Path


def build_fuzzy_system():
    # Universes of discourse calibrated to walkthrough video metrics
    sharpness = ctrl.Antecedent(np.arange(0, 161, 1), "sharpness")
    exposure = ctrl.Antecedent(np.arange(0, 0.71, 0.01), "exposure")
    motion = ctrl.Antecedent(np.arange(0, 20.1, 0.1), "motion")
    risk = ctrl.Consequent(np.arange(0, 101, 1), "risk")

    # Membership functions
    sharpness["low"] = fuzz.trapmf(sharpness.universe, [0, 0, 12, 30])
    sharpness["medium"] = fuzz.trimf(sharpness.universe, [18, 45, 75])
    sharpness["high"] = fuzz.trapmf(sharpness.universe, [60, 85, 160, 160])

    exposure["good"] = fuzz.trapmf(exposure.universe, [0, 0, 0.08, 0.16])
    exposure["moderate"] = fuzz.trimf(exposure.universe, [0.10, 0.22, 0.35])
    exposure["poor"] = fuzz.trapmf(exposure.universe, [0.28, 0.40, 0.70, 0.70])

    motion["slow"] = fuzz.trapmf(motion.universe, [0, 0, 1.8, 3.2])
    motion["moderate"] = fuzz.trimf(motion.universe, [2.2, 4.2, 6.5])
    motion["fast"] = fuzz.trapmf(motion.universe, [5.0, 7.5, 20.0, 20.0])

    risk["low"] = fuzz.trapmf(risk.universe, [0, 0, 25, 40])
    risk["medium"] = fuzz.trimf(risk.universe, [30, 50, 70])
    risk["high"] = fuzz.trapmf(risk.universe, [60, 75, 100, 100])

    # Fuzzy rules (Mamdani inference)
    rules = [
        ctrl.Rule(sharpness["low"] & motion["fast"], risk["high"]),
        ctrl.Rule(sharpness["low"] & exposure["poor"], risk["high"]),
        ctrl.Rule(sharpness["low"], risk["high"]),
        ctrl.Rule(motion["fast"], risk["high"]),
        ctrl.Rule(exposure["poor"], risk["high"]),
        ctrl.Rule(sharpness["medium"] & motion["moderate"], risk["medium"]),
        ctrl.Rule(sharpness["medium"] & exposure["moderate"], risk["medium"]),
        ctrl.Rule(motion["moderate"] & exposure["good"], risk["medium"]),
        ctrl.Rule(exposure["moderate"] & sharpness["high"], risk["medium"]),
        ctrl.Rule(sharpness["high"] & exposure["good"] & motion["slow"], risk["low"]),
        ctrl.Rule(sharpness["medium"] & exposure["good"] & motion["slow"], risk["low"]),
    ]

    system = ctrl.ControlSystem(rules)
    return system, sharpness, exposure, motion


def explain_frame(s_val: float, e_val: float, m_val: float, risk_score: float) -> tuple[str, str]:
    """Return human-readable explanation and capture recommendation."""
    reasons = []
    actions = []

    if s_val < 20:
        reasons.append(f"severe blur/low texture (sharpness={s_val:.1f})")
        actions.append("hold camera steady and ensure textured surfaces are in view")
    elif s_val < 45:
        reasons.append(f"moderate blur (sharpness={s_val:.1f})")

    if m_val > 6.0:
        reasons.append(f"fast camera movement (flow={m_val:.1f}px)")
        actions.append("slow down walking/panning speed")
    elif m_val > 3.5:
        reasons.append(f"elevated motion (flow={m_val:.1f}px)")

    if e_val > 0.30:
        reasons.append(f"poor lighting/exposure (err={e_val:.2f})")
        actions.append("add lighting or avoid pointing at bright glare")
    elif e_val > 0.16:
        reasons.append(f"uneven exposure (err={e_val:.2f})")

    if risk_score >= 66:
        status = "RED (Recapture)"
    elif risk_score >= 36:
        status = "AMBER (Review)"
    else:
        status = "GREEN (Good)"

    if not reasons:
        return status, "Good capture quality — no action needed."

    action_text = "; ".join(actions) if actions else "review segment before leaving site"
    return status, f"Detected {', '.join(reasons)} -> {action_text}."


def run_fuzzy_assessment(input_csv: str, output_csv: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    system, _, _, _ = build_fuzzy_system()
    sim = ctrl.ControlSystemSimulation(system)

    risks, statuses, explanations = [], [], []

    for _, row in df.iterrows():
        s_val = float(np.clip(row["sharpness"], 0, 160))
        e_val = float(np.clip(row["exposure_error"], 0, 0.70))
        m_val = float(np.clip(row["motion_mag"], 0, 20.0))

        sim.input["sharpness"] = s_val
        sim.input["exposure"] = e_val
        sim.input["motion"] = m_val

        try:
            sim.compute()
            r_score = float(sim.output["risk"])
        except Exception:
            r_score = 50.0

        status, explanation = explain_frame(s_val, e_val, m_val, r_score)
        risks.append(round(r_score, 2))
        statuses.append(status)
        explanations.append(explanation)

    df["capture_risk"] = risks
    df["status"] = statuses
    df["explanation"] = explanations

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"Saved fuzzy risk assessment -> {output_csv}\n")
    print("Status Breakdown:")
    print(df["status"].value_counts())
    print("\nSample Red Frame Warnings:")
    reds = df[df["status"].str.startswith("RED")][["time_sec", "capture_risk", "inlier_count", "explanation"]].head(3)
    print(reds.to_string(index=False))
    return df


if __name__ == "__main__":
    run_fuzzy_assessment("outputs/frame_metrics.csv", "outputs/frame_risks.csv")