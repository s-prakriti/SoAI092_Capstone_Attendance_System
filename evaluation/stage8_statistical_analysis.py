import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, f1_score, roc_curve
from config.settings import CapstoneConfig
from core.database import EvaluationLog, SessionLocal


def generate_threshold_calibration_report(genuine_dists: np.ndarray, impostor_dists: np.ndarray):
    CapstoneConfig.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    for tau in CapstoneConfig.THRESHOLD_SWEEP_GRID:
        tp = int(np.sum(genuine_dists <= tau))
        fn = int(np.sum(genuine_dists > tau))
        fp = int(np.sum(impostor_dists <= tau))
        tn = int(np.sum(impostor_dists > tau))

        tar = (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0
        frr = (fn / (tp + fn) * 100.0) if (tp + fn) else 0.0
        far = (fp / (fp + tn) * 100.0) if (fp + tn) else 0.0
        acc = ((tp + tn) / (tp + tn + fp + fn) * 100.0) if (tp + tn + fp + fn) else 0.0

        y_true = np.concatenate([np.ones_like(genuine_dists), np.zeros_like(impostor_dists)])
        y_pred = np.concatenate([(genuine_dists <= tau).astype(int), (impostor_dists <= tau).astype(int)])
        f1 = f1_score(y_true, y_pred, zero_division=0) * 100.0

        records.append({
            "Threshold_Tau": tau,
            "TP": tp,
            "FN": fn,
            "FP": fp,
            "TN": tn,
            "TAR_%": round(tar, 2),
            "FRR_%": round(frr, 2),
            "FAR_%": round(far, 2),
            "Accuracy_%": round(acc, 2),
            "F1_Score_%": round(f1, 2),
        })

    df_sweep = pd.DataFrame(records)
    csv_path = CapstoneConfig.OUTPUT_DIR / "threshold_sweep_table.csv"
    df_sweep.to_csv(csv_path, index=False)

    # Plot TAR / FAR / Accuracy vs Threshold Tau
    plt.figure(figsize=(8, 5))
    plt.plot(df_sweep["Threshold_Tau"], df_sweep["TAR_%"], marker="o", linewidth=2, label="True Acceptance Rate (TAR %)")
    plt.plot(df_sweep["Threshold_Tau"], df_sweep["FAR_%"], marker="s", linewidth=2, label="False Acceptance Rate (FAR %)")
    plt.plot(df_sweep["Threshold_Tau"], df_sweep["Accuracy_%"], marker="^", linewidth=2, label="Overall Accuracy (%)")
    plt.axhline(95.0, color="green", linestyle="--", alpha=0.7, label="Target Accuracy (95%)")
    plt.axvline(CapstoneConfig.CALIBRATED_THRESHOLD_TAU, color="gray", linestyle=":", label=f"Selected tau = {CapstoneConfig.CALIBRATED_THRESHOLD_TAU}")
    plt.title("Stage 8 Threshold Calibration Sweep (1:1 FaceNet Euclidean Distance)")
    plt.xlabel("Euclidean Distance Threshold (tau)")
    plt.ylabel("Percentage (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(CapstoneConfig.OUTPUT_DIR / "roc_threshold_tradeoff.png", dpi=300)
    plt.close()

    return df_sweep


def export_live_stage8_telemetry():
    CapstoneConfig.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    db = SessionLocal()
    try:
        rows = db.query(EvaluationLog).all()
        if not rows:
            print("No records in evaluation_logs yet.")
            return

        df = pd.DataFrame([
            {
                "log_id": r.log_id,
                "test_case_id": r.test_case_id,
                "subject_type": r.actual_subject_type,
                "outcome_status": r.outcome_status,
                "euclidean_distance": r.euclidean_distance,
                "threshold_applied": r.threshold_applied,
                "detect_ms": r.detect_ms,
                "embed_ms": r.embed_ms,
                "db_ms": r.db_ms,
                "total_latency_ms": r.total_latency_ms,
            }
            for r in rows
        ])

        raw_csv = CapstoneConfig.OUTPUT_DIR / "stage8_raw_evaluation_logs.csv"
        df.to_csv(raw_csv, index=False)
        print(f"Exported {len(df)} evaluation log rows to {raw_csv}")

        # Run threshold sweep using recorded genuine vs impostor distances
        genuine = df[(df["subject_type"] == "genuine_enrolled") & (df["euclidean_distance"].notna()) & (df["test_case_id"] != "TC-01")]["euclidean_distance"].to_numpy()
        impostor = df[(df["subject_type"].isin(["unregistered_stranger", "cross_account_proxy"])) & (df["euclidean_distance"].notna())]["euclidean_distance"].to_numpy()

        if len(genuine) > 0 and len(impostor) > 0:
            sweep_df = generate_threshold_calibration_report(genuine, impostor)
            print("\n=== THRESHOLD CALIBRATION SWEEP (0.35 to 0.65) ===")
            print(sweep_df.to_string(index=False))

        # Latency distribution report
        lat_df = df[df["test_case_id"].isin(["TC-02", "TC-03", "TC-04", "TC-07"])]
        if not lat_df.empty:
            lat = lat_df["total_latency_ms"]
            print("\n=== END-TO-END CHECK-IN LATENCY SUMMARY (ms) ===")
            print(
                f"N={len(lat)} | Mean={lat.mean():.1f} ms | Median={lat.median():.1f} ms | "
                f"Std={lat.std():.1f} ms | P95={np.percentile(lat, 95):.1f} ms"
            )
    finally:
        db.close()


if __name__ == "__main__":
    export_live_stage8_telemetry()