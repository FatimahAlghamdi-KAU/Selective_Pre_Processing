# ============================================================
# ONE COMPLETE RUNNABLE BLOCK (FIXED create_corrupted_dataset + EARLY WARNING)
# - Fixes your crash: corrupt ONLY numeric columns (no astype(float) on strings)
# - Fixes Early-Warning: horizon-based actual events + near-bound zone
# - End-to-end: create/load clean -> inject events -> corrupt -> process -> evaluate -> plot
# ============================================================

import pandas as pd
import numpy as np
from scipy import stats
from scipy.interpolate import interp1d
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# If you haven't installed filterpy, do it once then restart runtime:
# !pip install filterpy
from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise


# ---------------------------
# OPTIONAL: inject clinical episodes into CLEAN data
# (Makes early warning measurable)
# ---------------------------
def inject_events(clean_df, seed=7):
    np.random.seed(seed)
    df = clean_df.copy()

    # Ensure these columns exist before editing
    starts = [200, 500, 800]
    for start in starts:
        end = min(start + 25, len(df) - 1)
        L = end - start + 1

        if 'systolic_bp' in df.columns:
            df.loc[start:end, 'systolic_bp'] = df.loc[start:end, 'systolic_bp'].values - np.linspace(0, 40, L)

        if 'blood_oxygen_level' in df.columns:
            df.loc[start:end, 'blood_oxygen_level'] = df.loc[start:end, 'blood_oxygen_level'].values - np.linspace(0, 7, L)

        if 'heart_rate' in df.columns:
            df.loc[start:end, 'heart_rate'] = df.loc[start:end, 'heart_rate'].values - np.linspace(0, 25, L)

    return df


# ---------------------------
# FIXED corruption generator (numeric-only)
# ---------------------------
def create_corrupted_dataset(clean_df, corruption_rate=0.20, seed=42):
    corrupted_data = clean_df.copy()
    np.random.seed(seed)

    # ONLY numeric columns (prevents astype(float) crash)
    numeric_cols = clean_df.select_dtypes(include=[np.number]).columns.tolist()

    for col in numeric_cols:
        x = pd.to_numeric(clean_df[col], errors='coerce').values.astype(float)
        n = len(x)
        k = int(n * corruption_rate)
        if k <= 0:
            continue

        idxs = np.random.choice(n, k, replace=False)

        mu = np.nanmean(x)
        sd = np.nanstd(x) + 1e-6

        for idx in idxs:
            typ = np.random.choice(['missing', 'outlier', 'spike'], p=[0.3, 0.4, 0.3])

            if typ == 'missing':
                corrupted_data.loc[idx, col] = np.nan
            elif typ == 'outlier':
                factor = np.random.choice([10, -10, 20, -20])
                corrupted_data.loc[idx, col] = mu + factor * sd
            else:
                spike = np.random.choice([5, -5]) * sd
                corrupted_data.loc[idx, col] = x[idx] + spike

    return corrupted_data


# ============================================================
# AdaptiveWBANProcessor (EARLY WARNING fixed)
# ============================================================
class AdaptiveWBANProcessor:
    def __init__(
        self,
        delta_t=1,
        T_gap=3,
        delta=2,
        window_length=30,
        stride=10,
        risk_threshold=0.60,
        risk_sigma=1.5,
        ew_horizon=5,
        near_bound_frac=0.10,
        risk_threshold_low=0.50,
        clinical_bounds=None,
        signal_configs=None
    ):
        self.delta_t = delta_t
        self.T_gap = T_gap
        self.delta = delta
        self.window_length = window_length
        self.stride = stride

        self.risk_threshold = risk_threshold
        self.risk_sigma = risk_sigma

        self.ew_horizon = ew_horizon
        self.near_bound_frac = near_bound_frac
        self.risk_threshold_low = risk_threshold_low

        self.clinical_bounds = clinical_bounds or {
            'heart_rate': (50, 120),
            'systolic_bp': (90, 140),
            'diastolic_bp': (60, 90),
            'respiratory_rate': (10, 24),
            'blood_oxygen_level': (92, 100),
            'body_temperature': (97.0, 100.4),
            'blood_glucose': (70, 180),
            'ecg_score': (0.7, 1.3)
        }

        self.signal_configs = signal_configs or {
            'default': {'iqr_multiplier': 5.0, 'local_spike_std_mult': 4.0},
            'systolic_bp': {'iqr_multiplier': 6.5, 'local_spike_std_mult': 5.0},
        }

    def _cfg(self, signal_name):
        cfg = self.signal_configs.get('default', {}).copy()
        cfg.update(self.signal_configs.get(signal_name, {}))
        return cfg

    # ----- Missing data -----
    def detect_missing_gaps(self, signal):
        missing_mask = np.isnan(signal)
        gaps, in_gap, gap_start = [], False, 0
        for i, is_missing in enumerate(missing_mask):
            if is_missing and not in_gap:
                gap_start, in_gap = i, True
            elif (not is_missing) and in_gap:
                gaps.append((gap_start, i - 1))
                in_gap = False
        if in_gap:
            gaps.append((gap_start, len(signal) - 1))
        return gaps

    def handle_missing_data(self, signal):
        signal_imputed = signal.copy()
        low_confidence_mask = np.zeros_like(signal, dtype=bool)

        gaps = self.detect_missing_gaps(signal)
        for gap_start, gap_end in gaps:
            gap_length = gap_end - gap_start + 1

            if gap_length <= self.T_gap:
                valid_indices = ~np.isnan(signal)
                if np.sum(valid_indices) > 1:
                    valid_positions = np.where(valid_indices)[0]
                    valid_values = signal[valid_indices]
                    interp_func = interp1d(
                        valid_positions, valid_values,
                        kind='linear', bounds_error=False,
                        fill_value='extrapolate'
                    )
                    signal_imputed[gap_start:gap_end + 1] = interp_func(np.arange(gap_start, gap_end + 1))
            else:
                if gap_start > 0:
                    signal_imputed[gap_start:gap_end + 1] = signal_imputed[gap_start - 1]
                elif gap_end < len(signal) - 1:
                    signal_imputed[gap_start:gap_end + 1] = signal_imputed[gap_end + 1]
                else:
                    signal_imputed[gap_start:gap_end + 1] = np.nanmean(signal)
                low_confidence_mask[gap_start:gap_end + 1] = True

        return signal_imputed, low_confidence_mask

    # ----- Outliers -----
    def robust_outlier_detection(self, signal, signal_name='default'):
        cfg = self._cfg(signal_name)
        clean = signal[~np.isnan(signal)]
        if len(clean) < 10:
            return np.zeros_like(signal, dtype=bool)

        Q1 = np.percentile(clean, 25)
        Q3 = np.percentile(clean, 75)
        IQR = Q3 - Q1

        lower = Q1 - cfg['iqr_multiplier'] * IQR
        upper = Q3 + cfg['iqr_multiplier'] * IQR

        outliers = (signal < lower) | (signal > upper) | np.isnan(signal)

        # spike check
        if len(signal) > 3:
            w = min(7, max(3, len(signal)//4))
            rm = pd.Series(signal).rolling(window=w, center=True, min_periods=1).median().bfill().ffill()
            thr = np.nanstd(clean) * cfg['local_spike_std_mult']
            outliers |= (np.abs(signal - rm.values) > thr)

        return outliers

    def corruption_detection_and_gating(self, signal, signal_name='default'):
        affected = self.robust_outlier_detection(signal, signal_name=signal_name)
        gate = affected.copy()
        idxs = np.where(affected)[0]
        for idx in idxs:
            s = max(0, idx - self.delta)
            e = min(len(gate), idx + self.delta + 1)
            gate[s:e] = True
        return gate, affected

    # ----- Kalman (2D) -----
    def setup_kalman_filter(self, signal):
        kf = KalmanFilter(dim_x=2, dim_z=1)
        kf.F = np.array([[1., self.delta_t],
                         [0., 1.]])
        kf.H = np.array([[1., 0.]])

        var = float(np.nanvar(signal))
        var = max(var, 1e-3)

        process_noise = min(var * 0.01, 1.0)
        kf.Q = Q_discrete_white_noise(dim=2, dt=self.delta_t, var=process_noise)

        meas_noise = min(var * 0.1, 10.0)
        kf.R = np.array([[meas_noise]])

        init = np.nanmean(signal[:10]) if len(signal) > 10 else np.nanmean(signal)
        if np.isnan(init):
            init = 0.0
        kf.x = np.array([[init], [0.]])
        kf.P = np.eye(2) * var * 0.1
        return kf

    def adaptive_kalman_filtering(self, signal, gate):
        kf = self.setup_kalman_filter(signal)
        out = signal.copy()
        for t in range(len(signal)):
            kf.predict()
            if not np.isnan(signal[t]):
                kf.update(signal[t])
                if gate[t]:
                    out[t] = kf.x[0, 0]
            elif gate[t]:
                out[t] = kf.x[0, 0]
        return out

    # ----- Conservative smoothing -----
    def conservative_rts_smoothing(self, signal, gate, affected):
        out = signal.copy()
        for i in range(len(signal)):
            if gate[i] and affected[i]:
                start = max(0, i - 1)
                end = min(len(signal), i + 2)
                w = signal[start:end]
                v = w[~np.isnan(w)]
                if len(v) >= 2:
                    out[i] = np.median(v)
        return out

    def adaptive_signal_construction(self, raw_signal, processed_signal, affected):
        out = raw_signal.copy()
        out[affected] = processed_signal[affected]
        return out

    # ----- ARIMA -----
    def arima_forecasting(self, signal, order=(1, 1, 1)):
        try:
            clean = signal[~np.isnan(signal)]
            if len(clean) < 10:
                return float(np.nanmean(signal[-5:]) if len(signal) > 0 else 0.0)
            recent = clean[-min(100, len(clean)):]
            model = ARIMA(recent, order=order)
            fitted = model.fit()
            fc = fitted.forecast(steps=1)
            return float(fc[0])
        except Exception:
            return float(np.nanmean(signal[-5:]) if len(signal) > 0 else 0.0)

    # ----- Risk score -----
    def compute_risk_score(self, signal_name, forecast, window_data):
        w = window_data[~np.isnan(window_data)]
        if len(w) < 5:
            return 0.5

        L, U = self.clinical_bounds.get(signal_name, (-np.inf, np.inf))
        span = (U - L) + 1e-6
        near_L = L + self.near_bound_frac * span
        near_U = U - self.near_bound_frac * span

        last = w[-1]
        dev = 0.0
        if last < L:
            dev = 1.0
        elif last > U:
            dev = 1.0
        elif (last < near_L) or (last > near_U):
            dev = 0.5

        K = min(15, len(w))
        y = w[-K:]
        x = np.arange(K)
        slope = np.polyfit(x, y, 1)[0]
        slope_norm = abs(slope) / (np.std(y) + 1e-6)
        slope_part = min(slope_norm, 2.0) / 2.0

        f = forecast if not np.isnan(forecast) else last
        if (f < L) or (f > U):
            f_part = 1.0
        elif (f < near_L) or (f > near_U):
            f_part = 0.7
        else:
            f_part = 0.0

        risk = 0.35 * dev + 0.35 * slope_part + 0.30 * f_part
        return float(np.clip(risk, 0.0, 1.0))

    # ----- EARLY WARNING labels -----
    def compute_early_warning_labels(self, signal_name, window_truth, next_values, forecast):
        L, U = self.clinical_bounds.get(signal_name, (-np.inf, np.inf))
        span = (U - L) + 1e-6
        near_L = L + self.near_bound_frac * span
        near_U = U - self.near_bound_frac * span

        actual_risk = False
        if len(next_values) > 0:
            cross = np.any((next_values < L) | (next_values > U))
            near = np.any((next_values < near_L) | (next_values > near_U))
            actual_risk = bool(cross or near)

        risk_score = self.compute_risk_score(signal_name, forecast, window_truth)
        forecast_near = False
        if not np.isnan(forecast):
            forecast_near = (forecast < near_L) or (forecast > near_U) or (forecast < L) or (forecast > U)

        predicted_risk = bool((risk_score > self.risk_threshold_low) or forecast_near)
        return actual_risk, predicted_risk, risk_score

    # ----- Full pipeline -----
    def process_signal(self, signal, signal_name='default'):
        imputed, low_conf = self.handle_missing_data(signal)
        gate, affected = self.corruption_detection_and_gating(imputed, signal_name=signal_name)
        kf = self.adaptive_kalman_filtering(imputed, gate)
        rts = self.conservative_rts_smoothing(kf, gate, affected)
        final_signal = self.adaptive_signal_construction(imputed, rts, affected)
        forecast = self.arima_forecasting(final_signal)

        return {
            'step0_corrupted': signal.copy(),
            'step1_imputed': imputed,
            'step3_kalman': kf,
            'step4_rts': rts,
            'step5_adaptive': final_signal,
            'final_signal': final_signal,
            'forecast': forecast,
            'gate': gate,
            'affected_samples': affected,
            'low_confidence': low_conf
        }


# ============================================================
# Evaluator
# ============================================================
class WBANEvaluator:
    def __init__(self, processor):
        self.processor = processor

    def evaluate_mse_performance(self, corrupted_df, clean_df, vital_signs):
        results = {}
        for v in vital_signs:
            cor = pd.to_numeric(corrupted_df[v], errors='coerce').values.astype(float)
            tru = pd.to_numeric(clean_df[v], errors='coerce').values.astype(float)
            n = min(len(cor), len(tru))
            cor, tru = cor[:n], tru[:n]

            proc = self.processor.process_signal(cor, signal_name=v)

            stage_mses = {}
            for key, name in [
                ('step0_corrupted', 'Original Corrupted'),
                ('step1_imputed', 'After Missing Data Handling'),
                ('step3_kalman', 'After Kalman Filtering'),
                ('step4_rts', 'After RTS Smoothing'),
                ('step5_adaptive', 'After Adaptive Construction')
            ]:
                s = proc[key][:n]
                mask = ~np.isnan(tru) & ~np.isnan(s)
                stage_mses[name] = mean_squared_error(tru[mask], s[mask]) if np.sum(mask) > 0 else np.nan
            results[v] = stage_mses
        return results

    def evaluate_arima_performance(self, corrupted_df, clean_df, vital_signs):
        results = {}
        for vital_sign in vital_signs:
            print(f"ARIMA evaluation for {vital_sign}...")

            cor = pd.to_numeric(corrupted_df[vital_sign], errors='coerce').values.astype(float)
            tru = pd.to_numeric(clean_df[vital_sign], errors='coerce').values.astype(float)

            min_len = min(len(cor), len(tru))
            cor = cor[:min_len]
            tru = tru[:min_len]

            W = self.processor.window_length
            S = self.processor.stride
            H = self.processor.ew_horizon

            maes, dirs, slopes = [], [], []
            risk_errs, ew_flags = [], []
            actual_flags, pred_flags = [], []

            for start in range(0, min_len - W - 1, S):
                end = start + W
                idx = end
                if idx >= min_len:
                    break

                w_cor = cor[start:end]
                w_true = tru[start:end]
                w_clean = w_true[~np.isnan(w_true)]
                if len(w_clean) < max(5, W // 3):
                    continue

                proc = self.processor.process_signal(w_cor, signal_name=vital_sign)
                forecast = proc['forecast']
                actual_next = tru[idx]
                if np.isnan(actual_next) or np.isnan(forecast):
                    continue

                maes.append(abs(forecast - actual_next))

                last_true = w_clean[-1]
                dirs.append((actual_next > last_true) == (forecast > last_true))

                # TRUE slope error
                K = min(15, len(w_clean))
                y = w_clean[-K:]
                x = np.arange(K)
                actual_slope = np.polyfit(x, y, 1)[0]
                predicted_slope = (forecast - last_true) / 1.0
                slopes.append(abs(actual_slope - predicted_slope))

                next_vals = tru[idx:min(idx + H, min_len)]
                next_vals = next_vals[~np.isnan(next_vals)]

                actual_risk, predicted_risk, _ = self.processor.compute_early_warning_labels(
                    vital_sign, w_true, next_vals, forecast
                )

                actual_flags.append(int(actual_risk))
                pred_flags.append(int(predicted_risk))

                risk_errs.append(abs(int(actual_risk) - int(predicted_risk)))
                ew_flags.append(int(predicted_risk and actual_risk))

            results[vital_sign] = {
                'Window-MAE': float(np.mean(maes)) if maes else np.nan,
                'Directional Accuracy': float(np.mean(dirs)) if dirs else np.nan,
                'Slope Error': float(np.mean(slopes)) if slopes else np.nan,
                'Risk Error': float(np.mean(risk_errs)) if risk_errs else np.nan,
                'Early-Warning Rate': float(np.mean(ew_flags)) if ew_flags else np.nan,
                'Actual Event Rate': float(np.mean(actual_flags)) if actual_flags else np.nan,
                'Predicted Event Rate': float(np.mean(pred_flags)) if pred_flags else np.nan,
                'n_windows': int(len(maes))
            }

        return results


# ============================================================
# MAIN RUN
# ============================================================
def main():
    print("=== WBAN Pipeline (Numeric-only corruption + Early Warning fixed) ===\n")

    # Load or create synthetic dataset
    try:
        clean_df = pd.read_csv('health_vitals_dataset.csv')
        print("✓ Loaded: health_vitals_dataset.csv")
    except FileNotFoundError:
        print("Creating synthetic clean dataset...")
        np.random.seed(42)
        n = 1000
        t = pd.date_range('2023-01-01', periods=n, freq='1min')

        hr = 70 + 10*np.sin(np.linspace(0, 4*np.pi, n)) + np.random.normal(0, 5, n)
        sbp = 120 + 5*np.sin(np.linspace(0, 2*np.pi, n)) + np.random.normal(0, 8, n)
        dbp = 80 + 3*np.sin(np.linspace(0, 2*np.pi, n)) + np.random.normal(0, 5, n)
        rr = 16 + 2*np.sin(np.linspace(0, 3*np.pi, n)) + np.random.normal(0, 2, n)
        spo2 = 98 + np.random.normal(0, 1, n)
        temp = 98.6 + np.random.normal(0, 0.5, n)
        glu = 90 + 10*np.sin(np.linspace(0, 6*np.pi, n)) + np.random.normal(0, 15, n)
        ecg = 1.0 + 0.2*np.sin(np.linspace(0, 8*np.pi, n)) + np.random.normal(0, 0.1, n)

        clean_df = pd.DataFrame({
            'timestamp': t,
            'heart_rate': np.clip(hr, 40, 200),
            'systolic_bp': np.clip(sbp, 80, 200),
            'diastolic_bp': np.clip(dbp, 50, 120),
            'respiratory_rate': np.clip(rr, 8, 30),
            'blood_oxygen_level': np.clip(spo2, 85, 100),
            'body_temperature': np.clip(temp, 95, 105),
            'blood_glucose': np.clip(glu, 50, 200),
            'ecg_score': np.clip(ecg, 0.5, 2.0),
        })
        clean_df.to_csv('health_vitals_dataset.csv', index=False)
        print("✓ Created: health_vitals_dataset.csv")

    # Inject episodes for early-warning evaluation (recommended)
    clean_df = inject_events(clean_df)

    # Create corrupted dataset (numeric-only)
    corrupted_df = create_corrupted_dataset(clean_df, corruption_rate=0.20)
    corrupted_df.to_csv('health_vitals_dataset_corrupted_numeric_only.csv', index=False)
    print("✓ Created: health_vitals_dataset_corrupted_numeric_only.csv")

    vital_signs = [c for c in clean_df.select_dtypes(include=[np.number]).columns.tolist()]

    processor = AdaptiveWBANProcessor(
        delta_t=1,
        T_gap=3,
        delta=2,
        window_length=30,
        stride=10,
        ew_horizon=5,
        near_bound_frac=0.10,
        risk_threshold_low=0.50
    )
    evaluator = WBANEvaluator(processor)

    # MSE
    print("\n" + "="*70)
    print("1) MSE PERFORMANCE")
    print("="*70)
    mse_results = evaluator.evaluate_mse_performance(corrupted_df, clean_df, vital_signs)
    mse_df = pd.DataFrame(mse_results).T
    print(mse_df.round(4))
    mse_df.to_csv('results_mse_ew_fixed.csv')

    # Improvement summary
    print("\nMSE Improvement (%):")
    for v in vital_signs:
        o = mse_results[v]['Original Corrupted']
        f = mse_results[v]['After Adaptive Construction']
        if o and not np.isnan(o) and not np.isnan(f) and o > 0:
            imp = (o - f) / o * 100
            print(f"  {v}: {imp:.1f}%")

    # ARIMA + Early warning
    print("\n" + "="*70)
    print("2) ARIMA + EARLY WARNING (FIXED)")
    print("="*70)
    arima_results = evaluator.evaluate_arima_performance(corrupted_df, clean_df, vital_signs)
    arima_df = pd.DataFrame(arima_results).T
    print(arima_df.round(4))
    arima_df.to_csv('results_arima_early_warning_fixed.csv')

    # Plot example
    ex = 'systolic_bp' if 'systolic_bp' in vital_signs else vital_signs[0]
    n_show = 250
    x_clean = pd.to_numeric(clean_df[ex], errors='coerce').values[:n_show]
    x_cor = pd.to_numeric(corrupted_df[ex], errors='coerce').values[:n_show]
    proc = processor.process_signal(x_cor, signal_name=ex)

    plt.figure(figsize=(13, 4))
    plt.plot(x_clean, label='Ground Truth', linewidth=2)
    plt.plot(x_cor, label='Corrupted', alpha=0.7)
    plt.plot(proc['final_signal'], label='Processed', linewidth=1.5)
    plt.title(f'Example Signal Processing: {ex} (EW fixed)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('example_plot_ew_fixed.png', dpi=200)
    plt.show()

    print("\nSaved files:")
    print(" - health_vitals_dataset_corrupted_numeric_only.csv")
    print(" - results_mse_ew_fixed.csv")
    print(" - results_arima_early_warning_fixed.csv")
    print(" - example_plot_ew_fixed.png")


if __name__ == "__main__":
    main()
