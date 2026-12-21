import pytest
from zerkalo.snr import analyze_signal, SignalReport

def test_snr_strong_signal():
    # Control: very stable at 0.4
    controls = [
        {"support": 0.40, "segment_metrics": {"A": {"support": 0.40}}},
        {"support": 0.41, "segment_metrics": {"A": {"support": 0.41}}},
        {"support": 0.39, "segment_metrics": {"A": {"support": 0.39}}},
    ]
    # Treatment: clear shift to 0.6
    treatments = [
        {"support": 0.60, "segment_metrics": {"A": {"support": 0.60}}},
        {"support": 0.61, "segment_metrics": {"A": {"support": 0.61}}},
    ]
    
    report = analyze_signal(controls, treatments)
    
    assert report.overall.verdict == "STRONG_SIGNAL"
    assert report.overall.snr > 5.0
    assert report.overall.delta > 0.15
    assert "A" in report.segments
    assert report.segments["A"].verdict == "STRONG_SIGNAL"

def test_snr_noise():
    # Control: high variance around 0.5
    controls = [
        {"support": 0.40},
        {"support": 0.60},
        {"support": 0.50},
    ]
    # Treatment: slightly higher but within noise floor
    treatments = [
        {"support": 0.55},
        {"support": 0.52},
    ]
    
    report = analyze_signal(controls, treatments)
    
    # Mean control: 0.5, StdDev: 0.1
    # Mean treatment: 0.535, Delta: 0.035
    # SNR: 0.35 (< 1.0)
    assert report.overall.verdict == "NOISE"
    assert report.overall.snr < 1.0

def test_snr_insufficient_data():
    controls = [{"support": 0.5}] # Only 1 run
    treatments = [{"support": 0.6}]
    
    report = analyze_signal(controls, treatments)
    assert report.overall.verdict == "INSUFFICIENT_DATA"

def test_snr_segment_divergence():
    # Overall might be noise, but one segment might have a strong signal
    controls = [
        {
            "support": 0.5,
            "segment_metrics": {
                "Stable": {"support": 0.5},
                "Reactive": {"support": 0.2}
            }
        },
        {
            "support": 0.5,
            "segment_metrics": {
                "Stable": {"support": 0.5},
                "Reactive": {"support": 0.22}
            }
        }
    ]
    treatments = [
        {
            "support": 0.55,
            "segment_metrics": {
                "Stable": {"support": 0.51},
                "Reactive": {"support": 0.8}
            }
        },
        {
            "support": 0.54,
            "segment_metrics": {
                "Stable": {"support": 0.49},
                "Reactive": {"support": 0.82}
            }
        }
    ]
    
    report = analyze_signal(controls, treatments)
    
    assert report.segments["Stable"].verdict == "NOISE"
    assert report.segments["Reactive"].verdict == "STRONG_SIGNAL"
    assert report.segments["Reactive"].delta > 0.5

def test_snr_zero_variance_control():
    # If control is perfectly identical (rare but possible in some mock setups)
    controls = [
        {"support": 0.5},
        {"support": 0.5},
    ]
    treatments = [
        {"support": 0.6},
        {"support": 0.6},
    ]
    
    report = analyze_signal(controls, treatments)
    assert report.overall.snr == 10.0 # Our constant for zero-variance delta
    assert report.overall.verdict == "STRONG_SIGNAL"
