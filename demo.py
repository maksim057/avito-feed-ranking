"""Сравнение ранжирования на искусственных лентах без обучения исходных моделей."""
import numpy as np
from ranking import scale, mix, metric


def run():
    rng = np.random.default_rng(42)
    size = rng.integers(8, 25, size=600)
    signal = rng.normal(size=size.sum())
    clicks = (signal + rng.normal(size=size.sum()) > 1.4).astype(int)
    scores = [scale(signal + rng.normal(scale=s, size=size.sum()), size) for s in (1, 1.3, 1.7)]
    original = metric(clicks, scores[0], size)
    ensemble = metric(clicks, mix(scores, (.01, .01)), size)
    gain = ensemble-original
    resampled = rng.choice(gain, size=(2000, len(gain)), replace=True).mean(axis=1)
    lo, hi = np.quantile(resampled, [.025,.975])
    assert np.allclose(mix(scores, (0,0)), scores[0])
    assert np.all((ensemble >= 0) & (ensemble <= 1+1e-10))
    assert np.allclose(metric(np.array([1,0]),np.array([.8,.4]),np.array([2])), 1)
    print(f"Искусственных лент в проверке {len(size)}")
    print(f"NDCG исходной модели и ансамбля {original.mean():.6f} -> {ensemble.mean():.6f}")
    print(f"Парная разница {gain.mean():.6f}, 95%-й интервал [{lo:.6f}, {hi:.6f}]")


if __name__ == "__main__":
    run()
