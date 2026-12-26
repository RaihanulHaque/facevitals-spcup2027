import numpy as np

from fv2.pulsenet import PulseNet


def clip(bpm, rng, n=450):
    t = np.arange(n) / 30
    x = 120 * (1 + 0.004 * np.sin(2 * np.pi * bpm / 60 * t + rng.uniform(0, 6))[:, None, None] * np.array([0.4, 1, 0.6]))
    x = np.repeat(x, 26, 1)
    x[:, 25] = 120
    return (x + rng.normal(0, 0.1, x.shape)).astype("float32")


def test_learns_and_reloads(tmp_path):
    rng = np.random.default_rng(0)
    rates = rng.uniform(50, 150, 40)
    train = [clip(b, rng) for b in rates]
    test = [clip(b, rng) for b in (60, 85, 110, 135)]
    m = PulseNet(steps=120, batch=16).fit(train, rates)
    est = m.predict(test)
    assert np.abs(est - [60, 85, 110, 135]).mean() < 8
    m.save(tmp_path)
    np.testing.assert_allclose(PulseNet.load(tmp_path).predict(test), est, atol=0.05)
    brighter = [v * 0.5 for v in test]  # average skin brightness must not change the answer
    np.testing.assert_allclose(m.predict(brighter), est, atol=0.1)
