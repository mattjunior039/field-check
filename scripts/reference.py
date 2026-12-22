"""Python side of the checks.
  reference.py --fixture tests/lr.json   small scikit-learn answer key for the classifier test
"""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=20, max_iter=5000, tol=1e-8))


def fixture(path):
    r = np.random.default_rng(0)
    centres, scale = r.normal(0, 1, (3, 12)), 10 ** r.uniform(-2, 2, 12)  # columns differ hugely in size
    def draw(counts):
        y = np.repeat(np.arange(3), counts)
        return ((centres[y] + r.normal(0, 1.6, (len(y), 12))) * scale).round(6), y
    x, y = draw([60, 30, 12]); xt, yt = draw([100, 100, 100])
    m = classifier().fit(x, y)
    print('scikit-learn accuracy', (m.predict(xt) == yt).mean())
    json.dump(dict(xTrain=x.tolist(), yTrain=y.tolist(), xTest=xt.tolist(), sklearn=m.predict(xt).tolist()), open(path, 'w'))


if __name__ == '__main__':
    if sys.argv[1] == '--fixture': fixture(sys.argv[2])
