FEATURES = [
    "Return1",
    "Return5",
    "Return20",
    "RPD10",
    "Volatility20",
    "RelativeVolume",
    "RSI14"
]

class FeatureNormalizer:

    def __init__(self, clip_value=5.0):

        self.clip_value = clip_value
        self.mean = None
        self.std = None

    def fit(self, data):

        values = data[FEATURES]

        self.mean = values.mean()
        self.std = values.std(ddof=0)

        # Prevent division by zero.
        self.std = self.std.replace(0, 1.0)

    def transform(self, data):

        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer has not been fitted")

        result = data.copy()

        normalized = (result[FEATURES] - self.mean) / self.std
        normalized = normalized.clip(-self.clip_value, self.clip_value)

        result[FEATURES] = normalized
        return result