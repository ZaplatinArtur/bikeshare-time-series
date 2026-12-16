"""Loading, validation and causal completion of hourly demand."""
from pathlib import Path

import numpy as np
import pandas as pd


def load_data(root: Path):
    raw = pd.read_csv(root / 'data' / 'hour.csv')
    daily = pd.read_csv(root / 'data' / 'day.csv', parse_dates=['dteday'])
    raw['timestamp'] = pd.to_datetime(raw['dteday']) + pd.to_timedelta(raw['hr'], unit='h')
    raw = raw.sort_values('timestamp').reset_index(drop=True)
    if raw.timestamp.duplicated().any():
        raise ValueError('Duplicate timestamps')
    if raw.isna().any().any() or not (raw.cnt == raw.casual + raw.registered).all():
        raise ValueError('Unexpected data quality issue')
    observed = raw.set_index('timestamp').cnt.astype(float).asfreq('h')
    missing = observed.isna()
    values = observed.to_numpy().copy()
    methods = {'неделя': 0, 'сутки': 0, 'предыдущий час': 0}
    for i in np.flatnonzero(missing.to_numpy()):
        for lag, name in [(168, 'неделя'), (24, 'сутки'), (1, 'предыдущий час')]:
            if i >= lag and np.isfinite(values[i-lag]):
                values[i] = values[i-lag]
                methods[name] += 1
                break
    if not np.isfinite(values).all():
        raise ValueError('Cannot fill initial history causally')
    y = pd.Series(values, index=observed.index, name='cnt')
    valid = observed.notna().to_numpy()
    assert (len(raw), len(daily), len(y), int(missing.sum())) == (17379, 731, 17544, 165)
    return raw, daily, observed, y, valid, missing, methods
