"""Archive checks require no neural runtime or network access."""
import base64
import csv
import json
import shutil

import numpy as np
import pytest

from .report import DEFAULT, report, paired


def test_archive():
    report(DEFAULT,check=True)
    train = json.loads((DEFAULT/'training.json').read_text())
    assert train['best_epoch'] == np.argmin(train['validation'])+1
    assert train['seed'] == 1553 and len(train['validation']) == 100
    rows = paired(DEFAULT)
    assert rows[:74,0].sum() == 1050
    assert rows[74:,0].sum() == 169
    assert rows[-1,0] == 32


@pytest.mark.parametrize('key', ['start', 'events', 'auto_scale', 'auto_online', 'auto_exposure'])
def test_bad_alignment_or_update_rejected(tmp_path,key):
    with (DEFAULT/'blocks.csv').open() as h:
        rows = list(csv.DictReader(h))
    rows[74][key] = str(float(rows[74][key])+1)
    with (tmp_path/'blocks.csv').open('w') as h:
        writer = csv.DictWriter(h,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises((ValueError,AssertionError)):
        paired(tmp_path)


def test_modified_weights_rejected(tmp_path):
    shutil.copytree(DEFAULT,tmp_path,dirs_exist_ok=True)
    with (tmp_path/'weights.json').open('a') as h:
        h.write(' ')
    with pytest.raises(ValueError,match='digest'):
        report(tmp_path,check=True)


def test_parameter_encoding():
    data = json.loads((DEFAULT/'weights.json').read_text())
    expected = {'bg':1}
    for layer, (din,dout) in enumerate(((1,32),(32,32),(32,1))):
        expected[f'weights.{layer}'] = 12*din*dout
        expected[f'biases.{layer}'] = 12*dout
    assert set(data) == set(expected)
    for key,count in expected.items():
        vector = np.frombuffer(base64.b64decode(data[key],validate=True),dtype='<f4')
        assert len(vector) == count and np.isfinite(vector).all()
        if key.startswith('weights.'):
            assert np.min(vector) >= 0
