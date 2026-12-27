"""Offline checks, including mock release delivery and metadata integrity."""
import base64, json
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch
from pathlib import Path
import hashlib
import collect as c

class Audit(TestCase):
    def test_historical(self):
        self.assertIn(c.historical()[0],(46,47))

    def test_live_mock_and_changed_bytes(self):
        t=1781234567890
        code='usdemo'
        files={'forecast.json':b'{"forecast":[]}', 'forecast_data.json':b'{"mainshock":{}}'}
        contents={k:dict(sha256=base64.b64encode(hashlib.sha256(v).digest()).decode(),
                      url=f'{c.PRODUCT}{code}/us/{t}/{k}') for k,v in files.items()}
        p=dict(source='us',type='oaf',status='UPDATE',updateTime=t,indexTime=t+1000,code=code,contents=contents)
        data=json.dumps(dict(properties=dict(ids=',abc,usdemo,',products=dict(oaf=[p,dict(p,status='DELETE')])))).encode()
        def respond(url):
            return data if url.startswith(c.API) else files[url.split('/')[-1]]
        with TemporaryDirectory() as tmp,patch.object(c,'get',respond):
            self.assertEqual(c.capture('abc',Path(tmp)),(2,[]))
            path=Path(tmp)/'abc'/code/str(t)/'forecast.json'
            path.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'Digest mismatch'):
                c.capture('abc',Path(tmp))
            with self.assertRaisesRegex(ValueError,'Wrong event'):
                c.capture('usother',Path(tmp))
            with self.assertRaises(ValueError):
                c.capture('../abc',Path(tmp))

if __name__=='__main__':
    main()
