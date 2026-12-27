"""Check regional intersection with the bundled OpenSHA default minimum magnitudes.
This is a configuration audit only. Actual agency issuance and analyst overrides are unknown.
"""
from pathlib import Path
from hashlib import sha256
import json,sys
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
REPO='https://raw.githubusercontent.com/opensha/opensha-oaf/287978f775f757f43da83e3bc6b7e4b621189c74/src/main/'
PATHS=[('resources/org/opensha/oaf/aafs/ActionConfig.json','OAF_config.json','610a8ae253b4a5fade3002251c8681c29285cc7456c61f2441ff23cc6f0eab17'),
       ('java/org/opensha/oaf/aafs/ExGenerateForecast.java','ExGenerateForecast.java','316ee2525efbbd48d3a5b8b474cf846d16b14cc9858f160d838e047cb5dd9ac1')]
def read(item):
    url,local,digest=item
    b=(Path(sys.argv[1])/local).read_bytes() if len(sys.argv)>1 else urlopen(REPO+url,timeout=30).read()
    if sha256(b).hexdigest()!=digest:raise ValueError(local)
    return b

def run():
    config=json.loads(read(PATHS[0]))
    source=read(PATHS[1]).decode()
    body=source[source.index('if (tstatus.analyst_options.is_intake_normal())'):]
    if not (0<body.index('get_pdl_intake_region_for_min_mag')<body.index('if (intake_region == null)')):
        raise ValueError('Default intake code')
    boxes={'Daily':(25,47,123,150),'Ryukyu':(21,25,123,130),'Iceland':(62,68,334,348)}
    output=[]
    for rule in config['pdl_intake_regions']:
        name=rule['name']
        rec=dict(name=name,minimum=rule['min_mag'])
        if name=='WORLD':
            assert rule['region']['SphRegionWorld']==1
        else:
            assert rule['region']['SphRegionMercPolygon']==1
            pts=rule['region']['vertex_list']
            lat=[r['lat'] for r in pts]
            lon=[r['lon']%360 for r in pts]
            assert max(lon)-min(lon)<180
            for box in boxes.values():
                south,north,west,east=box
                if not (north<min(lat) or south>max(lat) or east<min(lon) or west>max(lon)):
                    raise ValueError('Potential regional overlap '+name)
            rec['bounds']=[min(lat),max(lat),min(lon),max(lon)]
        output.append(rec)
    world=next(r['minimum'] for r in output if r['name']=='WORLD')
    assert world>=5.95 and min(r['minimum'] for r in output)>=3.95
    doc={'scope':'Default configuration, same mainshock magnitude, normal filtering only. No assertion about production or exceptions.',
         'sources':[REPO+t[0] for t in PATHS],'thresholds':[3.95,4.95,5.95],'study_boxes_0_360':boxes,
         'rules':output,'minimum_at_all_study_boxes':world,'eligible_first_crossing_thresholds':[]}
    raw=json.dumps(doc,indent=2)+'\n'
    out=HERE/'agency_eligibility.json'
    if out.exists():assert out.read_text()==raw
    else:out.write_text(raw)
    print('Default WORLD minimum',world,'in all study rectangles. Zero compatible first-crossing thresholds under these assumptions.')
if __name__=='__main__':run()
