import argparse,json
from . import mdi150,androidcontrol
p=argparse.ArgumentParser(description="Offline scored-prediction verification")
p.add_argument("benchmark",choices=["mdi150","androidcontrol-earlier"])
p.add_argument("--manifest",required=True)
p.add_argument("--predictions",required=True)
a=p.parse_args()
fn=mdi150.score_saved if a.benchmark=="mdi150" else androidcontrol.score_saved
print(json.dumps(fn(a.manifest,a.predictions),indent=2))
