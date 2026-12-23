import argparse
from glacier.model import load_local,predict
p=argparse.ArgumentParser()
p.add_argument("--snapshot",required=True);p.add_argument("--adapter",required=True)
p.add_argument("--image",required=True);p.add_argument("--goal",required=True)
a=p.parse_args();print(predict(load_local(a.snapshot,a.adapter),a.goal,a.image))
