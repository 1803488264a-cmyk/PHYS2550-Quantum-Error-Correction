"""Recover the authors' additional matching predictions for full-set verification."""
import argparse
from extract_willow import fetch
from pathlib import Path
def select(name):
    return '_and_rl_fine_tuning/d7_0+0j/' in name and name.endswith('/sparse_blossom_decoder_with_si1000_prior/obs_flips_predicted.b8')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--local')
    path=Path('replication/data/willow_archived_matching.zip')
    fetch(path.with_suffix('.partial'),parser.parse_args().local,select)
    path.with_suffix('.partial').replace(path)
