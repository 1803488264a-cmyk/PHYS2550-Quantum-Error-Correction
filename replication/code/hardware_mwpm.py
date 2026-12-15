"""Independent decoding of Willow detector events with the archived SI1000 matching graph."""
import concurrent.futures,json,struct,sys,tempfile,zipfile,zlib,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import stim,pymatching
from extract_willow import get,SIZE

def run(archive=None, rebuild=False):
    out=[]
    cache=Path('replication/data/mwpm_inputs')
    cache.mkdir(exist_ok=True)
    if not archive and not rebuild and len(list(cache.glob('*.npz')))==16:
        for path in sorted(cache.glob('*.npz')):
            with np.load(path) as f:
                out.append(decode(f))
        pd.DataFrame(out).to_csv('replication/data/hardware_mwpm_subset.csv',index=False)
        return
    with tempfile.TemporaryFile() as tmp,zipfile.ZipFile('replication/data/willow_fig3b.zip') as small:
        if not archive:
            tail=get(SIZE-65536,SIZE-1)
            start=struct.unpack_from('<Q',tail,tail.rfind(b'PK\x06\x06')+48)[0]
            tmp.seek(start);tmp.write(get(start,SIZE-1))
        with zipfile.ZipFile(archive or tmp) as big,concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            def read(member):
                if archive:return big.read(member)
                f=big.getinfo(member)
                a=f.header_offset;b=a+f.compress_size+550
                sections=[(i,min(b,i+4000000-1)) for i in range(a,b+1,4000000)]
                payload=b''.join(pool.map(lambda v:get(*v),sections))
                assert payload[:4]==b'PK\x03\x04'
                n,e=struct.unpack_from('<HH',payload,26)
                s=30+n+e
                result=zlib.decompress(payload[s:s+f.compress_size],-15)
                assert len(result)==f.file_size and zlib.crc32(result)==f.CRC
                return result
            roots=sorted(v.rsplit('/',1)[0] for v in small.namelist() if '_and_rl_fine_tuning/d7_' in v and v.endswith('/metadata.json'))
            for root in roots:
                meta=json.loads(small.read(root+'/metadata.json'))
                truth=np.frombuffer(small.read(root+'/obs_flips_actual.b8'),dtype=np.uint8)
                dec=root+'/decoding_results/sparse_blossom_decoder_with_si1000_prior/'
                dem_text=read(dec+'error_model.dem').decode()
                pack=np.frombuffer(read(root+'/detection_events.b8'),np.uint8).reshape(meta['shots'],-1)
                archived=np.frombuffer(read(dec+'obs_flips_predicted.b8'),dtype=np.uint8)
                n=10_000
                # Deterministic random shot subset, shared by both independent decoding modes.
                ix=np.sort(np.random.default_rng(7700+meta['rounds']+(meta['basis']=='Z')).choice(len(truth),n,replace=False))
                data=dict(packed=pack[ix],truth=truth[ix],archived=archived[ix],index=ix,dem=dem_text,
                          basis=meta['basis'],rounds=meta['rounds'],all_shots=len(truth),
                          all_archived_errors=int((archived!=truth).sum()))
                np.savez_compressed(cache/f"{meta['basis']}_{meta['rounds']:03d}.npz",**data)
                out.append(decode(data))
                print(root,out[-1],flush=True)
                pd.DataFrame(out).to_csv('replication/data/hardware_mwpm_subset.csv',index=False)
    assert len(out)==16

def decode(data):
    dem=stim.DetectorErrorModel(str(data['dem']))
    pack=data['packed']; truth=data['truth']; archived=data['archived']
    assert pack.shape==(len(truth),(dem.num_detectors+7)//8)
    result=dict(basis=str(data['basis']),rounds=int(data['rounds']),shots=len(truth),
                archived_errors=int((truth!=archived).sum()),all_shots=int(data['all_shots']),
                all_archived_errors=int(data['all_archived_errors']))
    for name,mode in [('ordinary',False),('correlated',True)]:
        matcher=pymatching.Matching.from_detector_error_model(dem,enable_correlations=mode)
        pred=matcher.decode_batch(pack,bit_packed_shots=True,enable_correlations=mode).ravel()
        assert truth.shape==pred.shape
        result[name+'_errors']=int((pred!=truth).sum())
        result[name+'_disagreements']=int((pred!=archived).sum())
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--local');p.add_argument('--rebuild',action='store_true');a=p.parse_args();run(a.local,a.rebuild)
