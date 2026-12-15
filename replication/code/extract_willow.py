"""Extract the Fig. 3b observable records from Zenodo v2; supports a local full ZIP."""
import argparse, concurrent.futures, json, os, pathlib, struct, subprocess, tempfile, zipfile, zlib
from pathlib import Path
URL='https://zenodo.org/records/18896801/files/google_reinforcement_learning_qec.zip'
SIZE=7786791716

def selected(name):
    if name=='README/README.md': return True
    if not (name.startswith('color_code_distance_5/') or '/d7_0+0j/' in name):return False
    decoder='alphaqubit2_decoder' if '/d7_0+0j/' in name else 'tesseract_decoder_with_frequency_calibrated_prior'
    return name.endswith(('/metadata.json','/obs_flips_actual.b8',f'/{decoder}/obs_flips_predicted.b8'))

def get(a,b):
    with tempfile.NamedTemporaryFile() as tmp:
        subprocess.run(['curl','-fsSL','--retry','4','--retry-all-errors','--max-time','120','-r',f'{a}-{b}',URL+f'?range={a}-{b}','-o',tmp.name],check=True)
        data=Path(tmp.name).read_bytes()
    if len(data)!=b-a+1:raise ValueError('Unexpected ranged payload size')
    return data

def fetch(out,local=None,selector=selected):
    if local:
        with zipfile.ZipFile(local) as z, zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as dest:
            for f in z.infolist():
                if selector(f.filename):dest.writestr(f.filename,z.read(f))
        return
    tail=get(SIZE-65536,SIZE-1)
    cd=struct.unpack_from('<Q',tail,tail.rfind(b'PK\x06\x06')+48)[0]
    with tempfile.TemporaryFile() as sparse:
        sparse.seek(cd);sparse.write(get(cd,SIZE-1))
        with zipfile.ZipFile(sparse) as z:
            infos=[f for f in z.infolist() if selector(f.filename)]
        groups=[]
        for f in sorted(infos,key=lambda f:f.header_offset):
            end=f.header_offset+f.compress_size+550
            if groups and f.header_offset-groups[-1][1]<650000 and end-groups[-1][0]<6000000:
                groups[-1][1]=end;groups[-1][2].append(f)
            else:groups.append([f.header_offset,end,[f]])
        def retrieve(group):
            a,b,files=group
            buf=get(a,b)
            items=[]
            for f in files:
                i=f.header_offset-a
                assert buf[i:i+4]==b'PK\x03\x04'
                n,e=struct.unpack_from('<HH',buf,i+26)
                start=i+30+n+e
                stream=buf[start:start+f.compress_size]
                data=zlib.decompress(stream,-15) if f.compress_type==8 else stream
                assert len(data)==f.file_size and zlib.crc32(data)==f.CRC
                items.append((f.filename,data))
            return items
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool, zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as dest:
            for items in pool.map(retrieve,groups):
                for name,data in items:dest.writestr(name,data)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--local');args=p.parse_args()
    target=Path('replication/data/willow_fig3b.zip')
    fetch(target.with_suffix('.partial'),args.local)
    target.with_suffix('.partial').replace(target)
