"""Publish only the verified scientific release from its Windows source, using the local GitHub CLI."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

REPO='popoff4rtem/generative-crystallography-VAE-for-diffraction'
TAG='mcstas-powder-512-labeled-v1'
ROOT=Path.cwd()
DATA=ROOT/'dataset'
PUB=ROOT/'github-publisher'
CLI=next(PUB.rglob('gh.exe'))
ENV=dict(os.environ,GH_CONFIG_DIR=str(PUB/'session'),GH_NO_UPDATE_NOTIFIER='1',GH_PROMPT_DISABLED='1',GH_HOST='github.com')


def cmd(*args):
    return subprocess.run([str(CLI),*args],env=ENV,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',errors='replace')


def require(proc):
    if proc.returncode:raise RuntimeError(proc.stderr[-500:])
    return proc.stdout


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def inventory():
    data=json.loads(require(cmd('release','view',TAG,'-R',REPO,'--json','assets,isDraft,isPrerelease')))
    return {a['name']:a for a in data['assets']},data


def confirm(path,expected):
    if digest(path)!=expected:raise ValueError('Windows source checksum mismatch: '+path.name)
    problem=''
    for retry in range(6):
        try:
            assets,_=inventory()
            existing=assets.get(path.name)
            if existing and existing.get('digest')=='sha256:'+expected:return
            if existing and existing.get('digest'):
                raise ValueError('Release already has a different object: '+path.name)
            proc=cmd('release','upload',TAG,str(path),'-R',REPO)
            assets,_=inventory()
            if assets.get(path.name,{}).get('digest')=='sha256:'+expected:return
            problem=proc.stderr[-300:]
        except RuntimeError as err:
            problem=str(err)
        time.sleep(min(60,5*(retry+1)))
    raise RuntimeError(f'Could not verify {path.name}: {problem}')


def state(done,total,stage):
    p=PUB/'progress.json'
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(verified=done,total=total,stage=stage,updated=time.time())),encoding='utf-8')
    tmp.replace(p)


def main():
    # The user completes device authorization separately on their trusted browser.
    for _ in range(60):
        if cmd('auth','status','--hostname','github.com').returncode==0:break
        time.sleep(10)
    else:raise RuntimeError('No confirmed GitHub session; rerun after device authorization')
    if require(cmd('api','repos/'+REPO,'--jq','.permissions.push')).strip()!='true':
        raise RuntimeError('Signed-in GitHub account lacks write access to this repository')
    m=json.loads((DATA/'manifest.json').read_bytes())
    compact=ROOT/'compact'
    c=json.loads((compact/'compact.json').read_bytes())
    assert m['records']==c['maps']==10005 and c['parent_index_sha256']==m['index_sha256']
    small={compact/k:v['sha256'] for k,v in c['files'].items()}
    small[DATA/'index.jsonl.gz']=m['index_sha256']
    for path in [compact/'compact.json',DATA/'manifest.json',ROOT/'maps/plan.json',ROOT/'maps/gpu-control.json',
                 ROOT/'gpu-render/dataset/conditions.jsonl.gz',ROOT/'gpu-render/dataset/README.md',
                 ROOT/'gpu-render/dataset/REPORT.md',ROOT/'review-GPU.zip']:
        small[path]=digest(path)
    shards={DATA/s['file']:s['sha256'] for s in m['shards']}
    all_files=small|shards
    total=len(all_files)
    state(0,total,'checking compact files')
    with ThreadPoolExecutor(max_workers=3) as pool:
        for fut in as_completed([pool.submit(confirm,p,h) for p,h in small.items()]):fut.result()
    assets,release=inventory()
    done=sum(assets.get(p.name,{}).get('digest')=='sha256:'+h for p,h in all_files.items())
    print('Compact dataset and reports verified;',done,'assets ready',flush=True)
    if release['isDraft']:
        note='All 10,005 maps have been rendered and labeled on the RTX 4070. Complete lossless training targets, measured I(d), conditions, the full index and ten examples are available. The 86 full detector archives are being uploaded and verified.'
        require(cmd('release','edit',TAG,'-R',REPO,'--draft=false','--prerelease','--notes',note))
    state(done,total,'uploading full monitors')
    pending=[(p,h) for p,h in shards.items() if assets.get(p.name,{}).get('digest')!='sha256:'+h]
    # Other transfers that were already in flight through the Mac get time to finish.
    pending.sort(key=lambda pair:pair[0].name in {'main-0000.tar','main-0008.tar','main-0009.tar','main-0010.tar','supplement-0001.tar'})
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(confirm,p,h):p for p,h in pending}
        for fut in as_completed(tasks):
            fut.result();done+=1
            state(done,total,'uploading full monitors')
            print('Verified',tasks[fut].name,done,'/',total,flush=True)
    assets,_=inventory()
    assert all(assets.get(p.name,{}).get('digest')=='sha256:'+h for p,h in all_files.items())
    nbytes=sum(s['bytes'] for s in m['shards'])
    notes=(f'10,005 labeled 512 × 512 powder neutron diffraction maps on the home RTX 4070. '
           f'86 complete detector archives ({nbytes:,} bytes) have verified SHA-256 digests. '
           'shape-bank.npz reconstructs every label losslessly. raw-profiles.npz contains the aligned I(d) curves. '
           'conditions.jsonl.gz, index.jsonl.gz, README.md, REPORT.md, and review-GPU.zip document physical inputs, detected peaks and quality limits.')
    require(cmd('release','edit',TAG,'-R',REPO,'--draft=false','--prerelease=false','--notes',notes))
    state(total,total,'published')
    (DATA/'release-verified.flag').write_text(TAG,encoding='ascii')
    print('PUBLISHED',TAG,total,flush=True)


if __name__=='__main__':
    power=ctypes.windll.kernel32.SetThreadExecutionState
    if not power(ctypes.c_uint32(0x80000001)):raise OSError('Temporary Windows power request failed')
    try:main()
    finally:power(ctypes.c_uint32(0x80000000))
