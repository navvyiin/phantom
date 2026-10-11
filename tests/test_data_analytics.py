import json
from pathlib import Path
import numpy as np
from phantom.data.tiling import iter_array_tiles
from phantom.data.manifest import canonical_hash, stage_fingerprint, ManifestStore, sha256_file
from phantom.data.pipeline import run_idempotent_stage
from phantom.analytics.spatial import gaussian_kde_surface, morans_i, getis_ord_gistar, permutation_morans_i
from phantom.analytics.temporal import poisson_change_point, compare_pass_counts
from phantom.analytics.kpis import compute_scene_kpis


def test_tiling_covers_scene_and_manifest_is_idempotent(tmp_path):
    image=np.arange(101*111).reshape(101,111)
    tiles=list(iter_array_tiles(image,tile_size=50,overlap=10))
    cover=np.zeros_like(image,dtype=bool)
    for t in tiles: cover[t.row_off:t.row_off+t.height,t.col_off:t.col_off+t.width]=True
    assert cover.all() and len(tiles)>4
    p=tmp_path/'manifest.json'; store=ManifestStore(p)
    assert store.upsert('scene:1',{'checksum':'abc','version':1}) is True
    assert store.upsert('scene:1',{'checksum':'abc','version':1}) is False
    assert json.loads(p.read_text())['scene:1']['checksum']=='abc'


def test_stage_runner_caches_by_inputs_and_config(tmp_path):
    source=tmp_path/'input.txt'; source.write_text('input')
    output=tmp_path/'output.bin'; calls={'n':0}
    def processor(inputs,out,config): calls['n']+=1; out.write_bytes((inputs[0].read_text()+str(config['x'])).encode())
    first=run_idempotent_stage('toy',[source],output,{'x':1},processor,code_version='v1')
    second=run_idempotent_stage('toy',[source],output,{'x':1},processor,code_version='v1')
    third=run_idempotent_stage('toy',[source],output,{'x':2},processor,code_version='v1')
    assert not first['cached'] and second['cached'] and not third['cached'] and calls['n']==2
    assert sha256_file(output)


def test_spatial_statistics_and_temporal_change_point():
    points=np.array([[0,0],[1,0],[2,0],[9,9]],float)
    surf=gaussian_kde_surface(points,np.linspace(-2,10,12),np.linspace(-2,10,12),2)
    assert surf.shape==(12,12) and surf.max()>0
    values=np.array([1,1,2,10,10,11.],float); weights=np.eye(6)
    for i in range(5): weights[i,i+1]=weights[i+1,i]=1
    assert np.isfinite(morans_i(values,weights))
    assert getis_ord_gistar(values,weights).shape==(6,)
    perm=permutation_morans_i(values,weights,permutations=99,seed=2)
    assert 0<perm['permutation_p_value']<=1
    change=poisson_change_point([2]*10+[15]*10,min_segment=3,bootstrap_samples=99,seed=4)
    assert change['change_index']>=3 and change['post_rate_per_pass']>change['pre_rate_per_pass']
    assert compare_pass_counts([1,2],[4,5])['difference']==6


def test_scene_kpi_definitions():
    out=compute_scene_kpis(n_detections=20,n_dark_flags=5,n_false_positives=4,searched_area_km2=50,processing_started_epoch=10,processing_finished_epoch=15,acquisition_end_epoch=8)
    assert out['dark_vessel_ratio']==.25 and out['false_alarms_per_100_km2']==8 and out['processing_latency_seconds']==5
