from pathlib import Path
import cv2
import numpy as np
from mlpiano.fixed_pitch import keyboard_config
from mlpiano.site import calibrate_layout
from mlpiano.wide_layout import locate_visible_keys
from mlpiano.keyboard_geometry import full_a49_reference, geometry, complete, render_fills
from mlpiano.game import performance_reference
from mlpiano.projection import patterns, decode, fit_surfaces


def test_complete_real_a49():
    with np.load(Path(__file__).parent/'fixtures/a49_casing_20261201.npz') as frame:
        rgb, depth = frame['bgr'], frame['depth_mm']
    rig = keyboard_config()
    profile = calibrate_layout(rgb, depth)
    keys, evidence = locate_visible_keys(rgb, depth, profile)
    ref = full_a49_reference(profile, evidence, rig)
    assert ref is not None
    shapes = geometry(keys, evidence, performance_reference(ref, rig), rig)
    assert complete(shapes, rig)
    assert sorted(k['midi'] for k in shapes) == list(range(48,97))
    assert sum(k['color']=='black' for k in shapes) == 20
    assert sum(k['color']=='white' for k in shapes) == 29
    assert not complete(shapes[:-1], rig)
    assert full_a49_reference(profile, dict(evidence, black_tops=evidence['black_tops'][:-1]), rig) is None
    result = render_fills(rgb, shapes, [dict(note=60,progress=1,color=[20,200,100])])
    assert np.any(result != rgb)


def test_projector_structured_light_and_surface_mapping():
    w,h = 320,240
    x,y = np.meshgrid(np.arange(160,dtype=np.float32),np.arange(100,dtype=np.float32))
    mx,my = x*1.5+20,y*1.5+20
    # Simulate different heights with a displacement for a raised black key.
    mx[15:45,60:85] += 9
    pairs = [(axis, cv2.remap(p,mx,my,cv2.INTER_NEAREST),cv2.remap(255-p,mx,my,cv2.INTER_NEAREST)) for axis,p in patterns(w,h)]
    xy,valid = decode(pairs,w,h)
    assert valid.all()
    assert np.max(np.abs(xy-np.stack([mx,my],axis=-1))) <= 2.5
    keys = [dict(midi=60,color='white',polygon=[[10,75],[45,75],[45,20],[10,20]],surface=[[10,75],[45,75],[45,20],[10,20]]),dict(midi=61,color='black',polygon=[[64,40],[80,40],[80,20],[64,20]],surface=[[64,40],[80,40],[80,20],[64,20]])]
    mapped = fit_surfaces(keys,xy,valid,(w,h))
    assert len(mapped)==2
    assert all(k['validation_p95_px']<=6 for k in mapped)
    for k,dx in zip(mapped,[0,9]):
        expected = np.asarray(k['surface'])*1.5+[20+dx,20]
        np.testing.assert_allclose(k['projector_polygon'],expected,atol=4)
    canvas = render_fills(np.zeros((h,w,3),np.uint8),mapped,[dict(note=61,progress=1,color=[0,255,0])],projected=True)
    assert np.count_nonzero(canvas[:,:,1])>0
    assert not fit_surfaces(keys,xy,np.zeros_like(valid),(w,h))
