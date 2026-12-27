import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch as replaced

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from orbital import fair_temple

N=61


def patch(groove):
    """A convex temple beside a right-hand eye, optionally with a groove."""
    x,y=np.meshgrid(np.linspace(0.,.45,N),np.linspace(-.25,.25,N))
    z=-.7*x**2-groove*np.exp(-((x-.19)/.012)**2)
    i=np.arange(N*N).reshape(N,N)
    f=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4)
    return types.SimpleNamespace(v=np.stack([x,y,z],-1).reshape(-1,3),f=f)


def margin(mesh,ring,center,lod):
    """Lid rows running down the grid, with a canthus 15 mm from the pupil."""
    return np.arange(N*N).reshape(N,N)[:,14:21].T


def fit(strength):
    cfg={} if strength is None else {'temporalFairing':strength}
    return types.SimpleNamespace(cfg=cfg,d=Path('test'),eyes=[(np.array([1.e-6,0.,0.]),None,None)])


class TemporalFairing(unittest.TestCase):
    def test_off_by_default(self):
        mesh=patch(.02)
        before=mesh.v.copy()
        fair_temple(fit(None),mesh)
        np.testing.assert_array_equal(mesh.v,before)

    def test_fills_the_groove_and_keeps_the_lid_margin(self):
        mesh=patch(.02)
        before=mesh.v.copy()
        with replaced('palpebral.chart',margin):fair_temple(fit(1.),mesh)
        clean=patch(0.).v
        row=slice(N//2*N,N//2*N+N)
        self.assertGreater(abs(before[row,2]-clean[row,2]).max(),.018)
        self.assertLess(abs(mesh.v[row,2]-clean[row,2]).max(),.006)
        rim=margin(mesh,None,None,0).ravel()
        self.assertGreater(before[rim,0].max(),.126)
        np.testing.assert_array_equal(mesh.v[rim],before[rim])


if __name__=='__main__':
    unittest.main()
