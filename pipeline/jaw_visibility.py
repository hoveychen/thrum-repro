"""Source footprint of a lower-face sample in a registered portrait.

A skin mask includes the throat. A jaw tangent and the white strip between
the chin and the neck can both project *inside* the fitted cheek. Trace
the moving silhouette in the photograph, independently of mesh depth.
"""
import cv2
import numpy as np
from base import ramp
from raster import sample

# MediaPipe lower face oval, in order from one tragus to the other.
JAW = (234,93,132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,288,361,323,454)


class Jaw:
    def __init__(self, study):
        self.distance = None
        self.matrix = None
        if not study or 'landmarks' not in study:return
        lm = np.asarray(study['landmarks'])
        if lm.ndim != 2 or len(lm) <= max(JAW) or lm.shape[1] < 2:return
        arc = np.float32(lm[list(JAW), :2])
        if not np.isfinite(arc).all():return
        width = arc[-1,0] - arc[0,0]
        if width <= 0 or arc[len(arc)//2,1] >= arc[[0,-1],1].min():return
        # Work in registered millimetres. A small distance grid avoids
        # an N by 20 segment search for every texel on a large atlas.
        self.pitch = width/512.
        self.origin = arc.min(0) - 40*self.pitch
        nodes = np.rint((arc-self.origin)/self.pitch).astype('i')
        if nodes.max() > 1024:return
        w,h = nodes.max(0)+41
        white = np.zeros((h,w),'B')
        polygon = np.vstack([nodes, [nodes[-1,0],h], [nodes[0,0],h]]).astype('i')
        cv2.fillPoly(white, [polygon], 1)
        self.distance = cv2.distanceTransform(white,cv2.DIST_L2,5)*self.pitch
        self.top = arc[[0,-1],1].min()
        self.centre = arc[len(arc)//2,1]
        if 'matrix' in study:
            matrix=np.asarray(study['matrix'])
            if matrix.shape==(3,2) and np.isfinite(matrix).all():
                self.matrix=matrix

    def support(self, mm, sigma=1., cosine=None):
        """Ramp over the outer footprint of the actual reconstruction filter."""
        if self.distance is None:return np.ones(len(mm),'f')
        # Limit the test to the lower face. The open ends by the ears
        # contain no evidence about the brow, lids or scalp.
        gate = ramp(self.top, self.top+.33*(self.centre-self.top), mm[:,1])
        ids = np.flatnonzero(gate>0)
        out = np.ones(len(mm),'f')
        if len(ids):
            distance = sample(self.distance, (mm[ids,:2]-self.origin)/self.pitch)
            seen = ramp(sigma,3.*sigma,distance)
            if cosine is not None:
                # This is a silhouette test. Never suppress authored
                # anatomy inside the face, e.g. the lips and nostrils.
                seen *= 1.-ramp(6.*sigma,3.*sigma,distance)*ramp(.60,.06,cosine[ids])
            out[ids] -= gate[ids]*(1.-seen)
        return out

    def photographed(self, pixels, sigma):
        if self.matrix is None:return np.ones(len(pixels),'f')
        # The mouth camera may include a pose-specific translation. Look
        # up where the source pixel actually landed in the eye frame.
        return self.support(pixels@self.matrix[:2]+self.matrix[2],sigma)

    def transfer(self, points, normals):
        if self.distance is None:return np.ones(len(points),'f')
        # Camera-facing cosine guards against stretching a small amount
        # of measured detail along the entire underside. Use the same
        # foreshortening limits as the frontal pore transfer.
        return self.support(points,2.,normals[:,2])


def neutral(fit):
    return Jaw((getattr(fit,'studies',None) or {}).get('neutral'))
