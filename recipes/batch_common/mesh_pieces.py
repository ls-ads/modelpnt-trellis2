"""Keep the largest connected piece of a mesh and drop the rest.

An image-to-3D model can leave stray geometry beside its subject: a flat
plate floating near it, a sliver under a belly. Such a fragment is its own
connected piece of surface. A recipe that offers this (TRELLIS.2's
`largest_piece_only`, off unless asked for) keeps the one piece with the
most surface area, drops every other, and records how many pieces and
what share of the triangles went.

Only the largest is kept, by choice. The other rule, keeping every piece
above some share of the largest, needs a threshold, and the fragments this
was written for have no dependable size: a plate can carry more area than
a real part. So the rule has no number to tune, and the cost is plain: a
subject honestly made of separate pieces (eyes set into a head, a sword
beside its owner) loses all but its largest. The record says what was
removed, so that loss is visible; leave the option off for such a subject.

Pieces are found on positions, not on the vertex list. A textured mesh
repeats a vertex wherever its texture has a seam, so by the list alone
every patch of the texture would be a piece of its own. Vertices at one
point count as one for this purpose only: the mesh's own vertices, UVs,
normals and material are not rewritten, only filtered.

numpy only. The mesh object is used through the two calls trimesh gives
for removing faces with their bookkeeping.
"""
import numpy as np

# Points closer than this share one position, as a fraction of the mesh's
# size: the two sides of a texture seam are the same point written twice.
WELD = 1e-6


def positions(vertices):
    """For each vertex, the number of the point it sits on."""
    vertices = np.asarray(vertices, float)
    if not len(vertices):
        return np.zeros(0, np.int64)
    size = float(np.ptp(vertices, axis=0).max()) or 1.0
    keys = np.round((vertices - vertices.min(axis=0)) / (size * WELD)).astype(np.int64)
    _, index = np.unique(keys, axis=0, return_inverse=True)
    return index.reshape(-1)


def piece_of_face(vertices, faces):
    """For each triangle, a number naming the connected piece it belongs
    to. Triangles are joined when they share a point."""
    faces = np.asarray(faces, np.int64).reshape(-1, 3)
    corners = positions(vertices)[faces]
    label = np.arange(int(corners.max()) + 1 if len(corners) else 0)
    first, second = corners[:, [0, 1]].reshape(-1), corners[:, [1, 2]].reshape(-1)
    # Every point takes the lowest label among its neighbours, then the
    # label of that label, until nothing changes: the lowest point of each
    # piece names it. Looking twice each round is what makes this quick on
    # a long thin piece.
    while True:
        low = np.minimum(label[first], label[second])
        lower = label.copy()
        np.minimum.at(lower, first, low)
        np.minimum.at(lower, second, low)
        lower = lower[lower]
        if np.array_equal(lower, label):
            return label[corners[:, 0]]
        label = lower


def areas(vertices, faces):
    corners = np.asarray(vertices, float)[np.asarray(faces, np.int64).reshape(-1, 3)]
    return np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2


def largest(vertices, faces):
    """Which triangles belong to the piece with the most surface area, as
    a mask, and the record of what the others amount to."""
    piece = piece_of_face(vertices, faces)
    area = areas(vertices, faces)
    names, index = np.unique(piece, return_inverse=True)
    by_piece = np.bincount(index.reshape(-1), weights=area, minlength=len(names))
    keep = index.reshape(-1) == int(by_piece.argmax()) if len(names) else np.zeros(0, bool)
    removed, total = int((~keep).sum()), float(area.sum())
    return keep, {
        "rule": "largest connected piece by surface area",
        "pieces": int(len(names)),
        "removed_pieces": max(int(len(names)) - 1, 0),
        "faces_before": int(len(keep)),
        "removed_faces": removed,
        "removed_face_share": round(removed / len(keep), 6) if len(keep) else 0.0,
        "removed_area_share": round(float(area[~keep].sum()) / total, 6) if total else 0.0,
    }


def keep_largest(mesh):
    """Drop every piece of a trimesh mesh but its largest, in place, and
    return the record. Vertices that are left keep their UVs and normals,
    and the material is not touched."""
    keep, record = largest(mesh.vertices, mesh.faces)
    if record["removed_faces"]:
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
    return record
