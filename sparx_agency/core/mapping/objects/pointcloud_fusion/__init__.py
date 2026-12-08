"""Multi-view point-cloud fusion of object hypotheses: PIGEON's object memory, re-implemented on numpy.

A port of the object memory of *PIGEON: VLM-Driven Object Navigation via
Points of Interest Selection* (arXiv 2511.13207; ``pechpo/pigeon`` at commit
``4640ab7``, MIT licence), file ``pigeon/mapping/fusion_pointcloud_map.py``
and the helpers it calls. The upstream code runs on CuPy, cuML, Open3D and
torch; this package keeps its rules and constants and computes them with
numpy and scipy, so the method that uses it stays importable wherever the
rest of ``core`` is.

One module per concern, each small enough to read in one sitting:

- ``settings``: every constant, with the upstream line it was read from.
- ``voxels``: an object's cloud as a set of 5 cm voxels.
- ``clustering``: DBSCAN's largest cluster, exact, without scikit-learn.
- ``extraction``: a detection mask and a depth frame into a fusable cloud.
- ``tracks``: the fused object and its per-label evidence.
- ``confirmation``: what a verifier's answer does to an object.
- ``viewpoints``: where to stand to look at a suspected object again.
- ``view_offers``: which viewpoint a suspect offers next, and the dense redraw.
- ``navigation_goal``: the object and the point of it to walk to.
- ``fusion_map``: the memory itself -- association, merging, negative evidence.

Nothing here imports ``core/planning``, a simulator, a model or a transport:
masks, depth-derived world points and a verifier callback are handed in.
"""
