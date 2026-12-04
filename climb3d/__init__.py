"""Bouldering video -> 3D reconstruction pipeline.

Stage 1 (2D):
    python -m climb3d.detect   climb.mp4            -> climb_kp2d.npz
    python -m climb3d.smooth2d climb_kp2d.npz       -> climb_kp2d_smooth.npz
    python -m climb3d.overlay  climb_kp2d_smooth.npz -> climb_overlay.mp4
"""
