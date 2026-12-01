"""professional-video-editor (pve): editorial intelligence on top of FFmpeg.

Layers (each module is independent and talks to the others only through the
timeline JSON, see ``pve.timeline``):

    analyze   -> transcript, envelope, scenes, faces, exposure
    planner   -> editorial decisions (cuts, pauses, zooms, sfx) with reasons
    captions  -> word-synchronised ASS/SRT
    visual    -> reframe + zoom curves + conservative colour
    audio     -> denoise, voice chain, ducking, loudness
    render    -> timeline -> final file (never touches the source)
    review    -> objective post-render QA + bounded fix loop
    reference -> learn an editorial profile from a reference video
"""
__version__ = "0.1.0"
