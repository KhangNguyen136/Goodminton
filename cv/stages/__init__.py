"""Pipeline stages, one module each, in run order (see docs/history/PLAN.md):

    ingest, calibrate, camera_motion, track_players, identify_players,
    track_shuttle, detect_hits, segment_rallies, score, stats, render

Each stage reads its inputs from files, writes its outputs to files (JSON or
Parquet), can run alone from the CLI, and has a debug mode that writes an
annotated video.
"""
