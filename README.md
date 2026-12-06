# Monocular Visual Odometry

Estimate camera motion from an ordered RGB image sequence using ORB features and two-view geometry. Developed for Navigation, Mapping and Localization coursework.

## How it works

The pipeline applies CLAHE, extracts ORB features, filters descriptor matches, estimates the essential matrix, recovers relative pose and chains valid poses into a trajectory. VisPy displays the trajectory and camera orientation. Savitzky–Golay filtering smooths translations after estimation.

This project estimates motion frame by frame. The separate [mapping project](https://github.com/MisterMassad/FullSlamProject) adds sparse 3D points, PnP and pose refinement.

## Run

Use Python 3.10 or later and a desktop session that supports OpenCV and Qt windows.

```bash
python -m pip install -r requirements.txt
python VO_Est.py --data_dir "path/to/Dataset_VO"
```

The input folder must contain lexicographically ordered images. Numeric filenames are interpreted as timestamps; otherwise frame indices are used. With no `--data_dir`, the script looks for `Dataset_VO` in the working directory. The dataset is not included.

## Outputs

| File | Contents |
| --- | --- |
| `traj_estimation.txt` | Raw estimated trajectory |
| `traj_estimation_smooth.txt` | Trajectory with smoothed translations |

Both use TUM format: `timestamp tx ty tz qx qy qz qw`.

Rotate the 3D view with left-drag, pan with Shift + left-drag, and zoom with the mouse wheel. Use Escape to exit the display windows.

## Files

- `VO_Est.py`: estimation, visualization and trajectory export.
- `Report.pdf`: original coursework report.
- `requirements.txt`: runtime dependencies.
- `README.txt`: short plain-text project description.

## Limitations

Monocular motion has unknown scale and accumulates drift. Camera intrinsics are approximated from image dimensions, rather than supplied by calibration. Image quality and low-parallax motion affect pose recovery. The smoothing stage does not correct geometric drift.
