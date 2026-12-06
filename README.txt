MONOCULAR VISUAL ODOMETRY

Navigation, Mapping and Localization coursework in Python/OpenCV.
Tracks ORB features across an ordered RGB image sequence and exports a
camera trajectory. Includes VisPy visualization and translation smoothing.

Install: python -m pip install -r requirements.txt
Run: python VO_Est.py --data_dir "path/to/Dataset_VO"

Input images are not included. A desktop with Qt/OpenCV display support is required.
Outputs: traj_estimation.txt and traj_estimation_smooth.txt (TUM format).
Motion is estimated up to scale; camera intrinsics are approximated.
See README.md for details and Report.pdf for the original report.
