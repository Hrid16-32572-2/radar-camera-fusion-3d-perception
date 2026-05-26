.PHONY: run run-real test

run:
	python3 src/train_fusion.py

run-real:
	python3 src/train_real_fusion.py --data-path data/nuscenes/radar_camera_depth.csv

test:
	python3 -m unittest discover -s tests
