.PHONY: run run-real paper test

run:
	python3 src/train_fusion.py

run-real:
	python3 src/train_real_fusion.py --data-path data/nuscenes/radar_camera_depth.csv

paper:
	python3 scripts/render_markdown_report.py --input paper/manuscript.md --output outputs/manuscript.html

test:
	python3 -m unittest discover -s tests
