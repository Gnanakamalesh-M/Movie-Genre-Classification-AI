.PHONY: train predict
train:
	cd python && python src/train.py --data ../data/train_data.txt --model ../models/model.json --metrics ../results/metrics.json
predict:
	cd python && python src/predict.py --model ../models/model.json
